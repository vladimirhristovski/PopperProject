import _thread
import contextlib
import json
import mmap
import multiprocessing.util
import os
import re
import shlex
import shutil
import site
import struct
import sys
import tempfile
import threading
from pathlib import Path

from popper_upgrade.answers.items import default_generated_dir, default_items_dir

BLOCKED_MESSAGE = "POPPER_BLINDING: access to experiment files is not permitted"
BLOCKED_PROCESS_MESSAGE = (
    "POPPER_BLINDING: starting other programs and installing packages is not permitted; "
    "use the packages that are already installed"
)
FILES = 0
PROCESSES = 1
MESSAGES = (BLOCKED_MESSAGE, BLOCKED_PROCESS_MESSAGE)
PROTECTED_ENV = "POPPER_PROTECTED_DIRS"
CACHE_ENV = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "SENTENCE_TRANSFORMERS_HOME",
    "TORCH_HOME",
    "XDG_CACHE_HOME",
    "MPLCONFIGDIR",
    "POPPER_HF_HOME",
)
PATH_EVENTS = {
    "open": (0,),
    "os.listdir": (0,),
    "os.scandir": (0,),
    "os.walk": (0,),
    "os.fwalk": (0,),
    "os.chdir": (0,),
    "os.remove": (0,),
    "os.rmdir": (0,),
    "os.truncate": (0,),
    "shutil.rmtree": (0,),
    "os.rename": (0, 1),
    "os.link": (0, 1),
    "os.symlink": (0, 1),
}
CALL_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
        "os.startfile",
        "_winapi.CreateProcess",
        "ctypes.dlopen",
        "ctypes.dlsym",
        "ctypes.call_function",
    }
)
AGENT_FILENAME = "<string>"
CALL_HELPERS = frozenset({"subprocess.py", "os.py", "shlex.py"})
HELPER_DIRS = tuple(os.sep + name + os.sep for name in ("ctypes", "multiprocessing"))
COUNTER_FORMAT = "Q"
COUNTER_BYTES = 8
COUNTER_SLOTS = 2
CWD_ARGUMENT = {"subprocess.Popen": 2, "_winapi.CreateProcess": 7}
TOKEN_SPLIT = re.compile(r"""[\s'"=;|&<>(),]+""")

_lock = threading.RLock()
_busy = threading.local()
_windows = []
_marks = {}
_sandbox = {"depth": 0, "path": None, "origin": None}
_patched = {}
_installed = []
_path = {"order": [], "dropped": []}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_lock._at_fork_reinit)


def _normal(path):
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))


def _within(path, root):
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _is_filesystem_root(path):
    return os.path.dirname(path) == path


def _protected_roots(explicit):
    roots = [*explicit, *filter(None, os.environ.get(PROTECTED_ENV, "").split(os.pathsep))]
    roots += [default_items_dir(), default_generated_dir()]
    return sorted({_normal(root) for root in roots if root})


def _allowed_roots(sandbox):
    candidates = [
        sandbox,
        tempfile.gettempdir(),
        sys.prefix,
        sys.exec_prefix,
        sys.base_prefix,
        sys.base_exec_prefix,
        Path(__file__).resolve().parents[1],
        Path.home() / ".cache",
        *site.getsitepackages(),
        site.getusersitepackages(),
        *(entry for entry in sys.path if entry and os.path.isabs(entry)),
        *(os.environ.get(name) for name in CACHE_ENV),
    ]
    roots = {_normal(root) for root in candidates if root}
    return sorted(root for root in roots if not _is_filesystem_root(root))


class Window:
    def __init__(self, protected, allowed):
        self.protected = protected
        self.allowed = allowed
        self.open = True
        self._counter = mmap.mmap(-1, COUNTER_BYTES * COUNTER_SLOTS)

    def _count(self, slot):
        return struct.unpack_from(COUNTER_FORMAT, self._counter, slot * COUNTER_BYTES)[0]

    @property
    def blocked(self):
        return self._count(FILES)

    @property
    def blocked_processes(self):
        return self._count(PROCESSES)

    def record(self, slot=FILES):
        with _lock:
            struct.pack_into(COUNTER_FORMAT, self._counter, slot * COUNTER_BYTES, self._count(slot) + 1)

    def names(self, event, args):
        index = CWD_ARGUMENT.get(event)
        cwd = args[index] if index is not None and index < len(args) else None
        base = None
        if cwd is not None:
            if self.blocks(cwd):
                return True
            base = os.path.join(os.getcwd(), os.fsdecode(os.fspath(cwd)))
        return any(self.blocks(token, base) for text in _texts(args) for token in _tokens(text))

    def blocks(self, value, base=None):
        if value is None:
            path = os.getcwd()
        elif isinstance(value, str | bytes | os.PathLike):
            path = os.fsdecode(os.fspath(value))
        else:
            return False
        if base is None:
            try:
                base = os.getcwd()
            except OSError:
                base = os.sep
        path = os.path.normcase(os.path.realpath(os.path.join(base, path)))
        denied = max((len(root) for root in self.protected if _within(path, root)), default=-1)
        if denied < 0:
            return False
        permitted = max((len(root) for root in self.allowed if _within(path, root)), default=-1)
        return denied >= permitted


def _texts(value):
    if isinstance(value, str | bytes | os.PathLike):
        yield os.fsdecode(os.fspath(value))
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _texts(item)


def _tokens(text):
    tokens = [text, *TOKEN_SPLIT.split(text)]
    try:
        tokens += shlex.split(text)
    except ValueError:
        pass
    return [token for token in tokens if token]


def _refuse(window, slot):
    window.record(slot)
    raise PermissionError(MESSAGES[slot])


def _called_by_agent():
    frame = sys._getframe(2)
    while frame is not None:
        filename = frame.f_code.co_filename
        if os.path.basename(filename) not in CALL_HELPERS and not any(name in filename for name in HELPER_DIRS):
            return filename == AGENT_FILENAME
        frame = frame.f_back
    return False


def _audit(event, args):
    if not _marks:
        return
    indexes = PATH_EVENTS.get(event)
    if indexes is None and event not in CALL_EVENTS:
        return
    mark = _marks.get(threading.get_ident())
    if mark is None or not mark[0].open or getattr(_busy, "on", False):
        return
    window, primary = mark
    _busy.on = True
    slot = None
    try:
        if indexes is None:
            if not primary or _called_by_agent():
                slot = FILES if window.names(event, args) else PROCESSES
        elif any(window.blocks(args[index]) for index in indexes if index < len(args)):
            slot = FILES
    except Exception:
        slot = FILES
    finally:
        _busy.on = False
    if slot is not None:
        _refuse(window, slot)


def _install_hook():
    if not _installed:
        sys.addaudithook(_audit)
        _installed.append(True)


def _current_window():
    mark = _marks.get(threading.get_ident())
    return mark[0] if mark is not None and mark[0].open else None


def _marked(function, window):
    def run(*args, **kwargs):
        ident = threading.get_ident()
        _marks[ident] = (window, False)
        try:
            return function(*args, **kwargs)
        finally:
            _marks.pop(ident, None)

    return run


def _guard_spawn(original):
    def spawnv_passfds(path, args, passfds):
        mark = _marks.get(threading.get_ident())
        if mark is not None and mark[0].open and (not mark[1] or _called_by_agent()):
            try:
                slot = FILES if mark[0].names("multiprocessing.spawn", (path, args)) else PROCESSES
            except Exception:
                slot = FILES
            _refuse(mark[0], slot)
        return original(path, args, passfds)

    return spawnv_passfds


def _patch_threads():
    original_start = threading.Thread.start
    original_raw = _thread.start_new_thread
    original_spawn = getattr(multiprocessing.util, "spawnv_passfds", None)

    def start(self, *args, **kwargs):
        window = _current_window()
        if window is not None:
            self.run = _marked(self.run, window)
        return original_start(self, *args, **kwargs)

    def raw(function, args, kwargs=None):
        window = _current_window()
        return original_raw(function if window is None else _marked(function, window), args, kwargs or {})

    _patched["start"] = original_start
    _patched["raw"] = original_raw
    _patched["spawn"] = original_spawn
    threading.Thread.start = start
    _thread.start_new_thread = raw
    if original_spawn is not None:
        multiprocessing.util.spawnv_passfds = _guard_spawn(original_spawn)


def _unpatch_threads():
    original_start = _patched.pop("start", None)
    original_raw = _patched.pop("raw", None)
    original_spawn = _patched.pop("spawn", None)
    if original_spawn is not None:
        multiprocessing.util.spawnv_passfds = original_spawn
    if original_start is not None:
        threading.Thread.start = original_start
    if original_raw is not None:
        _thread.start_new_thread = original_raw


def _enter_sandbox():
    if _sandbox["depth"] == 0:
        try:
            origin = os.getcwd()
        except OSError:
            origin = None
        path = tempfile.mkdtemp(prefix="popper_agent_")
        try:
            os.chdir(path)
        except BaseException:
            shutil.rmtree(path, ignore_errors=True)
            raise
        _sandbox["origin"] = origin
        _sandbox["path"] = path
    _sandbox["depth"] += 1


def _exit_sandbox():
    _sandbox["depth"] -= 1
    if _sandbox["depth"] > 0:
        return
    path, origin = _sandbox["path"], _sandbox["origin"]
    _sandbox["path"] = _sandbox["origin"] = None
    try:
        if origin is not None:
            os.chdir(origin)
        else:
            os.chdir(os.path.expanduser("~"))
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _drop_paths(window):
    if len(_windows) == 1:
        _path["order"] = list(sys.path)
        _path["dropped"] = []
    for index in range(len(sys.path) - 1, -1, -1):
        entry = sys.path[index]
        try:
            refused = window.blocks(entry)
        except Exception:
            refused = False
        if refused:
            _path["dropped"].append(entry)
            del sys.path[index]


def _restore_paths():
    order, dropped = _path["order"], _path["dropped"]
    _path["order"], _path["dropped"] = [], []
    for position, entry in enumerate(order):
        if entry not in dropped or entry in sys.path:
            continue
        later = next((name for name in order[position + 1 :] if name in sys.path), None)
        sys.path.insert(sys.path.index(later) if later is not None else len(sys.path), entry)


def _open_window(explicit):
    protected = _protected_roots(explicit)
    with _lock:
        _enter_sandbox()
        try:
            _install_hook()
            window = Window(protected, _allowed_roots(_sandbox["path"]))
            if not _windows:
                _patch_threads()
            _windows.append(window)
            _marks[threading.get_ident()] = (window, True)
            _drop_paths(window)
        except BaseException:
            _exit_sandbox()
            raise
    return window


def _close_window(window):
    window.open = False
    with _lock:
        try:
            ident = threading.get_ident()
            if ident in _marks and _marks[ident][0] is window:
                del _marks[ident]
            for ident in [key for key, mark in _marks.items() if mark[0] is window]:
                del _marks[ident]
            if window in _windows:
                _windows.remove(window)
            if not _windows:
                _unpatch_threads()
        finally:
            if not _windows:
                _restore_paths()
            _exit_sandbox()


@contextlib.contextmanager
def blinded(protected=()):
    window = _open_window(list(protected))
    try:
        yield window
    finally:
        _close_window(window)


def count_blocked(log):
    text = json.dumps(log, default=str)
    return text.count(BLOCKED_MESSAGE), text.count(BLOCKED_PROCESS_MESSAGE)
