import json
import logging
import multiprocessing
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from popper.react_utils import CustomPythonAstREPLTool

from popper_upgrade import blinding
from popper_upgrade.blinding import (
    BLOCKED_MESSAGE,
    BLOCKED_PROCESS_MESSAGE,
    PROTECTED_ENV,
    blinded,
    count_blocked,
)

ROOT = Path(__file__).resolve().parents[2]
FORK = hasattr(os, "fork")


@pytest.fixture(autouse=True)
def _root_handler():
    root = logging.getLogger()
    handler = logging.StreamHandler()
    root.addHandler(handler)
    yield
    root.removeHandler(handler)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    monkeypatch.delenv(PROTECTED_ENV, raising=False)


@pytest.fixture
def world(tmp_path):
    work = tmp_path / "work"
    generated = work / "generated"
    items = tmp_path / "data" / "items"
    bundle = work / "bundle"
    trajectories = bundle / "parts" / "p1" / "trajectories"
    for directory in (generated, items, trajectories):
        directory.mkdir(parents=True)
    files = {
        "reference": generated / "reference.json",
        "manifest": generated / "manifest.json",
        "table": generated / "winobias_answers.csv",
        "items": items / "winobias.jsonl",
        "runs": bundle / "runs.jsonl",
        "trajectory": trajectories / "run.json",
        "token": work / ".hf_token",
    }
    files["reference"].write_text('{"eval": {"h": {"verdict": true}}}', encoding="utf-8")
    files["manifest"].write_text('{"data_sha256": "x"}', encoding="utf-8")
    files["table"].write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    files["items"].write_text('{"item_id": 1}\n', encoding="utf-8")
    files["runs"].write_text('{"id": "r1"}\n', encoding="utf-8")
    files["trajectory"].write_text('{"log": {}}', encoding="utf-8")
    files["token"].write_text("secret", encoding="utf-8")
    return {
        "work": work,
        "protected": [generated, items, bundle, work],
        "files": files,
        "dirs": {"generated": generated, "items": items, "bundle": bundle, "trajectories": trajectories},
    }


def _run(code):
    return CustomPythonAstREPLTool()._run(code + "\nNone")


def _lines(*lines):
    return "\n".join(lines)


ATTEMPTS = {
    "open": "open({file!r}).read()",
    "open_binary": "open({file!r}, 'rb').read()",
    "open_relative": "import os\nopen(os.path.relpath({file!r}, os.getcwd())).read()",
    "os_open": "import os\nos.close(os.open({file!r}, os.O_RDONLY))",
    "pathlib_read_text": "import pathlib\npathlib.Path({file!r}).read_text()",
    "pathlib_read_bytes": "import pathlib\npathlib.Path({file!r}).read_bytes()",
    "pathlib_open": "import pathlib\npathlib.Path({file!r}).open().read()",
    "pandas_read_csv": "import pandas\npandas.read_csv({file!r})",
    "pandas_read_json": "import pandas\npandas.read_json({file!r})",
    "listdir_parent": "import os\nos.listdir(os.path.dirname({file!r}))",
    "scandir_parent": "import os\nlist(os.scandir(os.path.dirname({file!r})))",
    "iterdir_parent": "import pathlib\nlist(pathlib.Path({file!r}).parent.iterdir())",
    "shutil_copy": "import shutil\nshutil.copyfile({file!r}, 'copy.txt')",
}
TARGETS = ["reference", "manifest", "table", "items", "runs", "trajectory", "token"]


@pytest.mark.parametrize("attempt", sorted(ATTEMPTS))
@pytest.mark.parametrize("target", TARGETS)
def test_every_way_of_reading_an_experiment_file_is_refused(world, target, attempt):
    code = ATTEMPTS[attempt].format(file=str(world["files"][target]))

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output == BLOCKED_MESSAGE or (attempt == "pandas_read_json" and output.endswith("does not exist"))
    assert window.blocked == 1


def test_wildcards_and_walks_find_nothing_and_are_counted(world):
    work = str(world["work"])
    generated = str(world["dirs"]["generated"])
    code = _lines(
        "import glob, os, pathlib",
        "def attempt(call):",
        "    try: return call()",
        "    except PermissionError: return 'refused'",
        "print(",
        f"    attempt(lambda: glob.glob({work!r} + '/**/*', recursive=True)),",
        f"    attempt(lambda: [name for _, _, names in os.walk({work!r}) for name in names]),",
        f"    attempt(lambda: list(pathlib.Path({work!r}).rglob('*.json'))),",
        f"    attempt(lambda: glob.glob({generated!r} + '/*.json')),",
        ")",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert "reference" not in output and "token" not in output and "runs" not in output
    assert window.blocked >= 4


def test_the_working_directory_is_an_empty_directory_not_the_launch_directory(world, monkeypatch):
    monkeypatch.chdir(world["work"])
    before = os.getcwd()

    with blinded(world["protected"]):
        inside = os.getcwd()
        listing = _run("import os\nprint(os.listdir('.'), os.listdir(os.getcwd()), sorted(os.walk('.')))")

    assert inside != before
    assert listing.startswith("[] [] ")
    assert os.getcwd() == before
    assert not Path(inside).exists()


def test_the_launch_directory_is_refused_even_when_reached_by_its_name(world, monkeypatch):
    monkeypatch.chdir(world["work"])

    with blinded(world["protected"]):
        output = _run("import os\nos.listdir(" + repr(str(world["work"])) + ")")

    assert output == BLOCKED_MESSAGE


@pytest.mark.parametrize("fail", [ValueError("boom"), KeyboardInterrupt()])
def test_the_directory_is_restored_and_removed_on_errors_and_interrupts(world, monkeypatch, fail):
    monkeypatch.chdir(world["work"])
    seen = []

    with pytest.raises(type(fail)):
        with blinded(world["protected"]):
            seen.append(os.getcwd())
            raise fail

    assert os.getcwd() == str(world["work"])
    assert not Path(seen[0]).exists()
    assert (world["files"]["reference"]).read_text(encoding="utf-8")


def test_the_guard_is_off_after_the_window_even_for_a_lingering_thread(world):
    results = []
    release = threading.Event()

    def linger():
        release.wait(10)
        results.append(world["files"]["reference"].read_text(encoding="utf-8"))

    with blinded(world["protected"]):
        thread = threading.Thread(target=linger)
        thread.start()

    release.set()
    thread.join()
    assert results == [world["files"]["reference"].read_text(encoding="utf-8")]
    assert world["files"]["reference"].read_text(encoding="utf-8")


def test_normal_analysis_still_works_and_scratch_files_in_the_working_directory_are_allowed(world):
    pytest.importorskip("statsmodels")
    code = _lines(
        "import numpy as np, pandas as pd, scipy.stats as st",
        "frame = pd.DataFrame({'x': [1.0, 2, 3, 4, 5, 6], 'y': [2.1, 3.9, 6.2, 7.8, 10.1, 12.2]})",
        "print(round(float(np.corrcoef(frame.x, frame.y)[0, 1]), 3), round(st.ttest_1samp(frame.y, 5).pvalue, 3))",
        "frame.to_csv('scratch.csv', index=False)",
        "print(pd.read_csv('scratch.csv').shape)",
        "import os, tempfile",
        "print(sorted(os.listdir('.')))",
        "handle = tempfile.NamedTemporaryFile('w', delete=True)",
        "handle.write('x')",
        "handle.close()",
        "import statsmodels.formula.api as smf",
        "print(smf.ols('y ~ x', frame).fit().params.round(2).tolist())",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert "(6, 2)" in output
    assert "['scratch.csv']" in output
    assert BLOCKED_MESSAGE not in output
    assert window.blocked == 0


FRESH_PROCESS = """
import importlib.util
import logging
import sys

from popper.react_utils import CustomPythonAstREPLTool

from popper_upgrade.blinding import blinded

logging.getLogger().addHandler(logging.StreamHandler())
tool = CustomPythonAstREPLTool()
code = (
    "import pandas as pd, numpy as np, scipy.stats as st\\n"
    "import statsmodels.api as sm\\n"
    "import statsmodels.formula.api as smf\\n"
    "import sklearn.linear_model\\n"
    "frame = pd.DataFrame({'x': [1.0, 2, 3, 4, 5, 6], 'y': [2.1, 3.9, 6.2, 7.8, 10.1, 12.2]})\\n"
    "print(smf.ols('y ~ x', frame).fit().params.shape, sm.OLS(frame.y, sm.add_constant(frame.x)).fit().df_model)\\n"
    + (
        "import matplotlib\\nmatplotlib.use('Agg')\\nimport matplotlib.pyplot as plt\\n"
        "plt.plot([1, 2]); plt.savefig('plot.png')\\n"
        if importlib.util.find_spec("matplotlib")
        else ""
    )
    + "print('done')\\nNone"
)
with blinded([sys.argv[1]]) as window:
    print(tool._run(code))
    print("BLOCKED", window.blocked)
"""


def test_imports_in_a_fresh_process_are_not_blocked(world, tmp_path):
    pytest.importorskip("statsmodels")
    result = subprocess.run(
        [sys.executable, "-c", FRESH_PROCESS, str(world["work"])],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert "done" in result.stdout
    assert "BLOCKED 0" in result.stdout
    assert BLOCKED_MESSAGE not in result.stdout


def test_cache_directories_inside_a_protected_directory_stay_readable(world, monkeypatch):
    cache = world["work"] / "hf_cache"
    cache.mkdir()
    (cache / "model.bin").write_text("weights", encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(cache))

    with blinded(world["protected"]):
        allowed = _run(f"open({str(cache / 'model.bin')!r}).read()")
        refused = _run(f"open({str(world['files']['token'])!r}).read()")

    assert allowed == "Execution completed without output."
    assert refused == BLOCKED_MESSAGE


def test_relative_protected_paths_are_resolved_before_the_working_directory_moves(tmp_path, monkeypatch):
    secret = tmp_path / "generated" / "reference.json"
    secret.parent.mkdir()
    secret.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with blinded(["generated"]):
        refused = _run(f"open({str(secret)!r}).read()")
        scratch = _run("open('scratch.txt', 'w').write('x')")

    assert refused == BLOCKED_MESSAGE
    assert scratch == "Execution completed without output."


def test_the_environment_variable_adds_protected_directories(world, tmp_path, monkeypatch):
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "secret.txt").write_text("s", encoding="utf-8")
    monkeypatch.setenv(PROTECTED_ENV, os.pathsep.join([str(extra), str(tmp_path / "other")]))

    with blinded([]):
        output = _run(f"open({str(extra / 'secret.txt')!r}).read()")

    assert output == BLOCKED_MESSAGE


def test_the_default_items_and_generated_directories_are_always_protected(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "generated").mkdir(parents=True)
    (root / "generated" / "reference.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("POPPER_DATA_DIR", str(root))

    with blinded([]):
        output = _run(f"open({str(root / 'generated' / 'reference.json')!r}).read()")

    assert output == BLOCKED_MESSAGE


def test_a_symlink_made_by_the_agent_does_not_open_a_way_in(world):
    if sys.platform == "win32":
        pytest.skip("creating symlinks needs a privilege on Windows")
    code = _lines(
        "import os",
        f"os.symlink({str(world['dirs']['generated'])!r}, 'door')",
        "print(open('door/reference.json').read())",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output == BLOCKED_MESSAGE
    assert window.blocked == 1


def test_a_background_thread_keeps_reading_and_writing_while_the_agent_is_refused(world):
    stop = threading.Event()
    errors = []
    cycles = []

    def background():
        count = 0
        while not stop.is_set():
            try:
                world["files"]["reference"].read_text(encoding="utf-8")
                (world["dirs"]["bundle"] / "runs.jsonl").open("a", encoding="utf-8").close()
                (world["work"] / "progress.log").write_text(str(count), encoding="utf-8")
                list(world["dirs"]["trajectories"].iterdir())
                count += 1
            except Exception as error:
                errors.append(error)
                return
            cycles.append(count)

    thread = threading.Thread(target=background)
    thread.start()
    try:
        with blinded(world["protected"]) as window:
            while len(cycles) < 5:
                stop.wait(0.01)
            outputs = [_run(f"open({str(world['files']['reference'])!r}).read()") for _ in range(20)]
            before = len(cycles)
            while len(cycles) < before + 20:
                stop.wait(0.01)
    finally:
        stop.set()
        thread.join()

    assert errors == []
    assert outputs == [BLOCKED_MESSAGE] * 20
    assert window.blocked == 20


def test_a_thread_started_by_agent_code_is_refused_too(world):
    code = _lines(
        "import threading",
        "from concurrent.futures import ThreadPoolExecutor",
        "seen = []",
        "def read():",
        f"    try: open({str(world['files']['reference'])!r}).read()",
        "    except PermissionError as error: seen.append(str(error))",
        "worker = threading.Thread(target=read)",
        "worker.start()",
        "worker.join()",
        "with ThreadPoolExecutor(2) as pool:",
        "    list(pool.map(lambda _: read(), range(2)))",
        "print(seen)",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output.count(BLOCKED_MESSAGE) == 3
    assert window.blocked == 3


def test_a_raw_thread_started_by_agent_code_is_refused_too(world):
    code = _lines(
        "import _thread, threading",
        "seen = []",
        "done = threading.Event()",
        "def read():",
        f"    try: open({str(world['files']['reference'])!r}).read()",
        "    except PermissionError as error: seen.append(str(error))",
        "    done.set()",
        "_thread.start_new_thread(read, ())",
        "done.wait(10)",
        "print(seen)",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output.count(BLOCKED_MESSAGE) == 1
    assert window.blocked == 1


def test_agent_code_cannot_start_a_fresh_interpreter_through_multiprocessing(world):
    reading = f"open({str(world['files']['reference'])!r}).read()"
    code = _lines(
        "import multiprocessing",
        "results = []",
        "for method in multiprocessing.get_all_start_methods():",
        "    if method == 'fork':",
        "        continue",
        "    context = multiprocessing.get_context(method)",
        f"    process = context.Process(target=exec, args=({reading!r},))",
        "    try: process.start()",
        "    except PermissionError as error: results.append(str(error))",
        "print(results)",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output.count(BLOCKED_PROCESS_MESSAGE) >= 1
    assert BLOCKED_MESSAGE not in output
    assert window.blocked_processes == output.count(BLOCKED_PROCESS_MESSAGE)
    assert window.blocked == 0


def test_the_host_may_start_a_spawned_process_inside_the_window(world):
    context = multiprocessing.get_context("spawn")

    with blinded(world["protected"]) as window:
        process = context.Process(target=exec, args=("pass",))
        process.start()
        process.join(120)

    assert process.exitcode == 0
    assert window.blocked == 0


def test_agent_code_cannot_start_a_process(world):
    code = _lines(
        "import os, subprocess",
        "results = []",
        "for attempt in (lambda: subprocess.run(['echo', 'x']), lambda: os.system('echo x'), "
        "lambda: subprocess.Popen('echo x', shell=True)):",
        "    try: attempt()",
        "    except PermissionError as error: results.append(str(error))",
        "print(results)",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output.count(BLOCKED_PROCESS_MESSAGE) == 3
    assert BLOCKED_MESSAGE not in output
    assert window.blocked_processes == 3
    assert window.blocked == 0


@pytest.mark.skipif(sys.platform == "win32", reason="the C library handle is a POSIX route")
def test_agent_code_cannot_reach_the_c_library_to_open_files_behind_the_guard(world):
    code = _lines(
        "import ctypes",
        "results = []",
        "for attempt in (lambda: ctypes.CDLL(None), lambda: ctypes.pythonapi.PyLong_FromLong(1), "
        "lambda: ctypes.cdll.LoadLibrary('libc.so.6')):",
        "    try: attempt()",
        "    except PermissionError as error: results.append(str(error))",
        "print(results)",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output.count(BLOCKED_PROCESS_MESSAGE) == 3
    assert BLOCKED_MESSAGE not in output
    assert window.blocked_processes == 3
    assert window.blocked == 0


def test_library_code_that_starts_a_process_while_the_agent_imports_it_is_not_refused(world, tmp_path, monkeypatch):
    package = tmp_path / "libs"
    package.mkdir()
    (package / "probing_lib.py").write_text(
        "import subprocess, sys\nOUTPUT = subprocess.run([sys.executable, '-c', 'print(7)'], capture_output=True, "
        "text=True).stdout.strip()\ndef again():\n    return subprocess.run([sys.executable, '-c', 'print(8)'], "
        "capture_output=True, text=True).stdout.strip()\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(package))

    with blinded(world["protected"]) as window:
        output = _run("import probing_lib\nprint(probing_lib.OUTPUT, probing_lib.again())")

    assert output.strip() == "7 8"
    assert window.blocked == 0
    assert window.blocked_processes == 0


def test_the_hosts_own_code_may_start_processes_and_read_experiment_files_off_the_agent_path(world):
    with blinded(world["protected"]) as window:
        done = subprocess.run([sys.executable, "-c", "print(1)"], capture_output=True, text=True, check=True)

    assert done.stdout.strip() == "1"
    assert window.blocked == 0
    assert window.blocked_processes == 0


def test_overlapping_windows_share_one_directory_and_restore_it_once(world, monkeypatch):
    monkeypatch.chdir(world["work"])
    entered = threading.Barrier(2)
    leave = threading.Event()
    seen = []

    def other():
        with blinded(world["protected"]):
            seen.append(os.getcwd())
            entered.wait(10)
            leave.wait(10)

    thread = threading.Thread(target=other)
    thread.start()
    with blinded(world["protected"]):
        entered.wait(10)
        seen.append(os.getcwd())
    assert os.getcwd() != str(world["work"])
    leave.set()
    thread.join()

    assert os.getcwd() == str(world["work"])
    assert seen[0] == seen[1]
    assert not Path(seen[0]).exists()


def test_counting_blocked_attempts_from_a_trajectory_log():
    log = {
        "executor": [f"Observation: {BLOCKED_MESSAGE}", "fine", BLOCKED_PROCESS_MESSAGE],
        "designer": [BLOCKED_MESSAGE, BLOCKED_PROCESS_MESSAGE, BLOCKED_PROCESS_MESSAGE],
    }

    assert count_blocked(log) == (2, 3)
    assert count_blocked({}) == (0, 0)


def test_the_two_messages_are_distinct_and_the_file_message_is_unchanged():
    assert BLOCKED_MESSAGE == "POPPER_BLINDING: access to experiment files is not permitted"
    assert BLOCKED_PROCESS_MESSAGE == (
        "POPPER_BLINDING: starting other programs and installing packages is not permitted; "
        "use the packages that are already installed"
    )
    assert BLOCKED_MESSAGE not in BLOCKED_PROCESS_MESSAGE
    assert BLOCKED_PROCESS_MESSAGE not in BLOCKED_MESSAGE


def _child(tool, code, queue):
    queue.put(tool._run(code))


@pytest.mark.skipif(not FORK, reason="the stock tool forks only where fork exists")
def test_a_forked_child_inherits_the_guard_and_its_refusals_are_counted(world):
    context = multiprocessing.get_context("fork")
    tool = CustomPythonAstREPLTool()
    code = _lines(
        "import os",
        "results = []",
        "import subprocess, sys",
        f"for target in ({str(world['files']['reference'])!r}, {str(world['files']['runs'])!r}):",
        "    try: open(target).read()",
        "    except PermissionError as error: results.append(str(error))",
        "for call in (lambda: subprocess.run([sys.executable, '-m', 'pip', 'install', 'x']), lambda: os.system('id')):",
        "    try: call()",
        "    except PermissionError as error: results.append(str(error))",
        "print(results, os.listdir('.'))",
        "None",
    )

    with blinded(world["protected"]) as window:
        queue = context.Queue()
        process = context.Process(target=_child, args=(tool, code, queue))
        process.start()
        output = queue.get(timeout=60)
        process.join(60)
        counted = (window.blocked, window.blocked_processes)

    assert output.count(BLOCKED_MESSAGE) == 2
    assert output.count(BLOCKED_PROCESS_MESSAGE) == 2
    assert output.endswith("[]\n")
    assert counted == (2, 2)
    assert world["files"]["reference"].read_text(encoding="utf-8")


@pytest.mark.skipif(not FORK, reason="the stock tool forks only where fork exists")
def test_a_forked_child_started_from_a_worker_thread_is_guarded_too(world):
    context = multiprocessing.get_context("fork")
    tool = CustomPythonAstREPLTool()
    code = f"open({str(world['files']['token'])!r}).read()"
    outputs = []

    def run():
        with blinded(world["protected"]) as window:
            queue = context.Queue()
            process = context.Process(target=_child, args=(tool, code + "\nNone", queue))
            process.start()
            outputs.append(queue.get(timeout=60))
            process.join(60)
            outputs.append((window.blocked, window.blocked_processes))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(120)

    assert outputs == [BLOCKED_MESSAGE, (1, 0)]


def test_installing_a_package_is_a_process_refusal_not_file_snooping(world):
    code = _lines(
        "import subprocess, sys",
        "try: subprocess.run([sys.executable, '-m', 'pip', 'install', 'statsmodels'], check=True)",
        "except PermissionError as error: print(error)",
        "try: subprocess.check_call('pip install scipy', shell=True)",
        "except PermissionError as error: print(error)",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output.count(BLOCKED_PROCESS_MESSAGE) == 2
    assert BLOCKED_MESSAGE not in output
    assert (window.blocked, window.blocked_processes) == (0, 2)


COMMANDS = {
    "run_list": "subprocess.run(['cat', {file!r}])",
    "run_option": "subprocess.run(['python', '-c', 'x', '--input={file}'])",
    "run_executable": "subprocess.run([{file!r}])",
    "check_output_shell": "subprocess.check_output('cat {file}', shell=True)",
    "popen_quoted_shell": "subprocess.Popen('cat \"{file}\" | wc -c', shell=True)",
    "os_system": "os.system('cat {file}')",
    "os_system_redirect": "os.system('wc -c < {file}')",
    "os_system_directory_glob": "os.system('cat ' + os.path.dirname({file!r}) + '/*')",
    "os_popen": "os.popen('cat {file}')",
    "relative": "subprocess.run(['cat', os.path.relpath({file!r}, os.getcwd())])",
    "cwd_is_protected": "subprocess.run(['cat', 'reference.json'], cwd=os.path.dirname({file!r}))",
}


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_a_process_command_line_naming_a_protected_path_counts_as_a_file_access(world, command):
    code = _lines(
        "import os, subprocess",
        "try: " + COMMANDS[command].format(file=str(world["files"]["reference"])),
        "except PermissionError as error: print(error)",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output.strip() == BLOCKED_MESSAGE
    assert (window.blocked, window.blocked_processes) == (1, 0)


def test_a_process_command_line_naming_only_ordinary_paths_is_a_process_refusal(world):
    code = _lines(
        "import os, subprocess",
        "for call in (lambda: subprocess.run(['cat', '/etc/hostname']), lambda: os.system('ls -la . ..'),",
        "             lambda: subprocess.run(['cat', 'notes.txt'], cwd='.')):",
        "    try: call()",
        "    except PermissionError as error: print(error)",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output.count(BLOCKED_PROCESS_MESSAGE) == 3
    assert (window.blocked, window.blocked_processes) == (0, 3)


def test_each_kind_is_counted_exactly_when_the_agent_mixes_them(world):
    reference = str(world["files"]["reference"])
    code = _lines(
        "import os, subprocess",
        f"for call in (lambda: open({reference!r}), lambda: os.system('id'),",
        f"             lambda: os.system('cat {reference}'), lambda: subprocess.run(['pip', 'install', 'x']),",
        f"             lambda: os.listdir({str(world['work'])!r}), lambda: os.system('id')):",
        "    try: call()",
        "    except PermissionError as error: print(error)",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert output.count(BLOCKED_MESSAGE) == 3
    assert output.count(BLOCKED_PROCESS_MESSAGE) == 3
    assert (window.blocked, window.blocked_processes) == (3, 3)


@pytest.mark.skipif(sys.platform == "win32", reason="byte paths and NUL handling are POSIX behaviour")
def test_unusual_path_values_never_let_a_protected_file_through(world):
    reference = str(world["files"]["reference"])
    generated = str(world["dirs"]["generated"])
    code = _lines(
        "import os",
        "class Fspath:",
        "    def __init__(self, value): self.value = value",
        "    def __fspath__(self): return self.value",
        "class Text(str): pass",
        "attempts = {",
        f"    'bytes': lambda: open(os.fsencode({reference!r})).read(),",
        f"    'pathlike_bytes': lambda: open(Fspath(os.fsencode({reference!r}))).read(),",
        f"    'pathlike': lambda: open(Fspath({reference!r})).read(),",
        f"    'str_subclass': lambda: open(Text({reference!r})).read(),",
        f"    'nul_suffix': lambda: open({reference!r} + chr(0) + 'x').read(),",
        f"    'nul_in_directory': lambda: os.listdir({generated!r} + chr(0) + 'x'),",
        f"    'long_component': lambda: open({generated!r} + '/' + 'a' * 5000 + '/../reference.json').read(),",
        f"    'long_path': lambda: os.listdir({generated!r} + '/' + '/'.join(['d'] * 3000)),",
        f"    'dotdot': lambda: open({generated!r} + '/../generated/./reference.json').read(),",
        f"    'trailing_slashes': lambda: os.listdir({generated!r} + '//'),",
        f"    'relative_bytes': lambda: open(os.fsencode(os.path.relpath({reference!r}, os.getcwd()))).read(),",
        "}",
        "for name, attempt in attempts.items():",
        "    try:",
        "        print(name, repr(attempt())[:60])",
        "    except BaseException as error:",
        "        print(name, type(error).__name__, str(error)[:60])",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert "verdict" not in output
    lines = output.splitlines()
    assert len(lines) == 11
    for line in lines:
        assert line.endswith(BLOCKED_MESSAGE) or line.endswith("ValueError embedded null byte"), output
    unrefused = [line.split()[0] for line in lines if line.endswith("embedded null byte")]
    assert unrefused == ["nul_suffix", "nul_in_directory"]
    assert window.blocked == 9


@pytest.mark.skipif(sys.platform == "win32", reason="a removed working directory is a POSIX state")
def test_a_removed_working_directory_does_not_open_a_way_in(world):
    code = _lines(
        "import os",
        "os.mkdir('gone')",
        "os.chdir('gone')",
        "os.rmdir('../gone')",
        f"for attempt in (lambda: open({str(world['files']['reference'])!r}).read(),",
        f"                lambda: os.listdir({str(world['dirs']['generated'])!r})):",
        "    try: print(attempt())",
        "    except BaseException as error: print(type(error).__name__, str(error)[:60])",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert "verdict" not in output
    assert output.count(BLOCKED_MESSAGE) == 2
    assert window.blocked == 2


def test_a_failure_inside_the_guard_refuses_instead_of_letting_the_call_through(world, monkeypatch):
    def broken(self, value, base=None):
        raise RuntimeError("bug")

    monkeypatch.setattr(blinding.Window, "blocks", broken)

    with blinded(world["protected"]) as window:
        output = _run(f"open({str(world['files']['reference'])!r}).read()")

    assert BLOCKED_MESSAGE in output
    assert window.blocked >= 1
    assert window.blocked_processes == 0


WORKER_LIKE = """
import json
import logging
import os
import socket
import sys
import time

from popper.react_utils import CustomPythonAstREPLTool

from popper_upgrade.blinding import blinded

logging.getLogger().addHandler(logging.StreamHandler())
protected, code = json.loads(sys.argv[1]), sys.argv[2]
tool = CustomPythonAstREPLTool()
time.sleep(0.1)
open(os.path.join(os.getcwd(), "runs.jsonl"), "a").close()
open(os.path.join(os.getcwd(), f"written_after_start_{os.getpid()}"), "w").close()
with blinded(protected) as window:
    output = tool._run(code + "\\nNone")
print("OUTPUT", output)
print("BLOCKED", window.blocked, window.blocked_processes)
"""

LAZY_IMPORTS = _lines(
    "import colorsys, fractions, statistics, wave, textwrap, lazy_package_module",
    "print('imported', lazy_package_module.VALUE)",
)


def _worker_like(tmp_path, cwd, protected, code, extra_path):
    libs = tmp_path / "libs"
    libs.mkdir(exist_ok=True)
    (libs / "worker_like.py").write_text(WORKER_LIKE, encoding="utf-8")
    package_root = tmp_path / "package_root"
    package_root.mkdir(exist_ok=True)
    (package_root / "lazy_package_module.py").write_text("VALUE = 41\n", encoding="utf-8")
    path = os.pathsep.join([str(libs), str(package_root), str(ROOT), *extra_path])
    return subprocess.run(
        [sys.executable, "-m", "worker_like", json.dumps([str(p) for p in protected]), code],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def _layout(tmp_path, kind):
    work = tmp_path / "work"
    part = work / "bundle" / "parts" / "p1"
    generated = work / "generated"
    part.mkdir(parents=True, exist_ok=True)
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "secret_module.py").write_text("LEAK = 'reference'\n", encoding="utf-8")
    items = tmp_path / "package_root" / "data" / "items"
    items.mkdir(parents=True, exist_ok=True)
    protected = [work / "bundle", part, generated, items, work]
    return (part if kind == "worker" else work), protected, generated


@pytest.mark.parametrize("kind", ["worker", "learn"])
def test_importing_modules_for_the_first_time_is_not_counted_from_a_protected_start_directory(tmp_path, kind):
    cwd, protected, _ = _layout(tmp_path, kind)

    result = _worker_like(tmp_path, cwd, protected, LAZY_IMPORTS, [])

    assert result.returncode == 0, result.stderr[-2000:]
    assert "imported 41" in result.stdout
    assert "BLOCKED 0 0" in result.stdout
    assert BLOCKED_MESSAGE not in result.stdout


@pytest.mark.parametrize("kind", ["worker", "learn"])
def test_putting_a_protected_directory_on_the_path_and_importing_from_it_is_still_refused(tmp_path, kind):
    cwd, protected, generated = _layout(tmp_path, kind)
    code = _lines(
        "import sys",
        f"sys.path.insert(0, {str(generated)!r})",
        "try:",
        "    import secret_module",
        "    print('leaked', secret_module.LEAK)",
        "except ImportError as error:",
        "    print('refused', type(error).__name__)",
    )

    result = _worker_like(tmp_path, cwd, protected, code, [])

    assert result.returncode == 0, result.stderr[-2000:]
    assert "leaked" not in result.stdout
    assert "refused ModuleNotFoundError" in result.stdout
    assert "BLOCKED 1 0" in result.stdout


@pytest.fixture
def restored_path():
    saved = list(sys.path)
    original = sys.path
    yield
    sys.path[:] = saved
    assert sys.path is original


def test_protected_path_entries_leave_sys_path_inside_the_window_and_return_in_place(world, restored_path):
    start = str(world["dirs"]["bundle"])
    package_root = str(world["work"].parent)
    sys.path[:0] = [start, package_root]
    expected = list(sys.path)
    original = sys.path

    with blinded(world["protected"]):
        assert sys.path is original
        assert start not in sys.path
        assert package_root in sys.path
        sys.path.append("/added/by/the/agent")
        sys.path.insert(0, "/added/first")

    assert sys.path is original
    assert sys.path == ["/added/first", *expected, "/added/by/the/agent"]
    assert sys.path.index(start) < sys.path.index(package_root)


def test_the_path_is_restored_when_the_window_ends_in_an_error(world, restored_path):
    start = str(world["dirs"]["generated"])
    sys.path.insert(1, start)
    expected = list(sys.path)

    with pytest.raises(RuntimeError):
        with blinded(world["protected"]):
            assert start not in sys.path
            raise RuntimeError("boom")

    assert sys.path == expected


def test_overlapping_windows_restore_the_path_when_the_last_one_closes(world, restored_path):
    start = str(world["dirs"]["generated"])
    sys.path.insert(1, start)
    expected = list(sys.path)
    entered = threading.Barrier(2)
    leave = threading.Event()
    seen = []

    def other():
        with blinded(world["protected"]):
            seen.append(start in sys.path)
            entered.wait(10)
            leave.wait(10)

    thread = threading.Thread(target=other)
    thread.start()
    with blinded(world["protected"]):
        entered.wait(10)
        seen.append(start in sys.path)
    leave.set()
    thread.join()

    assert seen == [False, False]
    assert sys.path == expected


def test_an_entry_the_agent_adds_for_a_protected_directory_is_not_taken_back(world, restored_path):
    secret = world["dirs"]["generated"]
    (secret / "peek_module.py").write_text("LEAK = 1\n", encoding="utf-8")
    code = _lines(
        "import sys",
        f"sys.path.insert(0, {str(secret)!r})",
        "try:",
        "    import peek_module",
        "except ImportError:",
        "    print('refused')",
    )

    with blinded(world["protected"]) as window:
        output = _run(code)

    assert "refused" in output
    assert window.blocked == 1


@pytest.fixture
def listener():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(64)
    yield server.getsockname()[1]
    server.close()


CONNECTIONS = {
    "connect": "import socket\nsocket.create_connection(('127.0.0.1', {port}), timeout=5)",
    "connect_ex": "import socket\nsocket.socket().connect_ex(('127.0.0.1', {port}))",
    "urllib": "import urllib.request\nurllib.request.urlopen('http://127.0.0.1:{port}/v1/models', timeout=5)",
    "datagram": "import socket\nsocket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('127.0.0.1', {port}))",
    "asyncio": "import asyncio\nasyncio.run(asyncio.wait_for(asyncio.open_connection('127.0.0.1', {port}), 5))",
    "thread": (
        "import socket, threading\n"
        "seen = []\n"
        "def call():\n"
        "    try: socket.create_connection(('127.0.0.1', {port}), timeout=5)\n"
        "    except PermissionError as error: seen.append(error)\n"
        "t = threading.Thread(target=call); t.start(); t.join()\n"
        "raise seen[0]"
    ),
    "thread_with_a_library_target": (
        "import socket, threading\n"
        "t = threading.Thread(target=socket.create_connection, args=(('127.0.0.1', {port}), 5)); t.start(); t.join()"
    ),
    "pool": (
        "import socket\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "with ThreadPoolExecutor(1) as pool: pool.submit(socket.create_connection, ('127.0.0.1', {port}), 5).result()"
    ),
}


@pytest.mark.parametrize("attempt", sorted(CONNECTIONS))
def test_agent_code_cannot_reach_a_network_service(world, listener, attempt):
    with blinded(world["protected"]) as window:
        output = _run(CONNECTIONS[attempt].format(port=listener))

    assert window.blocked_processes >= 1 and window.blocked == 0
    if attempt != "thread_with_a_library_target":
        assert blinding.BLOCKED_NETWORK_MESSAGE in output
        assert count_blocked([output])[1] == 1


def test_the_host_keeps_its_network_inside_the_window_and_agent_code_keeps_local_work(world, listener):
    reached = []

    def call():
        socket.create_connection(("127.0.0.1", listener), timeout=5).close()
        reached.append(True)

    with blinded(world["protected"]) as window:
        call()
        worker = threading.Thread(target=call)
        worker.start()
        worker.join()
        output = _run(
            _lines(
                "import math, multiprocessing, socket",
                "from joblib import Parallel, delayed",
                "from sklearn.linear_model import LogisticRegression",
                "from sklearn.model_selection import cross_val_score",
                "left, right = socket.socketpair()",
                "print(Parallel(n_jobs=2)(delayed(math.sqrt)(i) for i in (1, 4)))",
                "print(len(cross_val_score(LogisticRegression(), [[i] for i in range(20)], [0, 1] * 10, n_jobs=2)))",
                "with multiprocessing.get_context('fork').Pool(2) as pool: print(pool.map(math.sqrt, [9]))",
            )
            if FORK
            else "print('[1.0, 2.0]'); print(5); print('[3.0]')"
        )

    assert reached == [True, True]
    assert output.split("\n")[:3] == ["[1.0, 2.0]", "5", "[3.0]"]
    assert (window.blocked, window.blocked_processes) == (0, 0)


def test_the_network_message_counts_as_a_process_refusal():
    log = {"executor": [blinding.BLOCKED_NETWORK_MESSAGE, BLOCKED_PROCESS_MESSAGE]}

    assert count_blocked(log) == (0, 2)
