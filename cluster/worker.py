import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

from cluster import common
from popper_upgrade.answers.items import default_generated_dir
from popper_upgrade.db.bundle import BundleSink
from popper_upgrade.db.snapshot import SnapshotSkillSource
from popper_upgrade.eval.run_experiment import (
    EXIT_SERVER_EXITED,
    _model_entry,
    await_server,
    run_single,
    server_exit_watch,
    server_responding,
)
from popper_upgrade.models import ServingError, attach_serving
from popper_upgrade.skills.embedding import Embedder

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
STRIPPED_ENV = ("HF_UPLOAD_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
FAULT_ENV = "POPPER_FAULT"
EXIT_FAULT = "worker_exit1"
FAULT_MARKER = ".fault_fired"


def worker_environment(base):
    env = {key: value for key, value in base.items() if key not in STRIPPED_ENV}
    env.update(THREAD_ENV)
    return env


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m cluster.worker")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--part-dir", required=True)
    parser.add_argument("--run-key", required=True, type=json.loads)
    parser.add_argument("--upstream-port", required=True, type=int)
    parser.add_argument("--environment", required=True, choices=("laptop", "cluster"))
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--examples-per-task", type=int)
    parser.add_argument("--tasks")
    parser.add_argument("--data-dir")
    parser.add_argument("--log", required=True)
    return parser.parse_args(argv)


def injected_fault(args, environ=None):
    environ = os.environ if environ is None else environ
    if not environ.get("POPPER_FAKE_BACKEND") or environ.get(FAULT_ENV) != EXIT_FAULT:
        return None
    marker = Path(args.part_dir).parent / FAULT_MARKER
    try:
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return None
    print(f"fault injected: {EXIT_FAULT}", file=sys.stderr)
    return 1


def _upstream_up(port):
    def probe():
        return server_responding(port)

    probe.exited = server_exit_watch()
    return await_server(probe)


def _execute(args):
    code = injected_fault(args)
    if code is not None:
        return code
    try:
        common._load_config()
        source = SnapshotSkillSource(args.library, Embedder())
        model_row = _model_entry(source, args.model)
        part_dir = Path(args.part_dir)
        sink = BundleSink(part_dir, source, peers=[part_dir.parent.parent])
        trajectories = part_dir / "trajectories"
        trajectories.mkdir(parents=True, exist_ok=True)
        if not _upstream_up(args.upstream_port):
            print(f"error: the upstream server on port {args.upstream_port} is not responding", file=sys.stderr)
            return EXIT_SERVER_EXITED
        with attach_serving(model_row, args.upstream_port) as counter:
            common._export_serving_environment(counter, model_row)
            run_single(
                args.spec,
                args.model,
                source,
                sink,
                args.environment,
                args.run_key,
                counter,
                counter.port,
                replicates=args.replicates,
                per_task=args.examples_per_task,
                data_dir=args.data_dir or str(default_generated_dir()),
                trajectory_dir=trajectories,
                tasks=args.tasks.split(",") if args.tasks else None,
            )
    except (common.SetupError, ValueError, KeyError, OSError, ServingError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def absolute(args):
    for name in ("spec", "library", "part_dir", "log", "data_dir"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, str(Path(value).resolve()))
    return args


def main(argv=None):
    args = absolute(parse_args(argv))
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", buffering=1) as handle, contextlib.redirect_stdout(handle):
        with contextlib.redirect_stderr(handle):
            return _execute(args)


if __name__ == "__main__":
    sys.exit(main())
