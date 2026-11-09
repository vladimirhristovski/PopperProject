import os
import re
import shutil
import signal
import subprocess
from pathlib import Path

import pytest
import yaml

from popper_upgrade.tests.test_job_run import _run

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "cluster" / "sbatch_template.sh"
DEF = ROOT / "cluster" / "popper_qwen.def"
WORKFLOW = ROOT / ".github" / "workflows" / "build-sif.yml"
needs_workflow = pytest.mark.skipif(not WORKFLOW.exists(), reason="the workflow file is not in this image")


def test_template_has_required_directives_and_resubmit_guard():
    text = TEMPLATE.read_text(encoding="utf-8")
    for line in (
        "#SBATCH --gres=gpu:1",
        "#SBATCH --cpus-per-task=16",
        "#SBATCH --mem=64G",
        "#SBATCH --time=24:00:00",
        "#SBATCH --output=popper_%j.log",
    ):
        assert line in text
    assert "--max-hours 22" in text and "POPPER_AUTO_RESUBMIT" in text
    assert "--dependency=afterany:$SLURM_JOB_ID" in text
    assert "done.marker" in text
    assert "singularity run --nv popper_qwen.sif --max-hours 22" in text


def test_template_is_strict_bash_without_comments():
    lines = TEMPLATE.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "#!/bin/bash"
    assert "set -euo pipefail" in lines
    assert not [line for line in lines[1:] if line.startswith("#") and not line.startswith("#SBATCH ")]


def test_resubmission_is_opt_in_and_only_when_not_done():
    text = TEMPLATE.read_text(encoding="utf-8")
    assert re.search(r'if \[ "\${POPPER_AUTO_RESUBMIT:-0}" = "1" \]; then', text)
    assert text.index("POPPER_AUTO_RESUBMIT") < text.index("sbatch --dependency") < text.index("singularity run")


def test_markers_are_checked_before_resubmitting_or_running():
    text = TEMPLATE.read_text(encoding="utf-8")
    assert "done.marker" in text and "failed.marker" in text
    assert text.index("set -euo pipefail") < text.index("done.marker") < text.index("POPPER_AUTO_RESUBMIT")
    assert text.index("failed.marker") < text.index("sbatch --dependency") < text.index("singularity run")


@pytest.fixture
def template_run(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.txt"
    for name in ("sbatch", "singularity"):
        stub = bin_dir / name
        stub.write_text(f'#!/bin/bash\necho "{name} $*" >> "{calls}"\n', encoding="utf-8")
        stub.chmod(0o755)
    workdir = tmp_path / "work"
    workdir.mkdir()

    def run(resubmit=None, markers=()):
        calls.unlink(missing_ok=True)
        for marker in markers:
            (workdir / marker).write_text("why", encoding="utf-8")
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "SLURM_JOB_ID": "77"}
        env.pop("POPPER_AUTO_RESUBMIT", None)
        if resubmit is not None:
            env["POPPER_AUTO_RESUBMIT"] = resubmit
        done = subprocess.run(
            ["bash", str(TEMPLATE)], cwd=workdir, env=env, capture_output=True, text=True, check=False
        )
        issued = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
        return done, [line.split()[0] for line in issued]

    return run


needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not available")


@needs_bash
def test_template_runs_the_job_and_resubmits_only_when_opted_in(template_run):
    done, issued = template_run()
    assert done.returncode == 0 and issued == ["singularity"]

    done, issued = template_run(resubmit="1")
    assert issued == ["sbatch", "singularity"]
    assert done.returncode == 0


@needs_bash
@pytest.mark.parametrize("marker", ["done.marker", "failed.marker"])
def test_template_exits_early_and_says_why_on_either_marker(template_run, marker):
    done, issued = template_run(resubmit="1", markers=(marker,))

    assert issued == []
    assert marker in done.stdout + done.stderr
    assert done.returncode == 0


def test_done_marker_written_only_on_complete(job_env):
    marker = job_env.workdir / "done.marker"
    job_env.popper.on_validate = staticmethod(lambda n: signal.raise_signal(signal.SIGTERM) if n == 3 else None)

    assert _run(job_env) == 128 + signal.SIGTERM
    assert not marker.exists()

    job_env.popper.on_validate = None
    assert _run(job_env) == 0
    assert marker.is_file()


def test_def_runscript_has_sbatch_template_and_smoke_branches():
    text = DEF.read_text(encoding="utf-8")
    runscript = text.split("%runscript", 1)[1].split("%test", 1)[0]
    assert '[ "${1:-}" = "sbatch-template" ]' in runscript
    assert "exec cat /opt/popper/cluster/sbatch_template.sh" in runscript
    assert '[ "${1:-}" = "smoke" ]' in runscript
    assert "-m cluster.job smoke" in runscript
    assert '[ "${1:-}" = "canary" ]' in runscript


def test_def_test_section_pins_huggingface_hub():
    test = DEF.read_text(encoding="utf-8").split("%test", 1)[1]
    assert "huggingface_hub.__version__ == '0.30.0'" in test
    assert "/opt/popper-env/bin/python" in test.split("huggingface_hub", 1)[0].splitlines()[-1]


def _steps():
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return {step["name"]: step.get("run", "") for step in document["jobs"]["build-qwen"]["steps"]}


@needs_workflow
def test_workflow_keeps_gates_one_to_eight_and_adds_nine_to_eleven():
    names = list(_steps())
    for number in (1, 2, 3, 4, 6, 7, 8, 9, 10, 11):
        assert any(name.startswith(f"Gate {number},") for name in names), number
    assert names.index(next(n for n in names if n.startswith("Gate 8,"))) < names.index(
        next(n for n in names if n.startswith("Gate 9,"))
    )
    assert names[-1] == "Upload SIF to Hugging Face"


@needs_workflow
def test_gate_nine_runs_two_fake_workers_and_checks_the_recorded_runs():
    gate = next(run for name, run in _steps().items() if name.startswith("Gate 9,"))
    assert "POPPER_FAKE_BACKEND=1" in gate and "--workers 2" in gate and "--skip-preflight" in gate
    assert "Traceback" in gate and "bundle/parts/*.log" in gate and "resources.jsonl" in gate
    assert "the job stopped before this run finished" in gate
    assert "distinct" in gate or "len(ids)" in gate
    assert "tar.gz" not in gate.replace("popper_results_*.tar.gz", "").replace('"${ARCHIVE}"', "")


@needs_workflow
def test_gate_ten_and_eleven_use_the_new_runscript_branches():
    steps = _steps()
    ten = next(run for name, run in steps.items() if name.startswith("Gate 10,"))
    eleven = next(run for name, run in steps.items() if name.startswith("Gate 11,"))
    assert "sbatch-template" in ten and "#SBATCH --mem=64G" in ten
    assert "POPPER_FAKE_BACKEND=1" in eleven and " smoke" in eleven and "SMOKE PASS" in eleven
