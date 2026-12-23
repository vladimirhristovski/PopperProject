import os
import re
import shutil
import signal
import subprocess
from pathlib import Path

import pytest
import yaml

from cluster import job as job_module
from cluster import resources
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
        "#SBATCH --cpus-per-task=@CPUS@",
        "#SBATCH --mem=@MEM@G",
        "#SBATCH --time=24:00:00",
        "#SBATCH --output=popper_%j.log",
        "#SBATCH --signal=B:TERM@900",
        "#SBATCH --open-mode=append",
        "#SBATCH --no-requeue",
    ):
        assert line in text
    assert "--max-hours 22" in text and "POPPER_AUTO_RESUBMIT" in text
    assert "--dependency=afterany:$SLURM_JOB_ID" in text
    assert "done.marker" in text
    assert text.splitlines()[-1] == "exec singularity run --nv popper_qwen.sif --max-hours 22"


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
def test_a_refused_resubmission_warns_and_still_runs_the_job(template_run, tmp_path):
    (tmp_path / "bin" / "sbatch").write_text('#!/bin/bash\necho "sbatch refused" >&2\nexit 1\n', encoding="utf-8")

    done, issued = template_run(resubmit="1")

    assert done.returncode == 0
    assert issued == ["singularity"]
    assert "WARNING: the automatic resubmission was refused" in done.stderr


@needs_bash
@pytest.mark.parametrize("marker", ["done.marker", "failed.marker"])
def test_template_exits_early_and_says_why_on_either_marker(template_run, marker):
    done, issued = template_run(resubmit="1", markers=(marker,))

    assert issued == []
    assert marker in done.stdout + done.stderr
    assert done.returncode == 0


def test_rendered_template_uses_derived_values_and_exec():
    rendered = resources.render_sbatch(TEMPLATE.read_text(encoding="utf-8"), workers=3)
    lines = rendered.splitlines()
    assert f"#SBATCH --mem={resources.required_mem_gib(3)}G" in lines
    assert f"#SBATCH --cpus-per-task={resources.required_cpus(3)}" in lines
    assert "#SBATCH --signal=B:TERM@900" in lines and "#SBATCH --open-mode=append" in lines
    assert "@MEM@" not in rendered and "@CPUS@" not in rendered
    assert lines[-1] == "exec singularity run --nv popper_qwen.sif --max-hours 22"
    assert re.search(r"^#SBATCH --mem=[0-9]+G$", rendered, re.MULTILINE)


def test_sbatch_template_command_prints_the_rendered_template(capsys):
    assert job_module.main(["sbatch-template", "--workers", "3"]) == 0
    printed = capsys.readouterr().out
    assert printed == resources.render_sbatch(TEMPLATE.read_text(encoding="utf-8"), workers=3)
    assert job_module.main(["sbatch-template"]) == 0
    default = capsys.readouterr().out
    assert f"#SBATCH --mem={resources.required_mem_gib(resources.DEFAULT_WORKERS)}G" in default


def test_no_hand_written_memory_literal():
    sources = [*sorted((ROOT / "cluster").glob("*.py")), TEMPLATE, DEF]
    pattern = re.compile(r"--mem=\d|\b\d+G\b")
    offenders = [
        f"{path.name}:{number}"
        for path in sources
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders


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
    assert 'exec /opt/popper-env/bin/python -m cluster.job sbatch-template "$@"' in runscript
    assert "cat /opt/popper/cluster/sbatch_template.sh" not in runscript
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
def test_every_gate_seven_asserts_each_archive_member_with_its_own_grep():
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    for job in ("build-upgrade", "build-modern", "build-qwen"):
        gate = next(step["run"] for step in document["jobs"][job]["steps"] if step["name"].startswith("Gate 7,"))
        assert "tar -tzf" in gate and "| grep -E '/(" not in gate
        assert "for MEMBER in manifest.json summary.md summary.csv runs.jsonl" in gate
        assert 'grep -E "/${MEMBER//./[.]}$" members.txt' in gate
    qwen = next(step["run"] for step in document["jobs"]["build-qwen"]["steps"] if step["name"].startswith("Gate 7,"))
    for member in ("freeze.json", "judge_canary.json", "data_manifest.json", "data_reference.json"):
        assert member in qwen.split("for MEMBER in")[1].split("; do")[0]


@needs_workflow
def test_every_build_prints_the_sif_checksum_and_records_it_with_the_hf_revision():
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    sifs = {
        "build": "popper_llama.sif",
        "build-upgrade": "popper_upgrade.sif",
        "build-modern": "popper_modern.sif",
        "build-qwen": "popper_qwen.sif",
    }
    for job, sif in sifs.items():
        steps = {step["name"]: step.get("run", "") for step in document["jobs"][job]["steps"]}
        assert f"sha256sum {sif} | tee {sif}.sha256" in steps["Build SIF"]
        upload = steps["Upload SIF to Hugging Face"]
        assert f"SIF={sif}" in upload
        assert 'sif + ".sha256"' in upload and "commit.oid" in upload and "GITHUB_STEP_SUMMARY" in upload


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
    assert "sbatch-template" in ten and "^#SBATCH --mem=[0-9]+G$" in ten and "--signal=B:TERM@900" in ten
    assert "64G" not in ten
    assert "POPPER_FAKE_BACKEND=1" in eleven and " smoke" in eleven and "SMOKE PASS" in eleven


@needs_workflow
def test_gates_twelve_to_fourteen_assert_the_specific_lines_after_gate_eleven():
    steps = _steps()
    names = list(steps)
    for number in (12, 13, 14):
        assert any(name.startswith(f"Gate {number},") for name in names), number
    order = [next(i for i, name in enumerate(names) if name.startswith(f"Gate {n},")) for n in (11, 12, 13, 14)]
    assert order == sorted(order)
    assert order[-1] < names.index("Upload SIF to Hugging Face")
    twelve, thirteen, fourteen = (
        next(run for name, run in steps.items() if name.startswith(f"Gate {n},")) for n in (12, 13, 14)
    )
    assert "SO_REUSEADDR" in twelve.split("s.bind")[0]
    for gate in (twelve, thirteen, fourteen):
        assert "POPPER_FAKE_BACKEND=1" in gate and "apptainer run" in gate and "--skip-preflight" in gate
        assert "Traceback" in gate and "|| RC=$?" in gate and 'test "${RC}" -eq 0' in gate
    assert "8000" in twelve and "8002" in twelve and "Serving ports:" in twelve
    assert "until grep -q holding holder.txt" not in twelve
    assert "seq 1 60" in twelve and "grep -q holding holder.txt && break" in twelve
    assert twelve.index("seq 1 60") < twelve.rindex("grep -q holding holder.txt")
    assert twelve.count("grep -q holding holder.txt") == 2
    assert twelve.index("seq 1 60") < twelve.index("apptainer run")
    assert "vLLM 8000, usage proxy 8001, stock proxy 8002" in twelve
    assert "hf_upload_token.txt" in thirteen and "HF_ENDPOINT=http://127.0.0.1:1" in thirteen
    assert "found hf_upload_token.txt" in thirteen and "no Hugging Face upload token" in thirteen
    assert "POPPER_CGROUP_ROOT" in fourteen and "memory.max" in fourteen and "memory gate hold" in fourteen
