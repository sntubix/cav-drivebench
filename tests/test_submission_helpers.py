"""A team may add modules of its own to submission/ and import them from a seam file.

They load from the submission directory and nowhere else, never write bytecode
into it, and work in every seam, including the observation, which the scheduler
calls on its worker thread, in the gates and in the race alike.
"""

from __future__ import annotations

import hashlib
import json
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from metadrive_starter.cli import main
from metadrive_starter.config import config_from_dict
from metadrive_starter.gates import (
    TREE_UNCHANGED,
    GatePlan,
    file_hashes,
    GateScenario,
    GateStatus,
    run_gates,
)
from metadrive_starter.submission import (
    SubmissionError,
    load_arbitration,
    load_controller,
    load_observation,
    load_request_policy,
)

from test_gates import ARBITRATION, OBSERVATION, REQUEST_POLICY, WELL_BEHAVED, _vla_base

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RACE = PROJECT_ROOT / "tests/fixtures/race/race-v2-sample.yaml"

SEAMS = {
    "controller.py": (load_controller, WELL_BEHAVED),
    "observation.py": (load_observation, OBSERVATION),
    "arbitration.py": (load_arbitration, ARBITRATION),
    "request_policy.py": (load_request_policy, REQUEST_POLICY),
}
IMPORTS = (
    "from . import helpers\nVALUE = helpers.VALUE",
    "from .helpers import VALUE",
    "from submission import helpers\nVALUE = helpers.VALUE",
    "from .tools.numbers import VALUE",
)


def _write(directory: Path, files: dict[str, str]) -> Path:
    for name, source in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    return directory


def _module(filename: str) -> object:
    return sys.modules[f"submission.{Path(filename).stem}"]


@pytest.mark.parametrize("statement", IMPORTS, ids=["module", "name", "absolute", "package"])
@pytest.mark.parametrize("filename", SEAMS)
def test_every_seam_imports_a_module_beside_it(
    tmp_path: Path, filename: str, statement: str
) -> None:
    load, source = SEAMS[filename]
    submission = _write(
        tmp_path / "team",
        {
            filename: source + "\n" + statement + "\n",
            "helpers.py": "VALUE = 41\n",
            "tools/__init__.py": "",
            "tools/numbers.py": "VALUE = 41\n",
        },
    )

    load(submission)

    assert _module(filename).VALUE == 41
    assert not list(submission.rglob("__pycache__"))


def test_each_submission_imports_its_own_modules(tmp_path: Path) -> None:
    teams = {
        name: _write(
            tmp_path / name,
            {
                "controller.py": WELL_BEHAVED + "\nfrom . import helpers\nVALUE = helpers.VALUE\n",
                "helpers.py": f"VALUE = {value!r}\n",
            },
        )
        for name, value in (("a", "team a"), ("b", "team b"))
    }

    for name in ("a", "b", "a"):
        load_controller(teams[name])
        assert _module("controller.py").VALUE == f"team {name}"


def test_a_module_edited_between_loads_loads_again(tmp_path: Path) -> None:
    submission = _write(
        tmp_path / "team",
        {
            "controller.py": WELL_BEHAVED + "\nfrom .helpers import VALUE\n",
            "helpers.py": "VALUE = 1\n",
        },
    )
    load_controller(submission)
    (submission / "helpers.py").write_text("VALUE = 2\n", encoding="utf-8")

    load_controller(submission)

    assert _module("controller.py").VALUE == 2


def test_a_name_the_submission_lacks_is_never_found_elsewhere(tmp_path: Path) -> None:
    # yaml is installed, but it is not a module of this submission.
    submission = _write(
        tmp_path / "team", {"controller.py": WELL_BEHAVED + "\nfrom . import yaml\n"}
    )

    with pytest.raises(SubmissionError, match="cannot import name 'yaml' from 'submission'"):
        load_controller(submission)


def test_a_bare_import_of_a_module_beside_it_says_how_to_import_it(tmp_path: Path) -> None:
    submission = _write(
        tmp_path / "team",
        {"controller.py": WELL_BEHAVED + "\nimport helpers\n", "helpers.py": "VALUE = 1\n"},
    )

    with pytest.raises(SubmissionError, match=r"import a module beside it as `from \. import helpers`"):
        load_controller(submission)


# The observation imports its module only when the scheduler's worker thread first
# builds a request; every other seam imports one as it loads.
LAZY_OBSERVATION = OBSERVATION.replace(
    "    def build(self, request):\n",
    "    def build(self, request):\n"
    "        from . import lazy\n"
    "        lazy.record()\n",
)
LAZY = """
import threading

THREADS = []

def record():
    THREADS.append(threading.current_thread() is threading.main_thread())
"""


def _team_with_modules(directory: Path) -> Path:
    def importing(source: str) -> str:
        return source + "\nfrom . import helpers\nassert helpers.VALUE == 41\n"

    return _write(
        directory,
        {
            "controller.py": importing(WELL_BEHAVED),
            "observation.py": importing(LAZY_OBSERVATION),
            "arbitration.py": importing(ARBITRATION),
            "request_policy.py": importing(REQUEST_POLICY),
            "helpers.py": "VALUE = 41\n",
            "lazy.py": LAZY,
        },
    )


def test_the_gates_drive_a_submission_whose_seams_import_their_own_modules(
    tmp_path: Path,
) -> None:
    submission = _team_with_modules(tmp_path / "submission")
    plan = GatePlan(
        "test-helpers",
        "public",
        (GateScenario(scenario_id="straight", map="S", seed=0, horizon=30, par_steps=30),),
    )

    report = run_gates(submission, plan, base_config=_vla_base(), release_root=tmp_path)

    # The tree gate needs a release manifest, which a test root has not.
    driven = [result for result in report.results if result.gate != TREE_UNCHANGED]
    assert len(driven) == 6
    assert all(result.status is GateStatus.PASSED for result in driven), driven
    # The observation's module loaded on the worker thread, never the main one.
    threads = sys.modules["submission.lazy"].THREADS
    assert threads and not any(threads)
    assert not list(submission.rglob("__pycache__"))


def test_the_race_drives_a_submission_whose_seams_import_their_own_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(PROJECT_ROOT)
    submission = _team_with_modules(tmp_path / "team")
    # The sample race, each case cut to 3 s so the paced drive stays short.
    manifest = tmp_path / "race.yaml"
    manifest.write_text(
        SAMPLE_RACE.read_text(encoding="utf-8")
        .replace("horizon: 400", "horizon: 30")
        .replace("horizon: 300", "horizon: 30"),
        encoding="utf-8",
    )

    status = main(
        [
            "race",
            "--manifest",
            str(manifest),
            "--config",
            "configs/demo-vla-fixture.yaml",
            "--submission",
            str(submission),
            "--output-dir",
            str(tmp_path / "race"),
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert status == 0, report
    assert [run["status"] for run in report["runs"]] == ["completed", "completed"]
    threads = sys.modules["submission.lazy"].THREADS
    assert threads and not any(threads)
    assert threading.current_thread() is threading.main_thread()
    assert not list(submission.rglob("__pycache__"))


# --- Review of 2 December: each directory keeps its own modules -----------------


def test_an_object_of_one_submission_keeps_its_own_modules_after_another_loads(
    tmp_path: Path,
) -> None:
    lazy = (
        "class ObservationBuilder:\n"
        "    def __init__(self, settings):\n"
        "        pass\n"
        "    def build(self, request):\n"
        "        from . import helpers\n"
        "        return helpers.VALUE\n"
    )
    a = _write(tmp_path / "a", {"observation.py": lazy, "helpers.py": "VALUE = 'team a'\n"})
    b = _write(tmp_path / "b", {"observation.py": lazy, "helpers.py": "VALUE = 'team b'\n"})
    c = _write(tmp_path / "c", {"observation.py": lazy.replace("from . import helpers", "helpers = None")})
    builder = load_observation(a)(None)

    # Team b's own module, and a team with none: neither reaches team a's object.
    assert load_observation(b)(None).build(None) == "team b"
    load_observation(c)

    assert builder.build(None) == "team a"


def test_an_edit_behind_an_unchanged_module_loads_again(tmp_path: Path) -> None:
    submission = _write(
        tmp_path / "team",
        {
            "controller.py": WELL_BEHAVED + "\nfrom .helpers import VALUE\n",
            "helpers.py": "from .gains import VALUE\n",
            "gains.py": "VALUE = 1\n",
        },
    )
    load_controller(submission)
    (submission / "gains.py").write_text("VALUE = 2\n", encoding="utf-8")

    load_controller(submission)

    assert _module("controller.py").VALUE == 2


def test_a_seam_another_seam_imports_is_one_module(tmp_path: Path) -> None:
    submission = _write(
        tmp_path / "team",
        {
            "controller.py": WELL_BEHAVED + "\nSTATE = []\n",
            "observation.py": OBSERVATION + "\nfrom . import controller\n",
        },
    )
    load_observation(submission)
    load_controller(submission)

    assert _module("observation.py").controller is _module("controller.py")
    controller = load_controller(submission)(config_from_dict({}).controller)
    assert type(controller).__module__ == "submission.controller"


def test_the_finder_ignores_a_dotted_name_that_is_not_a_submissions(tmp_path: Path) -> None:
    load_controller(_write(tmp_path / "team", {"controller.py": WELL_BEHAVED}))
    finder = next(entry for entry in sys.meta_path if type(entry).__name__ == "_SubmissionPackages")

    # A name of no submission is left to the other finders, whatever its path.
    assert finder.find_spec("no_such_root_package.child", [str(tmp_path)]) is None


def test_a_submission_init_is_never_run(tmp_path: Path) -> None:
    submission = _write(
        tmp_path / "team",
        {
            "__init__.py": "raise RuntimeError('never run')\n",
            "controller.py": WELL_BEHAVED + "\nfrom . import helpers\n",
            "helpers.py": "VALUE = 1\n",
        },
    )

    load_controller(submission)

    assert _module("controller.py").helpers.VALUE == 1


def test_the_hand_in_hash_covers_files_in_a_teams_own_folders(tmp_path: Path) -> None:
    submission = _write(
        tmp_path / "team",
        {
            "controller.py": WELL_BEHAVED,
            "tools/__init__.py": "",
            "tools/gains.py": "KP = 1\n",
            "tools/__pycache__/gains.cpython-311.pyc": "cache",
            ".ipynb_checkpoints/controller-checkpoint.py": "old",
        },
    )
    before = file_hashes(submission)
    (submission / "tools" / "gains.py").write_text("KP = 2\n", encoding="utf-8")

    after = file_hashes(submission)

    assert set(before) == {"controller.py", "tools/__init__.py", "tools/gains.py"}
    assert before["tools/gains.py"] != after["tools/gains.py"]
    assert before["controller.py"] == after["controller.py"]


def test_a_hand_in_with_files_only_at_its_top_keeps_its_hashes(tmp_path: Path) -> None:
    submission = _write(
        tmp_path / "team",
        {
            "controller.py": WELL_BEHAVED,
            "agent.yaml": "controller: {}\n",
            ".DS_Store": "finder",
            "__pycache__/controller.cpython-311.pyc": "cache",
        },
    )

    # The hashes every gate report recorded before team folders were hashed.
    assert file_hashes(submission) == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(submission.iterdir())
        if path.is_file()
    }
