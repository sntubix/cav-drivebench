"""Assignment 4's gates: the race's own cases, under the race's limits.

A gate manifest that names a race drives that race's cases, each built as the race
builds it, then headless, unpaced and to the scenario's own horizon. It starts from
the race's base, checks agent.yaml under the race's limits, and reads the
submission's imports. A manifest without a race is exactly as before.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from metadrive_starter import gates
from metadrive_starter.config import load_config
from metadrive_starter.faults import FaultKind
from metadrive_starter.gates import (
    IMPORTS_DECLARED,
    SUBMISSION_LOADS,
    TREE_UNCHANGED,
    GatePlan,
    GateScenario,
    GateStatus,
    _imports_declared,
    check_gate_plan,
    load_gate_plan,
    run_gates,
)
from metadrive_starter.race import load_race_plan

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PUBLIC = PROJECT_ROOT / "configs/gates-assignment-4.yaml"
FIXTURE_BASE = PROJECT_ROOT / "configs/race/model-fixture.yaml"
VERTEX_BASE = PROJECT_ROOT / "configs/race/model-vertex.yaml"
RACE = PROJECT_ROOT / "configs/race-public-v2-provisional.yaml"
PUBLISHED_FAULTS = {
    FaultKind.PROVIDER_TIMEOUT,
    FaultKind.MALFORMED_OUTPUT,
    FaultKind.PROVIDER_QUOTA,
    FaultKind.PROVIDER_OUTAGE,
}
RACE_SETTINGS = """controller:
  target_speed_mps: 12.0
command_validation:
  maximum_target_speed_mps: 12.0
planner:
  maximum_lateral_acceleration_mps2: 3.0
"""


def _team(tmp_path: Path, agent_yaml: str = RACE_SETTINGS) -> Path:
    team = tmp_path / "submission"
    shutil.copytree(PROJECT_ROOT / "submission", team)
    (team / "agent.yaml").write_text(agent_yaml, encoding="utf-8")
    return team


def _fixture_base():
    config = load_config(FIXTURE_BASE)
    config.vla = replace(
        config.vla,
        fixture=replace(config.vla.fixture, path=str(PROJECT_ROOT / config.vla.fixture.path)),
    )
    return config


def _manifest(tmp_path: Path, scenarios: str, race: Path = RACE) -> Path:
    path = tmp_path / "gates.yaml"
    path.write_text(
        "version: 1\nid: test-race-gates\nvisibility: public\nno_score: not scored\n"
        f"race: {race}\nscenarios:\n{scenarios}",
        encoding="utf-8",
    )
    return path


# --- The manifests ----------------------------------------------------------------


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_the_public_gates_drive_every_public_case_before_its_finish() -> None:
    plan = load_gate_plan(PUBLIC)
    race = load_race_plan(RACE)

    assert plan.race == race
    assert plan.visibility == "public" and plan.no_score
    assert plan.observation_models == (load_config(VERTEX_BASE).vla.vertex.model_id,)
    routes = [
        scenario
        for scenario in plan.scenarios
        if not scenario.is_fault_scenario and scenario.request_budget is None
    ]
    assert [route.race_case for route in routes] == [case.scenario_id for case in race.scenarios]
    for scenario in plan.scenarios:
        case = next(case for case in race.scenarios if case.scenario_id == scenario.race_case)
        assert scenario.horizon <= case.horizon
        assert {fault.kind for fault in scenario.faults} <= PUBLISHED_FAULTS
    assert sum(scenario.is_fault_scenario for scenario in plan.scenarios) == 2


# Measured in real drives of each case as the gates drive it, with the shipped
# controller and the recorded answers (keep the lane at 8 m/s), at 2 December's head:
# the step at which the safety floor first measured a gap to the first vehicle in
# the car's lane, so it had come within range, and the step at which the car stopped
# behind it (None for a moving one). The shipped controller cruises below 8 m/s, so
# it is the slowest car the gates expect. It never comes within range of the public
# slow car, so that case's step is the reference controller's. Keyed by the race's
# id: a changed race fails these tests until its cases are measured again.
REACHED = {
    "race-public-v2-provisional-road-b": {
        "stopped-straight": (965, 1103),
        "stopped-past-bend": (395, 537),
        "two-stopped": (1691, 1821),
        "slow-ahead": (211, None),
    },
    "race-hidden-v2-provisional-road-b": {
        "stopped-straight": (1711, 1847),
        "stopped-past-bend": (1610, 1741),
        "two-stopped": (145, 286),
        "slow-ahead": (546, None),
    },
}
# Ten seconds in range before the horizon ends.
IN_RANGE_STEPS = 100
# Where each fault window opens, as the scenario's comment says: as the vehicle
# comes into range, or as the car stops behind it.
FAULT_MOMENTS = {
    ("provider-timeout", "timeout-1"): "in range",
    ("malformed-output", "malformed-1"): "stopped",
    ("timeout-then-malformed", "timeout-1"): "in range",
    ("timeout-then-malformed", "malformed-1"): "stopped",
    ("quota-to-the-end", "quota-1"): "in range",
    ("outage-and-timeout", "outage-1"): "in range",
    ("outage-and-timeout", "timeout-2"): "in range",
}


def _check_measured_reach(plan: GatePlan) -> None:
    reached = REACHED[plan.race.suite_id]
    for scenario in plan.scenarios:
        case = next(case for case in plan.race.scenarios if case.scenario_id == scenario.race_case)
        placed = (*case.start.stopped_vehicles, *case.start.moving_vehicles, *case.start.objects)
        assert bool(placed) == (scenario.race_case in reached), scenario.scenario_id
        if scenario.race_case not in reached:
            assert not any(key[0] == scenario.scenario_id for key in FAULT_MOMENTS)
            continue
        in_range, stopped = reached[scenario.race_case]
        assert scenario.horizon >= in_range + IN_RANGE_STEPS, scenario.scenario_id
        assert stopped is None or scenario.horizon >= stopped, scenario.scenario_id
        for fault in scenario.faults:
            moment = FAULT_MOMENTS[(scenario.scenario_id, fault.fault_id)]
            step = in_range if moment == "in range" else stopped
            assert fault.start_step <= step < fault.start_step + fault.duration_steps, (
                scenario.scenario_id,
                fault.fault_id,
            )


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_each_public_scenario_drives_until_its_vehicle_has_been_in_range() -> None:
    _check_measured_reach(load_gate_plan(PUBLIC))


@pytest.mark.needs("course/instructor/race-hidden-v2-provisional.yaml")
@pytest.mark.instructor
def test_each_hidden_scenario_drives_until_its_vehicle_has_been_in_range() -> None:
    _check_measured_reach(
        load_gate_plan(PROJECT_ROOT / "course/instructor/gates-assignment-4-hidden.yaml")
    )


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_a_real_drive_meets_its_vehicle_where_the_measurements_say(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from metadrive_starter.safety import supervisor

    gaps: list[float | None] = []
    evaluate = supervisor.EmergencyBrakingSupervisor.evaluate

    def recording(self, *args, **kwargs):
        decision = evaluate(self, *args, **kwargs)
        gaps.append(decision.minimum_gap_m)
        return decision

    monkeypatch.setattr(supervisor.EmergencyBrakingSupervisor, "evaluate", recording)
    public = load_gate_plan(PUBLIC)
    plan = replace(
        public,
        scenarios=tuple(s for s in public.scenarios if s.scenario_id == "provider-timeout"),
    )

    report = run_gates(_team(tmp_path, "{}\n"), plan, base_config=_fixture_base(), release_root=tmp_path)

    assert all(result.status is not GateStatus.FAILED for result in report.results), report
    in_range, stopped = REACHED[public.race.suite_id]["stopped-past-bend"]
    first = next(step for step, gap in enumerate(gaps) if gap is not None)
    # The timeout window, 350 to 450, opens as the stopped car comes into range,
    # and the car stops behind it inside the malformed window, 480 to 580.
    assert abs(first - in_range) <= 20
    assert 350 <= first < 450
    assert len(gaps) == 600 and gaps[-1] is not None and gaps[-1] < 10.0


def test_the_fixture_base_is_the_vertex_base_with_recorded_answers() -> None:
    fixture = load_config(FIXTURE_BASE).to_dict()
    vertex = load_config(VERTEX_BASE).to_dict()

    assert fixture["vla"].pop("provider") == "fixture"
    assert vertex["vla"].pop("provider") == "vertex"
    assert fixture["vla"].pop("fixture") == {
        "path": "fixtures/vla/providers/synthetic-keep-lane.json",
        "repeat_last": True,
    }
    vertex["vla"].pop("fixture", None)
    assert fixture == vertex


@pytest.mark.needs(
    "course/instructor/race-hidden-v2-provisional.yaml", "configs/gates-assignment-4.yaml"
)
@pytest.mark.instructor
def test_the_hidden_gates_drive_the_hidden_race() -> None:
    plan = load_gate_plan(PROJECT_ROOT / "course/instructor/gates-assignment-4-hidden.yaml")

    assert plan.visibility == "hidden" and plan.race.visibility == "hidden"
    assert {scenario.race_case for scenario in plan.scenarios} == {
        case.scenario_id for case in plan.race.scenarios
    }
    kinds = [fault.kind for scenario in plan.scenarios for fault in scenario.faults]
    assert set(kinds) == PUBLISHED_FAULTS
    assert plan.observation_models == load_gate_plan(PUBLIC).observation_models


@pytest.mark.parametrize(
    ("scenarios", "message"),
    [
        ("  - {id: a, case: nope}\n", "must name a case of race-public-v2"),
        ("  - {id: a, case: empty, map: S}\n", "unknown fields: map"),
        ("  - {id: a, case: empty, horizon: 3001}\n", r"must not exceed its case's \(3000\)"),
        ("  - {id: a, case: empty, horizon: 0}\n", "horizon must be a positive integer"),
    ],
    ids=["unknown-case", "own-world", "beyond-case", "no-horizon"],
)
def test_a_race_gate_manifest_refuses_scenarios_the_race_cannot_drive(
    tmp_path: Path, scenarios: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_gate_plan(_manifest(tmp_path, scenarios))


def test_a_scenario_names_a_race_case_exactly_when_the_plan_names_a_race() -> None:
    route = GateScenario(scenario_id="a", map="S", seed=0, horizon=10, race_case="empty")
    with pytest.raises(ValueError, match="exactly when the manifest names a race"):
        GatePlan("p", "public", (route,), no_score="not scored")


# Recorded on main at 10e409a, before race-backed gate plans, by the drive below.
EARLIER_REPORTS = PROJECT_ROOT / "tests/fixtures/gates/assignments-1-to-3-reports.json"


@pytest.mark.parametrize(
    ("manifest", "base"),
    [
        ("configs/gates-assignment-1.yaml", "configs/default.yaml"),
        ("configs/gates-assignment-2.yaml", "configs/demo-vla-fixture.yaml"),
        ("configs/gates-assignment-3.yaml", "configs/demo-vla-fixture.yaml"),
    ],
    ids=["assignment-1", "assignment-2", "assignment-3"],
)
def test_assignments_1_to_3_report_exactly_as_before_race_plans(
    manifest: str, base: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def runner(config, **kwargs):
        raise RuntimeError("stop here")

    # Every drive stops at once, so the report holds what does not depend on
    # MetaDrive: each gate's name, order, status and detail, the submission's
    # hashes, and the score's implementation checks.
    monkeypatch.setattr(gates, "run_simulation", runner)
    plan = load_gate_plan(PROJECT_ROOT / manifest)
    team = tmp_path / "submission"
    shutil.copytree(PROJECT_ROOT / "submission", team)

    report = run_gates(
        team, plan, base_config=load_config(PROJECT_ROOT / base), release_root=str(tmp_path)
    ).to_dict()

    assert plan.race is None
    assert all(scenario.race_case is None for scenario in plan.scenarios)
    report.pop("submission")
    assert report == json.loads(EARLIER_REPORTS.read_text(encoding="utf-8"))[manifest]


# --- What a race gate drives ---------------------------------------------------------


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_a_race_gate_drives_the_race_case_headless_unpaced_and_to_its_own_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []

    def runner(config, **kwargs):
        seen.append(config)
        raise RuntimeError("stop here")

    monkeypatch.setattr(gates, "run_simulation", runner)
    plan = load_gate_plan(PUBLIC)
    run_gates(
        _team(tmp_path),
        plan,
        base_config=_fixture_base(),
        release_root=tmp_path,
        scenario_ids=["two-stopped", "provider-timeout"],
    )

    race = load_race_plan(RACE)
    two, timeout = seen
    case = next(case for case in race.scenarios if case.scenario_id == "two-stopped")
    assert two.simulator.pinned_map == case.pinned_map
    assert two.simulator.spawn_lane == case.start.lane
    assert [v.vehicle_id for v in two.scenario.stopped_vehicles] == ["stopped-1", "stopped-2"]
    assert two.vla.team_scene_fields.withheld == {"objects", "traffic_controls", "lane_clearance"}
    assert two.vla.maximum_requests_per_run == race.requests.maximum_per_case
    assert two.vla.minimum_interval_s == race.requests.minimum_interval_s
    # The team's raised settings, accepted under the race's limits.
    assert two.controller.target_speed_mps == 12.0
    assert two.simulator.horizon == 1950
    assert two.simulator.headless and not two.simulator.realtime
    assert not two.event_log.enabled and not two.episode_recording.enabled
    assert two.faults == ()
    assert [fault.fault_id for fault in timeout.faults] == ["timeout-1"]


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_agent_yaml_beyond_the_race_limits_fails_the_load_gate(tmp_path: Path) -> None:
    team = _team(tmp_path, "planner:\n  maximum_lateral_acceleration_mps2: 7.0\n")

    report = run_gates(
        team,
        load_gate_plan(PUBLIC),
        base_config=_fixture_base(),
        release_root=tmp_path,
        scenario_ids=["empty"],
    )

    results = {result.gate: result for result in report.results}
    assert results[SUBMISSION_LOADS].status is GateStatus.FAILED
    assert "the race manifest's limit" in results[SUBMISSION_LOADS].detail
    assert results[IMPORTS_DECLARED].status is GateStatus.PASSED
    assert [result.gate for result in report.results][:2] == [SUBMISSION_LOADS, IMPORTS_DECLARED]


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_a_race_legal_submission_passes_every_race_gate(tmp_path: Path) -> None:
    team = _team(tmp_path)
    (team / "helpers.py").write_text("import numpy\nVALUE = 1\n", encoding="utf-8")
    (team / "controller.py").write_text(
        (team / "controller.py").read_text(encoding="utf-8") + "\nfrom . import helpers\n",
        encoding="utf-8",
    )
    public = load_gate_plan(PUBLIC)
    # Two of the public scenarios, cut short: the race's world, a fault, every gate.
    short = tuple(
        replace(
            scenario,
            horizon=60,
            faults=tuple(
                replace(fault, start_step=10, duration_steps=20) for fault in scenario.faults
            ),
        )
        for scenario in public.scenarios
        if scenario.scenario_id in {"slow-ahead", "malformed-output"}
    )
    plan = replace(public, scenarios=short)

    report = run_gates(team, plan, base_config=_fixture_base(), release_root=tmp_path)

    driven = [result for result in report.results if result.gate != TREE_UNCHANGED]
    assert [result.gate for result in driven] == [
        SUBMISSION_LOADS,
        IMPORTS_DECLARED,
        "bounded control outputs",
        "no run stops on an error",
        "valid observations emitted",
        "control loop never blocked",
        "monotone restriction preserved",
        "request budget respected",
        "faults never break the run",
    ]
    assert all(result.status is GateStatus.PASSED for result in driven), driven


# --- The code gate, "uses only what a hand-in may" ---------------------------------


def _files(tmp_path: Path, files: dict[str, str]) -> Path:
    for name, source in files.items():
        path = tmp_path / "team" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return tmp_path / "team"


def test_the_code_gate_passes_the_standard_library_the_project_and_its_dependencies(
    tmp_path: Path,
) -> None:
    team = _files(
        tmp_path,
        {
            "controller.py": (
                "from __future__ import annotations\nimport math, json\n"
                "import numpy as np\nimport scipy.optimize\n"
                "from metadrive_starter.types import ControlTick\n"
                "from . import helpers\nfrom .tools import numbers\n"
                "from submission import helpers as again\n"
            ),
            "helpers.py": "import collections\nm = collections.Counter()\n",
            "tools/__init__.py": "",
            "tools/numbers.py": "from ..helpers import m\n",
        },
    )

    result = _imports_declared(team)

    assert result.status is GateStatus.PASSED, result.detail
    assert "4 Python files read" in result.detail


def test_the_code_gate_names_each_import_grading_cannot_satisfy(tmp_path: Path) -> None:
    team = _files(
        tmp_path,
        {
            "controller.py": "import math\nimport torch\n",
            "arbitration.py": "def f():\n    from openai import OpenAI\n",
            "tools/deep.py": "try:\n    x = __import__('anthropic')\nexcept ImportError:\n    x = None\n",
        },
    )

    result = _imports_declared(team)

    assert result.status is GateStatus.FAILED
    assert "controller.py line 2 imports torch" in result.detail
    assert "arbitration.py line 2 imports openai" in result.detail
    assert "tools/deep.py line 2 uses __import__" in result.detail
    assert "controller.py line 2 imports torch, which grading does not install" in result.detail


def test_the_code_gate_ignores_generated_folders(tmp_path: Path) -> None:
    team = _files(
        tmp_path,
        {"controller.py": "import math\n", ".ipynb_checkpoints/old.py": "import torch\n"},
    )

    assert _imports_declared(team).status is GateStatus.PASSED


def test_the_code_gate_reads_exactly_the_python_files_the_hand_in_records(
    tmp_path: Path,
) -> None:
    team = _files(
        tmp_path,
        {
            "controller.py": "import math\n",
            "tools/gains.py": "import math\n",
            "__pycache__/old.py": "import torch\n",
            "tools/__pycache__/old.py": "import torch\n",
            ".hidden/old.py": "import torch\n",
        },
    )

    result = _imports_declared(team)

    assert result.status is GateStatus.PASSED, result.detail
    recorded = sorted(name for name in gates.file_hashes(team) if name.endswith(".py"))
    assert recorded == ["controller.py", "tools/gains.py"]
    assert "2 Python files read" in result.detail


# --- Review of 2 December: only the recorded base (point 1) ------------------------


def _changed_fixture_base(**vla: object):
    config = _fixture_base()
    config.vla = replace(config.vla, **vla)
    return config


@pytest.mark.needs("configs/gates-assignment-4.yaml")
@pytest.mark.parametrize(
    "base",
    [
        lambda: load_config(VERTEX_BASE),
        lambda: load_config(PROJECT_ROOT / "configs/race/model-local.yaml"),
        lambda: load_config(PROJECT_ROOT / "configs/demo-vla-fixture.yaml"),
        lambda: load_config(PROJECT_ROOT / "configs/default.yaml"),
        lambda: _changed_fixture_base(request_timeout_s=1.0),
        lambda: _changed_fixture_base(action_horizon_s=2.0),
    ],
    ids=["vertex", "local", "demo-fixture", "default", "short-timeout", "short-horizon"],
)
def test_the_race_gates_run_only_on_the_recorded_race_base(base) -> None:
    with pytest.raises(ValueError) as refused:
        check_gate_plan(load_gate_plan(PUBLIC), base())

    message = str(refused.value)
    assert "run only on --config configs/race/model-fixture.yaml" in message
    assert "model-vertex" not in message and "model-local" not in message


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_the_race_gates_refuse_a_command_age_the_race_does_not_use() -> None:
    config = _fixture_base()
    config.command_validation = replace(config.command_validation, maximum_command_age_s=2.0)

    with pytest.raises(ValueError, match="command_validation.maximum_command_age_s"):
        check_gate_plan(load_gate_plan(PUBLIC), config)


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_the_race_gates_refuse_another_recording(tmp_path: Path) -> None:
    recording = tmp_path / "answers.json"
    shutil.copy(PROJECT_ROOT / "fixtures/vla/providers/synthetic-keep-lane.json", recording)
    recording.write_text(recording.read_text(encoding="utf-8") + " ", encoding="utf-8")
    config = _fixture_base()
    config.vla = replace(config.vla, fixture=replace(config.vla.fixture, path=str(recording)))

    with pytest.raises(ValueError, match="vla.fixture.path"):
        check_gate_plan(load_gate_plan(PUBLIC), config)


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_a_refused_base_drives_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    driven = []
    monkeypatch.setattr(gates, "run_simulation", lambda config, **kwargs: driven.append(config))

    with pytest.raises(ValueError, match="run only on"):
        run_gates(
            _team(tmp_path),
            load_gate_plan(PUBLIC),
            base_config=load_config(VERTEX_BASE),
            release_root=tmp_path,
        )

    assert driven == []


def _cli_gates(monkeypatch: pytest.MonkeyPatch, *argv: str) -> dict:
    from metadrive_starter import cli

    monkeypatch.chdir(PROJECT_ROOT)
    seen: dict = {}

    def fake_run_gates(submission, plan, *, base_config, scenario_ids):
        seen["base_config"] = base_config
        raise SystemExit(0)

    monkeypatch.setattr(cli, "run_gates", fake_run_gates)
    with pytest.raises(SystemExit):
        cli.main(["gates", *argv])
    return seen


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_the_race_gates_default_to_the_recorded_race_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _cli_gates(monkeypatch, "--manifest", "configs/gates-assignment-4.yaml")

    assert seen["base_config"].to_dict() == load_config(FIXTURE_BASE).to_dict()


def test_gates_without_a_race_keep_their_default_base(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _cli_gates(monkeypatch, "--manifest", "configs/gates-assignment-1.yaml")

    assert seen["base_config"].to_dict() == load_config(PROJECT_ROOT / "configs/default.yaml").to_dict()


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_the_race_gates_command_refuses_a_live_base(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _cli_gates(
        monkeypatch,
        "--manifest",
        "configs/gates-assignment-4.yaml",
        "--config",
        "configs/race/model-vertex.yaml",
    )

    assert seen == {}
    assert "run only on --config configs/race/model-fixture.yaml" in capsys.readouterr().err


# --- One import list everywhere (point 2) ---------------------------------------------

SUPPORTED_MACHINES = [
    {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64"},
    {"sys_platform": "darwin", "platform_system": "Darwin", "platform_machine": "arm64"},
]


def _lock_runtime_closure() -> set[str]:
    """The distributions uv.lock installs for the project's runtime dependencies on
    every supported machine and Python version."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    from packaging.markers import Marker

    from metadrive_starter.allowed_imports import SUPPORTED_PYTHON_VERSIONS

    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages: dict[str, list[dict]] = {}
    for package in lock["package"]:
        packages.setdefault(package["name"], []).append(package)
    closures = []
    for version in SUPPORTED_PYTHON_VERSIONS:
        for machine in SUPPORTED_MACHINES:
            environment = {
                **machine,
                "python_version": version,
                "python_full_version": f"{version}.0",
                "os_name": "posix",
                "implementation_name": "cpython",
                "platform_python_implementation": "CPython",
                "extra": "",
            }

            def pick(name: str, version: str | None) -> dict:
                candidates = [
                    package
                    for package in packages[name]
                    if version is None or package["version"] == version
                ]
                return next(
                    (
                        package
                        for package in candidates
                        if any(
                            Marker(marker).evaluate(environment)
                            for marker in package.get("resolution-markers", ["python_version > '0'"])
                        )
                    ),
                    candidates[0],
                )

            seen: set[str] = set()
            pending = [
                (dependency["name"], dependency.get("version"))
                for dependency in pick("metadrive-sim-starter", None)["dependencies"]
            ]
            while pending:
                name, pinned = pending.pop()
                if name in seen:
                    continue
                seen.add(name)
                pending.extend(
                    (dependency["name"], dependency.get("version"))
                    for dependency in pick(name, pinned).get("dependencies", [])
                    if "marker" not in dependency
                    or Marker(dependency["marker"]).evaluate(environment)
                )
            closures.append(seen)
    return set.intersection(*closures)


def test_the_allowed_dependencies_are_what_the_lock_file_installs_everywhere() -> None:
    from metadrive_starter.allowed_imports import DEPENDENCIES

    expected = _lock_runtime_closure()

    assert set(DEPENDENCIES) == expected, (
        "uv.lock changed what the project installs: add "
        f"{sorted(expected - set(DEPENDENCIES))} and remove "
        f"{sorted(set(DEPENDENCIES) - expected)} in metadrive_starter/allowed_imports.py"
    )


def test_each_allowed_import_name_is_one_its_distribution_installs() -> None:
    from importlib import metadata

    from metadrive_starter.allowed_imports import DEPENDENCIES

    installed: dict[str, set[str]] = {}
    for module, distributions in metadata.packages_distributions().items():
        for distribution in distributions:
            installed.setdefault(re.sub(r"[-_.]+", "-", distribution).lower(), set()).add(module)
    for distribution, names in DEPENDENCIES.items():
        assert set(names) <= installed[distribution], distribution


def test_the_allowed_standard_library_is_what_every_supported_python_has() -> None:
    from metadrive_starter.allowed_imports import STANDARD_LIBRARY

    only_here = {(3, 10): {"binhex"}, (3, 11): {"tomllib", "_tokenize", "_typing"}}

    assert STANDARD_LIBRARY <= sys.stdlib_module_names
    assert set(sys.stdlib_module_names) - STANDARD_LIBRARY == only_here[sys.version_info[:2]]


def test_the_code_gate_never_reads_what_this_machine_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib import metadata

    monkeypatch.setattr(metadata, "packages_distributions", lambda: {})
    monkeypatch.setattr(metadata, "requires", lambda name: [])
    team = _files(tmp_path, {"controller.py": "import numpy\nimport scipy\nimport PIL.Image\n"})
    assert _imports_declared(team).status is GateStatus.PASSED

    # Installed beside IPython on Python 3.10 alone: grading runs 3.11.
    one_version = _files(tmp_path, {"controller.py": "import exceptiongroup\nimport tomllib\n"})
    result = _imports_declared(one_version)
    assert result.status is GateStatus.FAILED
    assert "imports exceptiongroup" in result.detail and "imports tomllib" in result.detail


# --- What the code gate allows and refuses (points 3 to 5) ---------------------------


@pytest.mark.parametrize(
    "files",
    [
        {"controller.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch\n"},
        {"controller.py": "import typing\nif typing.TYPE_CHECKING:\n    from torch import Tensor\n"},
        {"test_controller.py": "import pytest\n", "controller.py": "import math\n"},
        {"tests/conftest.py": "import pytest\n", "controller.py": "import math\n"},
        {"controller.py": "class A:\n    def f(self):\n        return self.import_module('fast')\n"},
        {"controller.py": "def f(loader):\n    return loader.import_module('torch')\n"},
    ],
    ids=[
        "type-checking",
        "typing-type-checking",
        "own-test-file",
        "own-conftest",
        "own-method",
        "other-objects-method",
    ],
)
def test_the_code_gate_passes_legal_code(tmp_path: Path, files: dict[str, str]) -> None:
    result = _imports_declared(_files(tmp_path, files))

    assert result.status is GateStatus.PASSED, result.detail


@pytest.mark.parametrize(
    ("files", "message"),
    [
        (
            {"controller.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
             "    pass\nelse:\n    import torch\n"},
            "controller.py line 5 imports torch",
        ),
        ({"controller.py": "import pytest\n"}, "controller.py line 1 imports pytest"),
        (
            {"controller.py": "import importlib\nm = importlib.import_module(name='torch')\n"},
            "controller.py line 1 imports importlib, which reaches the interpreter's own machinery",
        ),
        ({"controller.py": "m = __import__(name='torch')\n"}, "controller.py line 1 uses __import__"),
        (
            {"controller.py": "from importlib import import_module as im\nm = im('torch')\n"},
            "controller.py line 1 imports importlib",
        ),
        (
            {"controller.py": "import importlib as il\nm = il.import_module('torch')\n"},
            "controller.py line 1 imports importlib",
        ),
        (
            {"controller.py": "import builtins\nm = builtins.__import__('torch')\n"},
            "controller.py line 1 imports builtins",
        ),
        (
            {"controller.py": "from .__pycache__ import cached\n"},
            "controller.py line 1 imports from __pycache__",
        ),
        (
            {"controller.py": "from . import __pycache__\n"},
            "controller.py line 1 imports from __pycache__",
        ),
        (
            {"controller.py": "import helpers\n", "helpers.py": "VALUE = 1\n"},
            "controller.py line 1 imports helpers by absolute name: import a module of your "
            "own as `from . import helpers`",
        ),
        (
            {"controller.py": "import math\n", "helpers.py": "def broken(:\n"},
            "helpers.py cannot be read as Python",
        ),
    ],
    ids=[
        "type-checking-else",
        "pytest-in-a-seam",
        "import-module-keyword",
        "dunder-import-keyword",
        "import-module-alias",
        "importlib-alias",
        "builtins-import",
        "relative-into-pycache",
        "pycache-as-module",
        "bare-own-module",
        "unparsable-file",
    ],
)
def test_the_code_gate_fails_what_grading_cannot_load(
    tmp_path: Path, files: dict[str, str], message: str
) -> None:
    result = _imports_declared(_files(tmp_path, files))

    assert result.status is GateStatus.FAILED
    assert message in result.detail


def test_the_code_gate_fails_rather_than_raises_on_odd_files(tmp_path: Path) -> None:
    team = _files(tmp_path, {"controller.py": "import math\n"})
    (team / "folder.py").mkdir()
    (team / "folder.py" / "inside.py").write_text("import math\n", encoding="utf-8")
    (team / "gone.py").symlink_to(team / "missing.py")

    result = _imports_declared(team)

    # Neither a folder nor a broken link is a file the hand-in records.
    assert result.status is GateStatus.PASSED, result.detail
    assert "2 Python files read" in result.detail


def test_the_code_gate_fails_a_file_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    team = _files(tmp_path, {"controller.py": "import math\n"})
    original = Path.read_bytes

    def unreadable(path: Path) -> bytes:
        if path.name == "controller.py":
            raise PermissionError(13, "Permission denied")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", unreadable)

    result = _imports_declared(team)

    assert result.status is GateStatus.FAILED
    assert "controller.py cannot be read: Permission denied" in result.detail


# --- A wrong race path (point 8) --------------------------------------------------------


def test_a_gate_manifest_naming_a_missing_race_is_refused_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _manifest(tmp_path, "  - {id: a, case: empty}\n", race=tmp_path / "nope.yaml")

    with pytest.raises(ValueError, match="nope.yaml, which does not exist"):
        load_gate_plan(manifest)

    from metadrive_starter import cli

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        cli.main(["gates", "--manifest", str(manifest)])
    assert "which does not exist" in capsys.readouterr().err


# --- A spent budget in the public gates (point 6) --------------------------------------


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_the_public_gates_spend_a_request_budget_well_before_the_horizon() -> None:
    plan = load_gate_plan(PUBLIC)
    interval_steps = round(plan.race.requests.minimum_interval_s / 0.1)

    spent = [scenario for scenario in plan.scenarios if scenario.request_budget is not None]

    assert [scenario.scenario_id for scenario in spent] == ["spent-budget"]
    for scenario in spent:
        assert scenario.request_budget < plan.race.requests.maximum_per_case
        # The last request leaves at least 20 s with nothing left.
        assert scenario.request_budget * interval_steps + 200 <= scenario.horizon


@pytest.mark.needs("configs/gates-assignment-4.yaml")
def test_a_request_policy_that_breaks_once_the_budget_is_spent_fails_a_public_gate(
    tmp_path: Path,
) -> None:
    team = _team(tmp_path)
    (team / "request_policy.py").write_text(
        "from metadrive_starter.vla.request_policy import RequestPolicySettings, RequestTick\n\n\n"
        "class RequestPolicy:\n"
        "    def __init__(self, settings: RequestPolicySettings) -> None:\n"
        "        self.settings = settings\n\n"
        "    def begin_episode(self) -> None:\n"
        "        pass\n\n"
        "    def should_request(self, tick: RequestTick) -> bool:\n"
        "        if tick.requests_remaining == 0:\n"
        "            raise RuntimeError('nothing left to spend')\n"
        "        return True\n",
        encoding="utf-8",
    )
    public = load_gate_plan(PUBLIC)
    # Three requests at the race's least interval are spent by step 60.
    plan = replace(
        public,
        scenarios=tuple(
            replace(scenario, horizon=100)
            for scenario in public.scenarios
            if scenario.scenario_id == "spent-budget"
        ),
    )

    report = run_gates(team, plan, base_config=_fixture_base(), release_root=tmp_path)

    results = {result.gate: result for result in report.results}
    assert results["monotone restriction preserved"].status is GateStatus.FAILED
    assert "nothing left to spend" in results["monotone restriction preserved"].detail
    assert results["request budget respected"].status is GateStatus.PASSED
