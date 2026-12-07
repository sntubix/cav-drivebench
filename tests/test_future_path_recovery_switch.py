"""The floor's route tracker recovers a lost ego in the race only.

Assignments 1 to 3 are measured with the tracker searching its window alone, so
planner.future_path_recovery_distance_m is unset everywhere but the race, and no
agent.yaml can set it.
"""

from pathlib import Path

import pytest

from metadrive_starter.config import config_from_dict, load_config
from metadrive_starter.overlay import (
    ASSIGNMENT_1,
    ASSIGNMENT_2,
    ASSIGNMENT_3,
    Allowlist,
    OverlayError,
    PermittedKey,
    apply_overlay,
)
from metadrive_starter.race import (
    RACE_FUTURE_PATH_RECOVERY_DISTANCE_M,
    build_race_config,
    load_race_plan,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEY = "planner.future_path_recovery_distance_m"


def test_a_default_configuration_leaves_the_recovery_off() -> None:
    assert config_from_dict({}).planner.future_path_recovery_distance_m is None
    assert (
        load_config(PROJECT_ROOT / "configs/default.yaml").planner.future_path_recovery_distance_m
        is None
    )


def test_the_assignment_3_gate_configuration_leaves_the_recovery_off() -> None:
    # The base configuration configs/gates-assignment-3.yaml names; the gates drive a
    # copy of it with the planner untouched.
    gate_base = load_config(PROJECT_ROOT / "configs/demo-vla-fixture.yaml")

    assert gate_base.vla.enabled
    assert gate_base.planner.future_path_recovery_distance_m is None


def test_no_tracked_configuration_sets_the_recovery() -> None:
    # Instructor configurations included, wherever the tree has them: only the race
    # switches it on, in code.
    configurations = [
        path
        for folder in ("configs", "course")
        for path in sorted((PROJECT_ROOT / folder).rglob("*.yaml"))
    ]

    assert configurations
    assert not [
        path.relative_to(PROJECT_ROOT)
        for path in configurations
        if "future_path_recovery_distance_m" in path.read_text(encoding="utf-8")
    ]


def test_a_configuration_file_may_set_or_clear_the_recovery() -> None:
    on = config_from_dict({"planner": {"future_path_recovery_distance_m": 5}})
    off = config_from_dict({"planner": {"future_path_recovery_distance_m": None}})

    assert on.planner.future_path_recovery_distance_m == 5.0
    assert off.planner.future_path_recovery_distance_m is None
    with pytest.raises(ValueError, match="future_path_recovery_distance_m must be finite"):
        config_from_dict({"planner": {"future_path_recovery_distance_m": 0}})


def test_a_race_configuration_switches_the_recovery_on(tmp_path: Path) -> None:
    plan = load_race_plan(PROJECT_ROOT / "configs/race-public-v1.yaml")
    base = config_from_dict({})

    config = build_race_config(
        base,
        plan,
        plan.scenarios[0],
        event_log_path=tmp_path / "events.jsonl",
    )

    assert RACE_FUTURE_PATH_RECOVERY_DISTANCE_M == 5.0
    assert config.planner.future_path_recovery_distance_m == 5.0
    assert base.planner.future_path_recovery_distance_m is None


@pytest.mark.parametrize(
    "allowlist", [ASSIGNMENT_1, ASSIGNMENT_2, ASSIGNMENT_3], ids=lambda item: item.name
)
def test_agent_yaml_cannot_set_the_recovery(allowlist: Allowlist) -> None:
    overlay = {"planner": {"future_path_recovery_distance_m": 5.0}}

    with pytest.raises(OverlayError, match=rf"{KEY} is not permitted in {allowlist.name}"):
        apply_overlay(config_from_dict({}), overlay, allowlist)


def test_no_allowlist_can_permit_the_recovery() -> None:
    with pytest.raises(ValueError, match=rf"{KEY} is instructor-owned"):
        Allowlist("a future assignment", (PermittedKey(KEY, minimum=0.0),))
