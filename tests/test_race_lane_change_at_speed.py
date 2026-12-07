"""A version 2 race's lane change at speed (TA, 4 December).

In a version 2 race a lane change's transition grows with the car's speed when it
starts (planner.lane_change_transition_s). It is unset everywhere else, so every other
run is as it was.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from metadrive_starter import race
from metadrive_starter.config import PlannerSettings, config_from_dict, load_config
from metadrive_starter.overlay import INSTRUCTOR_OWNED, Allowlist, OverlayError, PermittedKey, apply_overlay
from metadrive_starter.race import (
    RACE_LANE_CHANGE_TRANSITION_M,
    RACE_LANE_CHANGE_TRANSITION_S,
    build_race_config,
    load_race_plan,
    race_allowlist,
    race_base_config,
)
from metadrive_starter.safety import CommandValidationSettings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROVISIONAL = PROJECT_ROOT / "configs/race-public-v2-provisional.yaml"
PUBLIC_V1 = PROJECT_ROOT / "configs/race-public-v1.yaml"
LOCAL_RACE = PROJECT_ROOT / "configs/race/model-local.yaml"


# --- The transition --------------------------------------------------------------


@pytest.mark.parametrize(
    ("speed_mps", "transition_m"),
    [
        (0.0, 18.0),
        (9.72, 18.0),
        (11.25, 18.0),
        (15.0, 24.0),
        (18.75, 30.0),
        (22.2, 35.52),
        (28.0, 44.8),
    ],
)
def test_a_race_lane_change_takes_1_6_s_of_travel_and_never_under_18_m(
    speed_mps: float, transition_m: float
) -> None:
    planner = PlannerSettings(
        lane_change_transition_m=RACE_LANE_CHANGE_TRANSITION_M,
        lane_change_transition_s=RACE_LANE_CHANGE_TRANSITION_S,
    )

    assert planner.lane_change_transition_at(speed_mps) == pytest.approx(transition_m)


@pytest.mark.parametrize("speed_mps", [float("nan"), float("inf"), -3.0])
def test_a_speed_that_is_not_a_speed_takes_the_fixed_transition(speed_mps: float) -> None:
    planner = PlannerSettings(lane_change_transition_s=RACE_LANE_CHANGE_TRANSITION_S)

    assert planner.lane_change_transition_at(speed_mps) == 18.0


def test_a_version_1_race_clears_a_transition_time_its_base_sets(tmp_path: Path) -> None:
    v1 = load_race_plan(PUBLIC_V1)
    base = load_config(LOCAL_RACE)
    base.planner.lane_change_transition_s = 1.6
    before = race.race_environment_sha256(v1, v1.scenarios[0])

    config = build_race_config(base, v1, v1.scenarios[0], event_log_path=tmp_path / "e.jsonl")

    assert config.planner.lane_change_transition_s is None
    assert "lane_change_transition_s" not in config.to_dict()["planner"]
    assert race.race_environment_sha256(v1, v1.scenarios[0]) == before


@pytest.mark.parametrize("speed_mps", [0.0, 9.72, 18.75, 28.0])
def test_unset_every_lane_change_takes_the_fixed_transition(speed_mps: float) -> None:
    assert PlannerSettings().lane_change_transition_at(speed_mps) == 18.0
    assert PlannerSettings(lane_change_transition_m=24.0).lane_change_transition_at(
        speed_mps
    ) == 24.0


def test_the_transition_time_must_be_positive() -> None:
    with pytest.raises(ValueError, match="lane_change_transition_s"):
        PlannerSettings(lane_change_transition_s=0.0)
    with pytest.raises(ValueError, match="lane_change_transition_s"):
        PlannerSettings(lane_change_transition_s=float("nan"))


# --- Only a version 2 race sets it ------------------------------------------------


def test_a_version_2_race_sets_it_and_a_version_1_race_does_not(tmp_path: Path) -> None:
    plan = load_race_plan(PROVISIONAL)
    base = race_base_config(load_config(LOCAL_RACE), plan)
    for case in plan.scenarios:
        config = build_race_config(base, plan, case, event_log_path=tmp_path / "e.jsonl")
        assert config.planner.lane_change_transition_m == RACE_LANE_CHANGE_TRANSITION_M
        assert config.planner.lane_change_transition_s == RACE_LANE_CHANGE_TRANSITION_S
        # The crawl-out keeps its own short transition.
        assert config.planner.crawl_out_transition_m == race.RACE_CRAWL_OUT_TRANSITION_M

    v1 = load_race_plan(PUBLIC_V1)
    old = build_race_config(load_config(LOCAL_RACE), v1, v1.scenarios[0], event_log_path=tmp_path / "v1.jsonl")
    assert old.planner.lane_change_transition_s is None
    assert "lane_change_transition_s" not in old.to_dict()["planner"]


def test_the_race_states_it_in_its_version_2_hash() -> None:
    settings = race.race_only_settings()

    assert settings["planner.lane_change_transition_m"] == 18.0
    assert settings["planner.lane_change_transition_s"] == 1.6


def test_the_rear_gap_is_mains() -> None:
    # The trial's rear-gap rule was taken out (4 December): the check is main's.
    assert "lane_change_rear_gap_moving_only" not in race.race_only_settings()
    assert not hasattr(CommandValidationSettings(), "lane_change_rear_gap_moving_only")


def test_no_shipped_or_instructor_configuration_sets_it_or_records_it() -> None:
    paths = [
        *(PROJECT_ROOT / "configs").rglob("*.yaml"),
        *(PROJECT_ROOT / "course" / "instructor").rglob("*.yaml"),
    ]
    for path in sorted(paths):
        text = path.read_text(encoding="utf-8")
        assert "lane_change_transition_s" not in text, path.name
        if "scenarios:" in text or not any(
            f"\n{section}:" in f"\n{text}" for section in ("simulator", "planner", "vla")
        ):
            continue
        try:
            config = load_config(path)
        except (TypeError, ValueError):
            continue  # an overlay or a manifest, not a configuration
        assert config.planner.lane_change_transition_s is None, path.name
        assert "lane_change_transition_s" not in config.to_dict()["planner"], path.name


def test_set_it_records_and_reads_back() -> None:
    config = config_from_dict({"planner": {"lane_change_transition_s": 1.6}})
    recorded = config.to_dict()

    assert recorded["planner"]["lane_change_transition_s"] == 1.6
    assert config_from_dict(json.loads(json.dumps(recorded))).planner == config.planner


def test_no_team_file_can_set_it() -> None:
    key = "planner.lane_change_transition_s"
    assert key in INSTRUCTOR_OWNED
    with pytest.raises(ValueError, match="instructor-owned"):
        Allowlist("widened", (PermittedKey(key),))
    plan = load_race_plan(PROVISIONAL)
    base = race_base_config(load_config(LOCAL_RACE), plan)
    with pytest.raises(OverlayError, match="not permitted"):
        apply_overlay(base, {"planner": {"lane_change_transition_s": 0.5}}, race_allowlist(plan))


# --- A shorter road ------------------------------------------------------------------


class _Road:
    """Stands in for lane_change_waypoints: the target lane ends ``room_m`` ahead."""

    def __init__(self, room_m: float) -> None:
        self.room_m = room_m
        self.asked: list[float] = []

    def __call__(self, env, spacing_m, *, lane_offset, transition_distance_m, crawl_out):
        self.asked.append(transition_distance_m)
        if transition_distance_m > self.room_m:
            raise ValueError("lane_offset=-1 is unavailable on route segment")
        return [(0.0, 0.0), (transition_distance_m, 3.5)]


@pytest.mark.parametrize(
    ("room_m", "used_m"), [(100.0, 40.0), (31.0, 30.0), (18.0, 18.0)]
)
def test_a_longer_path_is_shortened_to_what_the_road_allows(
    monkeypatch: pytest.MonkeyPatch, room_m: float, used_m: float
) -> None:
    from metadrive_starter import simulation

    road = _Road(room_m)
    monkeypatch.setattr(simulation, "lane_change_waypoints", road)
    planner = PlannerSettings(lane_change_transition_s=1.6)

    route, transition_m = simulation._lane_change_route(
        object(), planner, lane_offset=-1, transition_m=40.0, crawl_out=False
    )

    assert transition_m == used_m
    assert route[-1] == (used_m, 3.5)
    assert min(road.asked) >= 18.0


@pytest.mark.parametrize("transition_m", [40.0, 18.0, 7.0])
def test_under_the_fixed_length_the_road_refuses_as_it_always_has(
    monkeypatch: pytest.MonkeyPatch, transition_m: float
) -> None:
    from metadrive_starter import simulation

    road = _Road(5.0)
    monkeypatch.setattr(simulation, "lane_change_waypoints", road)

    with pytest.raises(ValueError, match="unavailable") as refused:
        simulation._lane_change_route(
            object(),
            PlannerSettings(lane_change_transition_s=1.6),
            lane_offset=-1,
            transition_m=transition_m,
            crawl_out=transition_m == 7.0,
        )
    assert road.asked[-1] == min(transition_m, 18.0)
    # The refusal carries the last length tried, which the event records.
    assert refused.value.transition_m == road.asked[-1]
    if transition_m <= 18.0:
        assert road.asked == [transition_m]


def test_unset_a_refused_route_is_never_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from metadrive_starter import simulation

    road = _Road(5.0)
    monkeypatch.setattr(simulation, "lane_change_waypoints", road)

    with pytest.raises(ValueError):
        simulation._lane_change_route(
            object(), PlannerSettings(), lane_offset=1, transition_m=18.0, crawl_out=False
        )
    assert road.asked == [18.0]


# The drive on a tuned car, where the transition grows, is in
# course/instructor/tests/test_race_lane_change_at_speed_drive.py: a tuned race setting
# never ships.
