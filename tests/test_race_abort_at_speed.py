"""A version 2 race's aborted lane change at speed (TA, 4 December).

In a version 2 race an abort that left the car off its lane's centre or turned (not a
crawl-out's) returns to the lane the car is measured in over a path from where the car
is, as long as the change's own (planner.abort_return_transition_s), going no further
out than the car needs to turn back; the floor still judges against the lane's centre.
The target speed stays at or under the speed at the abort until the car has run that
It is unset everywhere else, so every other run is as it was, and nothing under
metadrive_starter.safety changes.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from metadrive_starter import env as env_module
from metadrive_starter import race
from metadrive_starter.config import PlannerSettings, StoppedVehicleSettings, config_from_dict, load_config
from metadrive_starter.overlay import INSTRUCTOR_OWNED, Allowlist, OverlayError, PermittedKey, apply_overlay
from metadrive_starter.race import (
    RACE_ABORT_RETURN_TRANSITION_S,
    build_race_config,
    load_race_plan,
    race_allowlist,
    race_base_config,
)
from metadrive_starter.vla import ModelResponse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROVISIONAL = PROJECT_ROOT / "configs/race-public-v2-provisional.yaml"
PUBLIC_V1 = PROJECT_ROOT / "configs/race-public-v1.yaml"
LOCAL_RACE = PROJECT_ROOT / "configs/race/model-local.yaml"
KEYS = ("abort_return_transition_s",)


# --- The return path's length ---------------------------------------------------------


@pytest.mark.parametrize(
    ("speed_mps", "return_m"),
    [(0.0, 18.0), (9.72, 18.0), (11.25, 18.0), (16.2, 25.92), (19.3, 30.88), (28.0, 44.8)],
)
def test_an_abort_returns_over_1_6_s_of_travel_and_never_under_18_m(
    speed_mps: float, return_m: float
) -> None:
    planner = PlannerSettings(abort_return_transition_s=RACE_ABORT_RETURN_TRANSITION_S)

    assert planner.abort_return_transition_at(speed_mps) == pytest.approx(return_m)


def test_unset_an_abort_snaps_back_as_before() -> None:
    assert PlannerSettings().abort_return_transition_at(19.3) is None


@pytest.mark.parametrize("speed_mps", [float("nan"), float("inf")])
def test_a_speed_that_is_not_a_speed_returns_over_the_fixed_length(speed_mps: float) -> None:
    planner = PlannerSettings(abort_return_transition_s=1.6)

    assert planner.abort_return_transition_at(speed_mps) == 18.0


@pytest.mark.parametrize("key", KEYS)
def test_the_setting_must_be_positive(key: str) -> None:
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=key):
            PlannerSettings(**{key: bad})


# --- Only a version 2 race sets them ----------------------------------------------


def test_a_version_2_race_sets_it_and_a_version_1_race_clears_it(tmp_path: Path) -> None:
    plan = load_race_plan(PROVISIONAL)
    base = race_base_config(load_config(LOCAL_RACE), plan)
    for case in plan.scenarios:
        config = build_race_config(base, plan, case, event_log_path=tmp_path / "e.jsonl")
        assert config.planner.abort_return_transition_s == RACE_ABORT_RETURN_TRANSITION_S

    v1 = load_race_plan(PUBLIC_V1)
    v1_base = load_config(LOCAL_RACE)
    v1_base.planner.abort_return_transition_s = 1.6
    before = race.race_environment_sha256(v1, v1.scenarios[0])
    old = build_race_config(v1_base, v1, v1.scenarios[0], event_log_path=tmp_path / "v1.jsonl")
    assert old.planner.abort_return_transition_s is None
    for key in KEYS:
        assert key not in old.to_dict()["planner"]
    assert race.race_environment_sha256(v1, v1.scenarios[0]) == before


def test_the_race_states_it_in_its_version_2_hash_and_no_speed_hold() -> None:
    settings = race.race_only_settings()

    assert settings["planner.abort_return_transition_s"] == 1.6
    assert not any("abort_speed_hold" in key for key in settings)


@pytest.mark.parametrize(
    ("constant", "value"),
    [("RACE_ABORT_RETURN_TRANSITION_S", 1.2)],
)
def test_it_moves_a_version_2_environment_hash_only(
    monkeypatch: pytest.MonkeyPatch, constant: str, value: float
) -> None:
    v2 = load_race_plan(PROVISIONAL)
    v1 = load_race_plan(PUBLIC_V1)
    before = (
        race.race_environment_sha256(v2, v2.scenarios[0]),
        race.race_environment_sha256(v1, v1.scenarios[0]),
    )

    monkeypatch.setattr(race, constant, value)

    assert race.race_environment_sha256(v2, v2.scenarios[0]) != before[0]
    assert race.race_environment_sha256(v1, v1.scenarios[0]) == before[1]


def test_no_shipped_or_instructor_configuration_sets_it_or_records_it() -> None:
    paths = [
        *(PROJECT_ROOT / "configs").rglob("*.yaml"),
        *(PROJECT_ROOT / "course" / "instructor").rglob("*.yaml"),
    ]
    for path in sorted(paths):
        text = path.read_text(encoding="utf-8")
        for key in KEYS:
            assert key not in text, path.name
        if "scenarios:" in text or not any(
            f"\n{section}:" in f"\n{text}" for section in ("simulator", "planner", "vla")
        ):
            continue
        try:
            config = load_config(path)
        except (TypeError, ValueError):
            continue
        for key in KEYS:
            assert getattr(config.planner, key) is None, path.name
            assert key not in config.to_dict()["planner"], path.name


def test_set_it_records_and_reads_back() -> None:
    config = config_from_dict(
        {"planner": {"abort_return_transition_s": 1.6}}
    )
    recorded = config.to_dict()

    assert recorded["planner"]["abort_return_transition_s"] == 1.6
    assert config_from_dict(json.loads(json.dumps(recorded))).planner == config.planner


@pytest.mark.parametrize("key", KEYS)
def test_no_team_file_can_set_it(key: str) -> None:
    assert f"planner.{key}" in INSTRUCTOR_OWNED
    with pytest.raises(ValueError, match="instructor-owned"):
        Allowlist("widened", (PermittedKey(f"planner.{key}"),))
    plan = load_race_plan(PROVISIONAL)
    base = race_base_config(load_config(LOCAL_RACE), plan)
    with pytest.raises(OverlayError, match="not permitted"):
        apply_overlay(base, {"planner": {key: 1.0}}, race_allowlist(plan))


def test_nothing_under_safety_reads_it() -> None:
    for path in (PROJECT_ROOT / "src/metadrive_starter/safety").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for key in KEYS:
            assert key not in text, path.name


# --- The return path's shape ----------------------------------------------------------


class _StraightLane:
    """A lane along x: local coordinates are (x, y)."""

    def position(self, longitudinal: float, lateral: float):
        return (longitudinal, lateral)

    def local_coordinates(self, point):
        return (float(point[0]), float(point[1]))


class _Car:
    def __init__(self, lateral_m: float, heading_rad: float) -> None:
        self.position = (10.0, lateral_m)
        self.heading_theta = heading_rad


class _Env:
    def __init__(self, lateral_m: float, heading_rad: float) -> None:
        self.agent = _Car(lateral_m, heading_rad)


def _straight_road(monkeypatch: pytest.MonkeyPatch, length_m: float = 1000.0) -> None:
    lane = _StraightLane()

    def ahead(env, distance_m, *, lane_offset=0):
        if 10.0 + distance_m > length_m:
            raise ValueError(f"distance_m={distance_m} extends beyond the selected navigation route")
        return lane, 10.0 + distance_m

    monkeypatch.setattr(env_module, "_route_position_ahead", ahead)


def _return(monkeypatch, lateral_m, heading_rad, length_m, speed_mps):
    _straight_road(monkeypatch)
    return env_module.abort_return_waypoints(
        _Env(lateral_m, heading_rad), 2.0, transition_distance_m=length_m, speed_mps=speed_mps
    )


# (offset toward the lane being left, heading toward it, return length, speed): the
# review's cases of 4 December, the first the drive's own abort.
REVIEW_CASES = [
    (1.53, 0.169, 28.02, 17.5),
    (0.80, 0.18, 30.9, 19.0),
    (1.60, 0.20, 30.9, 19.0),
    (1.60, 0.60, 18.0, 10.0),
]


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["left", "right"])
@pytest.mark.parametrize(("lateral_m", "heading_rad", "length_m", "speed_mps"), REVIEW_CASES)
def test_the_return_path_goes_no_further_out_than_the_car_needs_to_turn_back(
    monkeypatch: pytest.MonkeyPatch,
    sign: float,
    lateral_m: float,
    heading_rad: float,
    length_m: float,
    speed_mps: float,
) -> None:
    route = _return(monkeypatch, sign * lateral_m, sign * heading_rad, length_m, speed_mps)
    allowance_m = env_module.return_outward_allowance_m(
        speed_mps, math.atan(min(0.6, math.tan(heading_rad)))
    )

    outward = [sign * point[1] - lateral_m for point in route]
    assert route[0] == (10.0, sign * lateral_m)
    assert max(outward) <= allowance_m + 1e-6
    # It ends on the centre at its length and follows it after, never past it.
    assert all(abs(point[1]) < 1e-9 for point in route if point[0] >= 10.0 + length_m - 1e-9)
    assert min(sign * point[1] for point in route) >= -max(0.0, allowance_m - lateral_m) - 1e-6


@pytest.mark.parametrize(
    ("lateral_m", "heading_rad", "speed_mps", "length_m"),
    [(1.0, -0.6, 5.0, 18.0), (1.0, -0.6, 19.0, 30.0), (0.4, -0.3, 12.0, 19.2)],
)
def test_pointing_back_it_crosses_the_centre_no_further_than_straightening_needs(
    monkeypatch: pytest.MonkeyPatch,
    lateral_m: float,
    heading_rad: float,
    speed_mps: float,
    length_m: float,
) -> None:
    # A car pointing back toward the centre needs the allowance to straighten, less the
    # offset it still has: with the offset the larger, it straightens before the centre.
    route = _return(monkeypatch, lateral_m, heading_rad, length_m, speed_mps)
    allowance_m = env_module.return_outward_allowance_m(
        speed_mps, math.atan(min(0.6, abs(math.tan(heading_rad))))
    )

    past_centre_m = -min(point[1] for point in route)
    assert past_centre_m <= max(0.0, allowance_m - lateral_m) + 1e-6


def test_at_speed_it_still_leaves_along_the_cars_heading(monkeypatch: pytest.MonkeyPatch) -> None:
    # The drive's abort: 1.53 m off, 0.17 rad toward the lane being left, at 17.5 m/s.
    # The car cannot turn at once, so the path does not ask it to.
    route = _return(monkeypatch, 1.53, 0.169, 28.02, 17.5)

    first_slope = (route[1][1] - route[0][1]) / (route[1][0] - route[0][0])
    assert first_slope > 0.0


@pytest.mark.parametrize(("lateral_m", "heading_rad"), [(1.0, 0.5), (1.5, 0.6)])
def test_at_a_crawl_it_starts_along_the_lane_and_never_goes_further_out(
    monkeypatch: pytest.MonkeyPatch, lateral_m: float, heading_rad: float
) -> None:
    route = _return(monkeypatch, lateral_m, heading_rad, 18.0, 0.5)

    assert max(point[1] for point in route) <= lateral_m + 0.02


def test_the_outward_allowance_is_what_turning_back_takes() -> None:
    # v^2 (1 - cos heading) / 6 m/s^2.
    assert env_module.return_outward_allowance_m(17.5, 0.169) == pytest.approx(
        17.5**2 * (1 - math.cos(0.169)) / 6.0
    )
    assert env_module.return_outward_allowance_m(0.5, 0.6) < 0.02
    assert env_module.return_outward_allowance_m(float("nan"), 0.2) == 0.0
    assert env_module.return_outward_allowance_m(17.5, float("nan")) == 0.0


def test_the_return_path_raises_where_the_road_ends_inside_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _straight_road(monkeypatch, length_m=30.0)

    with pytest.raises(ValueError, match="beyond"):
        env_module.abort_return_waypoints(
            _Env(-0.65, -0.32), 2.0, transition_distance_m=26.0, speed_mps=16.0
        )


class _Return:
    """Stands in for abort_return_waypoints: the road ends ``room_m`` ahead."""

    def __init__(self, room_m: float) -> None:
        self.room_m = room_m
        self.asked: list[float] = []

    def __call__(self, env, spacing_m, *, transition_distance_m, speed_mps):
        self.asked.append(transition_distance_m)
        if transition_distance_m > self.room_m:
            raise ValueError("distance_m extends beyond the selected navigation route")
        return [(0.0, 0.0), (transition_distance_m, 0.0)]


@pytest.mark.parametrize(("room_m", "used_m"), [(100.0, 30.0), (25.0, 24.0), (18.0, 18.0)])
def test_a_return_path_the_road_cannot_hold_is_shortened_never_under_18_m(
    monkeypatch: pytest.MonkeyPatch, room_m: float, used_m: float
) -> None:
    from metadrive_starter import simulation

    road = _Return(room_m)
    monkeypatch.setattr(simulation, "abort_return_waypoints", road)

    route, return_m = simulation._abort_return_route(
        object(), PlannerSettings(abort_return_transition_s=1.6), transition_m=30.0, speed_mps=19.0
    )

    assert return_m == used_m
    assert min(road.asked) >= 18.0


def test_where_even_18_m_does_not_fit_the_route_snaps_back_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from metadrive_starter import simulation

    road = _Return(10.0)
    monkeypatch.setattr(simulation, "abort_return_waypoints", road)

    assert (
        simulation._abort_return_route(
            object(), PlannerSettings(abort_return_transition_s=1.6), transition_m=30.0
        )
        is None
    )
    assert road.asked[-1] == 18.0


# --- Which abort returns ---------------------------------------------------------------


def _scene(lane_offset_m: float, heading_error_rad: float):
    from metadrive_starter.perception import LocalScene

    return LocalScene(
        timestamp_s=1.0,
        ego_speed_mps=17.0,
        ego_length_m=4.5,
        ego_width_m=1.8,
        lane_offset_m=lane_offset_m,
        heading_error_rad=heading_error_rad,
        objects=(),
    )


@pytest.mark.parametrize(
    ("aborted", "crawl_out", "scene", "returns"),
    [
        (True, False, (0.8, 0.18), True),
        (True, False, (0.0, 0.08), True),
        (True, False, (0.3, 0.0), True),
        (True, False, (0.1, 0.02), False),
        (True, True, (1.0, 0.5), False),
        (False, False, (0.8, 0.18), False),
        (True, False, None, False),
        (True, False, (float("nan"), float("nan")), False),
    ],
    ids=[
        "off-and-turned", "turned", "off", "still-centred", "crawl-out", "completed",
        "no-scene", "nan",
    ],
)
def test_only_an_abort_that_took_the_car_off_its_lane_returns(
    aborted: bool, crawl_out: bool, scene, returns: bool
) -> None:
    from metadrive_starter import simulation

    measured = None if scene is None else _scene(*scene)

    assert simulation._abort_returns(aborted, crawl_out=crawl_out, scene=measured) is returns


# --- In MetaDrive -----------------------------------------------------------------

# The abort at speed on a tuned car is driven in
# course/instructor/tests/test_race_abort_at_speed_drive.py: a tuned race setting never
# ships. The crawl-out below runs on shipped settings.


# Drives on the reference controller, which a release leaves out.
@pytest.mark.instructor
def test_a_crawl_outs_start_whose_route_is_refused_snaps_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A car at rest 3 m behind a stopped truck crawls out; its route is refused at the
    start, so the start becomes an abort. That abort is a crawl-out's and snaps back,
    even where the car reads as turned (as it may during a return)."""
    pytest.importorskip("metadrive")
    from metadrive_starter import simulation
    from metadrive_starter.config import EventLogSettings
    from metadrive_starter.events import read_event_log
    from metadrive_starter.race import RACE_CRAWL_OUT_FRONT_GAP_M
    from metadrive_starter.vla import VLAInferencePipeline, VLAInferenceScheduler

    config = load_config(PROJECT_ROOT / "configs" / "lane-change-fixture.yaml")
    config.command_validation = replace(
        config.command_validation, crawl_out_front_gap_m=RACE_CRAWL_OUT_FRONT_GAP_M
    )
    config.planner.abort_return_transition_s = RACE_ABORT_RETURN_TRANSITION_S
    config.simulator.headless = True
    config.simulator.map = "SS"
    config.simulator.horizon = 60
    config.simulator.spawn_longitude_m = None
    config.vla = replace(config.vla, maximum_requests_per_run=None)
    config.scenario.stopped_vehicles = (
        StoppedVehicleSettings(vehicle_id="truck", distance_m=3.0 + (5.74 + 4.515) / 2.0, kind="truck"),
    )
    config.event_log = EventLogSettings(
        enabled=True, path=str(tmp_path / "events.jsonl"), scenario_id="crawl-refused"
    )

    class _Right:
        sent = False

        def generate(self, request, *, timeout_s):
            action = "KEEP_LANE" if self.sent else "CHANGE_LANE_RIGHT"
            self.sent = True
            return ModelResponse(
                request_id=request.request_id,
                text=json.dumps(
                    {
                        "scene_summary": "Stopped truck ahead; right lane clear.",
                        "relevant_hazards": [],
                        "meta_action": action,
                        "target_speed_mps": 4.0,
                        "confidence": 0.95,
                        "brief_justification": "Pass the truck.",
                    }
                ),
                model_id="scripted",
                latency_s=0.0,
            )

    scheduler = VLAInferenceScheduler(VLAInferencePipeline(_Right()), minimum_interval_s=0.0)
    monkeypatch.setattr(simulation, "build_vla_scheduler", lambda settings, **_: scheduler)

    def refused(*args, **kwargs):
        error = ValueError("lane_offset=1 is unavailable on route segment")
        error.transition_m = kwargs["transition_m"]
        raise error

    monkeypatch.setattr(simulation, "_lane_change_route", refused)
    monkeypatch.setattr(simulation, "_off_its_lane", lambda scene: True)

    summary = simulation.run_simulation(config)
    aborts = [
        record.payload
        for record in read_event_log(config.event_log.path)
        if record.event_type == "control_applied"
        and isinstance(record.payload.get("lane_change"), dict)
        and record.payload["lane_change"]["phase"] == "aborted"
    ]

    assert summary.lane_changes_aborted >= 1
    first = aborts[0]
    assert first["lane_change_context"]["forced_abort_reason"].startswith("lane-change route unavailable")
    assert first["lane_change_context"]["transition_m"] == 7.0  # a crawl-out's
    assert first["lane_change_context"]["return_transition_m"] is None
