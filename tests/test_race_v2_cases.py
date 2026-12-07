"""What a version 2 race case states: a fixed start, and what it places on the road.

A version 2 case starts in the lane it states, in a car whose engine and brake forces
are fixed, and may place stopped vehicles, slow vehicles, cones and barriers. Version 1
cases, and every run outside a version 2 race, start as MetaDrive draws them.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest

from metadrive_starter.config import (
    MovingVehicleSettings,
    RequestSceneFields,
    ScenarioObjectSettings,
    StoppedVehicleSettings,
    TeamSceneFields,
    config_from_dict,
    load_config,
)
from metadrive_starter import race
from metadrive_starter.env import to_metadrive_config
from metadrive_starter.overlay import (
    INSTRUCTOR_OWNED,
    Allowlist,
    OverlayError,
    PermittedKey,
    apply_overlay,
)
from metadrive_starter.race import (
    build_race_config,
    load_race_plan,
    race_allowlist,
    race_environment_sha256,
    race_manifest_sha256,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROAD_B = PROJECT_ROOT / "configs/maps/SCCSXCSOCTCSCCS-pin1.json"
PUBLIC_V1 = PROJECT_ROOT / "configs/race-public-v1.yaml"

_HEAD = """version: 2
id: test-race-v2-cases
visibility: public
runtime:
  decision_repeat: 5
  physics_world_step_size: 0.02
  realtime_factor: 1.0
open_settings:
  planner.maximum_lateral_acceleration_mps2: {maximum: 6.0}
requests:
  minimum_interval_s: 2.0
  maximum_per_case: 151
scenarios:
"""

_CASE = """  - id: road-b
    seed: 3
    map_file: {road}
    traffic_density: 0.0
    obstacle_probability: 0.0
    horizon: 3000
    arrival_distance_m: 1300.0
    start_lane: 1
    stopped_vehicles:
      - {{vehicle_id: parked, distance_m: 150.0, lane_offset: 1, kind: truck}}
    moving_vehicles:
      - {{vehicle_id: slow, distance_m: 90.0, speed_mps: 6.0}}
    objects:
      - {{object_id: cone-1, distance_m: 300.0, lane_offset: -1, lateral_m: 0.5}}
"""


def _plan(tmp_path: Path, case: str = _CASE, name: str = "race.yaml"):
    path = tmp_path / name
    path.write_text(_HEAD + case.format(road=ROAD_B), encoding="utf-8")
    return load_race_plan(path)


def _race_base():
    return config_from_dict({"safety": {"enabled": True}, "vla": {"enabled": True}})


# --- What a case states -------------------------------------------------------


def test_a_version_2_case_states_its_start_and_placements(tmp_path) -> None:
    plan = _plan(tmp_path)
    (case,) = plan.scenarios

    assert case.start.lane == 1
    assert case.start.stopped_vehicles == (
        StoppedVehicleSettings(vehicle_id="parked", distance_m=150.0, lane_offset=1, kind="truck"),
    )
    assert case.start.moving_vehicles == (
        MovingVehicleSettings(vehicle_id="slow", distance_m=90.0, speed_mps=6.0),
    )
    assert case.start.objects == (
        ScenarioObjectSettings(object_id="cone-1", distance_m=300.0, lane_offset=-1, lateral_m=0.5),
    )


def test_a_race_case_drives_its_start_and_placements(tmp_path) -> None:
    plan = _plan(tmp_path)
    (case,) = plan.scenarios

    config = build_race_config(_race_base(), plan, case, event_log_path=tmp_path / "e.jsonl")

    assert config.simulator.spawn_lane == 1
    assert config.simulator.vehicle_model == "static_default"
    assert config.scenario.stopped_vehicles == case.start.stopped_vehicles
    assert config.scenario.moving_vehicles == case.start.moving_vehicles
    assert config.scenario.objects == case.start.objects
    assert config.scenario.arrival_distance_m == 1300.0
    metadrive = to_metadrive_config(config.simulator)
    assert metadrive["random_spawn_lane_index"] is False
    assert metadrive["agent_configs"]["default_agent"]["spawn_lane_index"] == (">", ">>", 1)
    assert metadrive["vehicle_config"]["vehicle_model"] == "static_default"


@pytest.mark.parametrize(
    ("case", "message"),
    [
        (_CASE.replace("    start_lane: 1\n", ""), "must state start_lane"),
        (_CASE.replace("start_lane: 1", "start_lane: 3"), "start_lane 3 is not on a road of 3 lanes"),
        (_CASE.replace("start_lane: 1", "start_lane: -1"), "start_lane must be a non-negative integer"),
        (_CASE.replace("start_lane: 1", "start_lane: true"), "start_lane must be a non-negative integer"),
        (_CASE.replace("lane_offset: 1, kind", "lane_offset: 2, kind"), "places parked in lane 3"),
        (_CASE.replace("lane_offset: -1", "lane_offset: -2"), "places cone-1 in lane -1"),
        (_CASE.replace("kind: truck", "kind: bus"), "kind must be 'car' or 'truck'"),
        (_CASE.replace("vehicle_id: slow", "vehicle_id: parked"), "ids must be unique"),
        # A run names every placed actor scenario-<id>, whatever its kind.
        (_CASE.replace("object_id: cone-1", "object_id: parked"), "placement id 'parked' is used twice"),
        (_CASE.replace("object_id: cone-1", "object_id: slow"), "placement id 'slow' is used twice"),
        (_CASE.replace("speed_mps: 6.0}", "speed_mps: 6.0, colour: red}"), "unknown fields: colour"),
        (_CASE.replace("distance_m: 90.0, ", ""), "incomplete"),
        (_CASE.replace("objects:\n      - {", "objects:\n      - x\n      - {"), "list of mappings"),
        (_CASE + "    benchmark_time_s: -2.0\n", "benchmark_time_s must be finite and positive"),
    ],
)
def test_a_version_2_case_states_a_sound_start(tmp_path, case: str, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        _plan(tmp_path, case)


def _road_changing_lane_count(tmp_path: Path) -> Path:
    """Road B with its four-way junction giving some exits one lane more."""
    text = ROAD_B.read_text(encoding="utf-8")
    changed = text.replace('"change_lane_num": 0,\n   "decrease_increase": 1', '"change_lane_num": 1,\n   "decrease_increase": 1', 1)
    assert changed != text
    path = tmp_path / "road-b-changing.json"
    path.write_text(changed, encoding="utf-8")
    return path


def test_a_case_places_nothing_on_a_road_whose_lane_count_changes(tmp_path) -> None:
    road = _road_changing_lane_count(tmp_path)
    path = tmp_path / "race.yaml"
    path.write_text(_HEAD + _CASE.format(road=road), encoding="utf-8")

    with pytest.raises(ValueError, match="change its lane count"):
        load_race_plan(path)
    # The start lane is still checked against the first road, and an empty case loads.
    empty = _CASE.split("    stopped_vehicles:")[0]
    path.write_text(_HEAD + empty.replace("start_lane: 1", "start_lane: 3").format(road=road))
    with pytest.raises(ValueError, match="start_lane 3 is not on a road of 3 lanes"):
        load_race_plan(path)
    path.write_text(_HEAD + empty.format(road=road), encoding="utf-8")
    (case,) = load_race_plan(path).scenarios
    assert case.pinned_map.changes_lane_count
    assert case.start.placements() == ()


def test_road_b_keeps_its_lane_count(tmp_path) -> None:
    (case,) = _plan(tmp_path).scenarios
    assert not case.pinned_map.changes_lane_count


@pytest.mark.parametrize("field", ["start_lane: 0", "benchmark_time_s: 90.0", "stopped_vehicles: []"])
def test_a_version_1_case_cannot_state_a_start(tmp_path, field: str) -> None:
    text = PUBLIC_V1.read_text(encoding="utf-8")
    first = re.search(r"^  - id: .*$", text, flags=re.MULTILINE).group(0)
    path = tmp_path / "race.yaml"
    path.write_text(text.replace(first, f"{first}\n    {field}", 1), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown fields"):
        load_race_plan(path)


def test_a_race_plan_holds_v1_cases_to_v1_and_v2_cases_to_a_start(tmp_path) -> None:
    v1 = load_race_plan(PUBLIC_V1)
    v2 = _plan(tmp_path)

    with pytest.raises(ValueError, match="need manifest version 2"):
        replace(v1, scenarios=(replace(v1.scenarios[0], start=v2.scenarios[0].start),))
    with pytest.raises(ValueError, match="must state start_lane"):
        replace(v2, scenarios=(replace(v2.scenarios[0], start=None),))


# --- Version 1 and runs outside a race start as before ------------------------


def test_a_version_1_race_lets_metadrive_draw_the_start(tmp_path) -> None:
    plan = load_race_plan(PUBLIC_V1)
    base = _race_base()
    base.simulator.spawn_lane = 2
    base.simulator.vehicle_model = "static_default"

    config = build_race_config(base, plan, plan.scenarios[0], event_log_path=tmp_path / "e.jsonl")

    assert config.simulator.spawn_lane is None
    assert config.simulator.vehicle_model is None
    metadrive = to_metadrive_config(config.simulator)
    assert "random_spawn_lane_index" not in metadrive
    assert "agent_configs" not in metadrive
    assert "vehicle_model" not in metadrive["vehicle_config"]


def test_outside_a_race_the_start_is_unset_and_leaves_no_trace() -> None:
    for config in (config_from_dict({}), load_config(PROJECT_ROOT / "configs/default.yaml")):
        assert config.simulator.spawn_lane is None
        assert config.simulator.vehicle_model is None
        assert "spawn_lane" not in config.to_dict()["simulator"]
        assert "vehicle_model" not in config.to_dict()["simulator"]
        metadrive = to_metadrive_config(config.simulator)
        assert "random_spawn_lane_index" not in metadrive
        assert "vehicle_model" not in metadrive["vehicle_config"]


@pytest.mark.parametrize(
    ("simulator", "message"),
    [({"spawn_lane": -1}, "spawn_lane"), ({"vehicle_model": "xl"}, "vehicle_model")],
)
def test_the_start_settings_are_checked(simulator: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        config_from_dict({"simulator": simulator})


# --- Hashes -------------------------------------------------------------------


def test_everything_a_case_places_enters_both_hashes(tmp_path) -> None:
    base = _plan(tmp_path, name="base.yaml")
    changes = [
        # The start lane alone: the cone moves with it to keep its lane on the road.
        _CASE.replace("start_lane: 1", "start_lane: 0").replace("lane_offset: -1", "lane_offset: 0"),
        _CASE.replace("lane_offset: -1", "lane_offset: 0"),
        _CASE.replace("distance_m: 150.0", "distance_m: 160.0"),
        _CASE.replace("kind: truck", "kind: car"),
        _CASE.replace("speed_mps: 6.0", "speed_mps: 7.0"),
        _CASE.replace("lateral_m: 0.5", "lateral_m: 0.0"),
        _CASE.replace("cone-1", "cone-2"),
        _CASE.replace(
            "    objects:\n      - {{object_id: cone-1, distance_m: 300.0, lane_offset: -1, "
            "lateral_m: 0.5}}\n",
            "",
        ),
    ]

    def hashes(plan):
        return race_manifest_sha256(plan), race_environment_sha256(plan, plan.scenarios[0])

    seen = {hashes(base)}
    for index, case in enumerate(changes):
        changed = hashes(_plan(tmp_path, case, f"c{index}.yaml"))
        assert changed[0] != hashes(base)[0]
        assert changed[1] != hashes(base)[1]
        seen.add(changed)
    assert len(seen) == len(changes) + 1
    assert hashes(_plan(tmp_path, name="again.yaml")) == hashes(base)


def test_a_benchmark_enters_the_manifest_hash_only(tmp_path) -> None:
    base = _plan(tmp_path, name="base.yaml")
    timed = _plan(tmp_path, _CASE + "    benchmark_time_s: 95.5\n", "timed.yaml")

    assert timed.scenarios[0].benchmark_time_s == 95.5
    assert race_manifest_sha256(timed) != race_manifest_sha256(base)
    assert race_environment_sha256(timed, timed.scenarios[0]) == race_environment_sha256(
        base, base.scenarios[0]
    )


@pytest.mark.parametrize(
    ("constant", "value"),
    [
        ("RACE_FUTURE_PATH_RECOVERY_DISTANCE_M", 6.0),
        ("RACE_LANE_CHANGE_TRANSITION_M", 20.0),
        ("RACE_LANE_CHANGE_TRANSITION_S", 1.4),
        ("RACE_CRAWL_OUT_FRONT_GAP_M", 3.5),
        ("RACE_CRAWL_OUT_TRANSITION_M", 9.0),
        ("RACE_TEAM_SCENE_FIELDS", TeamSceneFields(objects=False)),
        ("RACE_REQUEST_SCENE_FIELDS", RequestSceneFields(objects=False, traffic_controls=False)),
    ],
)
def test_the_race_only_settings_enter_a_version_2_environment_hash_only(
    tmp_path, monkeypatch, constant: str, value: object
) -> None:
    v2 = _plan(tmp_path)
    v1 = load_race_plan(PUBLIC_V1)
    before = (
        race_environment_sha256(v2, v2.scenarios[0]),
        race_environment_sha256(v1, v1.scenarios[0]),
        race_manifest_sha256(v2),
    )

    monkeypatch.setattr(race, constant, value)

    assert race_environment_sha256(v2, v2.scenarios[0]) != before[0]
    assert race_environment_sha256(v1, v1.scenarios[0]) == before[1]
    assert race_manifest_sha256(v2) == before[2]


def test_a_version_2_race_holds_the_race_only_settings_it_hashes(tmp_path) -> None:
    v2 = _plan(tmp_path)
    v1 = load_race_plan(PUBLIC_V1)
    base = _race_base()
    base.planner.crawl_out_transition_m = 9.0

    raced = build_race_config(base, v2, v2.scenarios[0], event_log_path=tmp_path / "a.jsonl")
    assert {
        "planner.future_path_recovery_distance_m": raced.planner.future_path_recovery_distance_m,
        "planner.lane_change_transition_m": raced.planner.lane_change_transition_m,
        "planner.lane_change_transition_s": raced.planner.lane_change_transition_s,
        "planner.abort_return_transition_s": raced.planner.abort_return_transition_s,
        "command_validation.crawl_out_front_gap_m": raced.command_validation.crawl_out_front_gap_m,
        "planner.crawl_out_transition_m": raced.planner.crawl_out_transition_m,
        "vla.team_scene_fields": raced.vla.team_scene_fields,
        "vla.request_scene_fields": raced.vla.request_scene_fields,
    } == race.race_only_settings()
    # Version 1 drives as on main: the base configuration's transition stands.
    old = build_race_config(base, v1, v1.scenarios[0], event_log_path=tmp_path / "b.jsonl")
    assert old.planner.crawl_out_transition_m == 9.0


@pytest.mark.parametrize("path", ["simulator.spawn_lane", "simulator.vehicle_model"])
def test_no_team_file_can_set_the_start(tmp_path, path: str) -> None:
    assert path in INSTRUCTOR_OWNED
    with pytest.raises(ValueError, match="instructor-owned"):
        Allowlist("widened", (PermittedKey(path),))
    section, key = path.split(".")
    with pytest.raises(OverlayError, match="not permitted"):
        apply_overlay(_race_base(), {section: {key: 0}}, race_allowlist(_plan(tmp_path)))


# --- In MetaDrive -------------------------------------------------------------


def _start(simulator) -> tuple[tuple, float, float]:
    from metadrive_starter.env import make_env

    env = make_env(simulator)
    try:
        env.reset()
        agent = env.agent
        return (
            tuple(agent.lane_index),
            float(agent.config["max_engine_force"]),
            float(agent.config["max_brake_force"]),
        )
    finally:
        env.close()


def test_a_version_2_case_starts_the_same_on_every_seed(tmp_path) -> None:
    pytest.importorskip("metadrive")
    plan = _plan(tmp_path)
    (case,) = plan.scenarios
    starts = []
    for seed in (0, 3, 11):
        config = build_race_config(
            _race_base(),
            plan,
            case,
            event_log_path=tmp_path / str(seed) / "e.jsonl",
        )
        config.simulator.start_seed = seed
        starts.append(_start(config.simulator))

    assert starts == [((">", ">>", 1), 800.0, 150.0)] * 3


def test_outside_a_version_2_race_metadrive_still_draws_the_start(tmp_path) -> None:
    pytest.importorskip("metadrive")
    plan = _plan(tmp_path)
    simulator = build_race_config(
        _race_base(), plan, plan.scenarios[0], event_log_path=tmp_path / "e.jsonl"
    ).simulator
    simulator.spawn_lane = None
    simulator.vehicle_model = None
    starts = set()
    for seed in (0, 3, 11):
        simulator.start_seed = seed
        starts.add(_start(simulator))

    assert len(starts) == 3
    assert all(800.0 != engine or 150.0 != brake for _, engine, brake in starts)
