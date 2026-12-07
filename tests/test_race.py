from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import pytest

from metadrive_starter.config import SimulatorSettings, config_from_dict
from metadrive_starter.env import make_env, to_metadrive_config
from metadrive_starter.episode_replay import (
    EpisodeArtifactError,
    replay_episode_artifact,
    replay_race_output,
)
from metadrive_starter.race import (
    RACE_CRAWL_OUT_FRONT_GAP_M,
    build_race_config,
    load_race_plan,
    race_environment_sha256,
    race_manifest_sha256,
    run_race,
)
from metadrive_starter.map_geometry import geometry_fingerprint
from metadrive_starter.pinned_map import (
    PINNED_BLOCK_PARAMETERS,
    PinnedMapError,
    load_pinned_map,
    socket_names,
)
from metadrive_starter.simulation import RunSummary


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_race_config_locks_world_and_retains_agent_tuning(tmp_path) -> None:
    plan = load_race_plan(PROJECT_ROOT / "configs/race-public-v1.yaml")
    scenario = plan.scenarios[0]
    base = config_from_dict(
        {
            "simulator": {
                "map": "R",
                "traffic_density": 0.9,
                "random_traffic": True,
                "traffic_mode": "respawn",
                "obstacle_probability": 0.9,
                "num_scenarios": 99,
                "start_seed": 99,
                "decision_repeat": 2,
                "physics_world_step_size": 0.01,
                "horizon": 2,
                "headless": False,
                "manual_control": True,
                "realtime": False,
                "realtime_factor": 0.25,
                "out_of_road_done": False,
                "crash_vehicle_done": False,
                "crash_object_done": False,
            },
            "controller": {"target_speed_mps": 7.25},
            "scenario": {
                "stopped_vehicle_ahead_m": 5.0,
                "traffic_light": {"enabled": True},
            },
            "faults": [
                {
                    "fault_id": "old-fault",
                    "kind": "camera_dropout",
                    "start_step": 0,
                    "duration_steps": 1,
                }
            ],
        }
    )

    config = build_race_config(
        base,
        plan,
        scenario,
        event_log_path=tmp_path / "events.jsonl",
    )

    assert config.controller.target_speed_mps == 7.25
    assert config.simulator.map == scenario.map
    assert config.simulator.traffic_density == scenario.traffic_density
    assert config.simulator.random_traffic is False
    assert config.simulator.traffic_mode == "trigger"
    assert config.simulator.obstacle_probability == scenario.obstacle_probability
    assert config.simulator.num_scenarios == 1
    assert config.simulator.start_seed == scenario.seed
    assert config.simulator.decision_repeat == plan.runtime.decision_repeat
    assert (
        config.simulator.physics_world_step_size
        == plan.runtime.physics_world_step_size
    )
    assert config.simulator.horizon == scenario.horizon
    assert config.simulator.headless is True
    assert config.simulator.manual_control is False
    assert config.simulator.realtime is True
    assert config.simulator.realtime_factor == 1.0
    assert config.simulator.out_of_road_done is True
    assert config.simulator.crash_vehicle_done is True
    assert config.simulator.crash_object_done is True
    assert config.scenario.stopped_vehicle_ahead_m == scenario.stopped_vehicle_ahead_m
    assert config.scenario.traffic_light.enabled is False
    assert config.scenario.lane_change_hazard.enabled is False
    assert config.faults == ()
    assert config.command_validation.crawl_out_front_gap_m == RACE_CRAWL_OUT_FRONT_GAP_M
    assert base.command_validation.crawl_out_front_gap_m is None
    assert config.event_log.enabled is True
    assert config.event_log.scenario_id == scenario.scenario_id
    assert config.episode_recording.enabled is True
    assert config.episode_recording.path == str(
        (tmp_path / "replay").resolve()
    )

    rendered = build_race_config(
        base,
        plan,
        scenario,
        event_log_path=tmp_path / "rendered-events.jsonl",
        render=True,
    )
    assert rendered.simulator.headless is False
    assert race_environment_sha256(plan, scenario, render=True) != (
        race_environment_sha256(plan, scenario)
    )


def test_race_runs_each_locked_case_once_and_records_fingerprints(tmp_path) -> None:
    manifest = tmp_path / "race.yaml"
    manifest.write_text(
        """
version: 1
id: test-race
visibility: public
runtime:
  decision_repeat: 5
  physics_world_step_size: 0.02
  realtime_factor: 1.0
scenarios:
  - id: first
    seed: 10
    map: S
    traffic_density: 0.0
    obstacle_probability: 0.0
    horizon: 20
  - id: second
    seed: 11
    map: C
    traffic_density: 0.1
    obstacle_probability: 0.0
    horizon: 30
""",
        encoding="utf-8",
    )
    plan = load_race_plan(manifest)
    received = []

    def runner(config, *, dry_run: bool):
        received.append((config, dry_run))
        if config.simulator.map == "C":
            raise RuntimeError("injected failure")
        return RunSummary(
            steps=config.simulator.horizon,
            total_reward=3.0,
            control_mode="autopilot",
            route_completion=0.75,
            arrived=True,
        )

    output = tmp_path / "results"
    report = run_race(
        config_from_dict({}),
        plan,
        output,
        dry_run=True,
        runner=runner,
    )

    assert len(received) == 2
    assert all(dry_run for _, dry_run in received)
    assert [config.simulator.start_seed for config, _ in received] == [10, 11]
    assert report.successful is False
    assert report.rendered is False
    assert report.manifest_sha256 == race_manifest_sha256(plan)
    assert report.runs[0].environment_sha256 == race_environment_sha256(
        plan, plan.scenarios[0]
    )
    assert report.runs[0].environment_sha256 != report.runs[1].environment_sha256
    assert report.aggregate["runs"] == 2
    assert report.aggregate["completed"] == 1
    assert report.aggregate["failed"] == 1
    assert report.aggregate["arrival_rate"] == 1.0
    saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert saved["manifest_sha256"] == report.manifest_sha256
    assert saved["runs"][1]["error_category"] == "RuntimeError"


@pytest.mark.parametrize(
    "content",
    [
        "version: 2\nid: race\nvisibility: public\nruntime: {}\nscenarios: []\n",
        "version: 1\nid: race\nvisibility: leaked\nruntime: {decision_repeat: 5, physics_world_step_size: 0.02, realtime_factor: 1.0}\nscenarios: [{id: s, seed: 0, map: S, traffic_density: 0, obstacle_probability: 0, horizon: 1}]\n",
        "version: 1\nid: race\nvisibility: public\nruntime: {decision_repeat: 5, physics_world_step_size: 0.02, realtime_factor: 0.5}\nscenarios: [{id: s, seed: 0, map: S, traffic_density: 0, obstacle_probability: 0, horizon: 1}]\n",
        "version: 1\nid: race\nvisibility: public\nruntime: {decision_repeat: 5, physics_world_step_size: 0.02, realtime_factor: 1.0}\nscenarios: [{id: s, seed: 0, map: S, traffic_density: 0, obstacle_probability: 0, horizon: 1, extra: true}]\n",
    ],
)
def test_race_manifest_rejects_invalid_or_ambiguous_inputs(
    tmp_path,
    content: str,
) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        load_race_plan(path)


def test_race_refuses_to_overwrite_artifact_root(tmp_path) -> None:
    plan = load_race_plan(PROJECT_ROOT / "configs/race-public-v1.yaml")
    output = tmp_path / "existing"
    output.mkdir()

    with pytest.raises(FileExistsError):
        run_race(config_from_dict({}), plan, output, dry_run=True)


@pytest.mark.instructor
def test_real_headless_race_produces_replayable_episode_artifact(tmp_path) -> None:
    manifest = tmp_path / "race.yaml"
    manifest.write_text(
        """
version: 1
id: replay-race
visibility: public
runtime:
  decision_repeat: 5
  physics_world_step_size: 0.02
  realtime_factor: 1.0
scenarios:
  - id: short-run
    seed: 77
    map: S
    traffic_density: 0.0
    obstacle_probability: 0.0
    horizon: 3
    stopped_vehicle_ahead_m: 20.0
""",
        encoding="utf-8",
    )
    output = tmp_path / "results"

    report = run_race(
        config_from_dict({}),
        load_race_plan(manifest),
        output,
    )

    assert report.successful is True
    result = report.runs[0]
    assert result.replay_artifact_path is not None
    assert result.replay_artifact_sha256 is not None
    replay = replay_episode_artifact(
        result.replay_artifact_path,
        trusted=True,
        render=False,
        paced=False,
    )
    assert replay.successful is True
    assert replay.payload_sha256 == result.replay_artifact_sha256
    assert replay.recorded_steps == 3

    race_replay = replay_race_output(
        output,
        trusted=True,
        render=False,
        paced=False,
    )
    assert race_replay.successful is True
    assert tuple(item.scenario_id for item in race_replay.replays) == ("short-run",)


def test_race_replay_refuses_silent_partial_suite(tmp_path) -> None:
    output = tmp_path / "results"
    output.mkdir()
    (output / "summary.json").write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "scenario_id": "missing-artifact",
                        "status": "completed",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(EpisodeArtifactError, match="has no replay artifact"):
        replay_race_output(output, trusted=True, render=False, paced=False)


def test_seeded_non_random_traffic_repeats_initial_trajectory() -> None:
    settings = SimulatorSettings(
        map="XTOC",
        traffic_density=0.2,
        random_traffic=False,
        traffic_mode="trigger",
        obstacle_probability=0.0,
        num_scenarios=1,
        start_seed=1105,
        horizon=120,
        headless=True,
    )

    def trace() -> tuple[tuple[tuple[float, float], ...], ...]:
        env = make_env(settings)
        samples = []
        try:
            env.reset()
            for _ in range(100):
                samples.append(
                    tuple(
                        sorted(
                            (
                                round(float(vehicle.position[0]), 6),
                                round(float(vehicle.position[1]), 6),
                            )
                            for vehicle in env.engine.traffic_manager.traffic_vehicles
                        )
                    )
                )
                env.step([0.0, 1.0])
        finally:
            env.close()
        return tuple(samples)

    first = trace()
    second = trace()

    assert first
    assert any(sample for sample in first)
    assert second == first


# --- Finish line and pinned map ----------------------------------------------------

PINNED_FIXTURE = PROJECT_ROOT / "tests/fixtures/maps/pinned-ctos-seed0.json"
# CTOS generated at seed 0, through the 1 mm fingerprint: the same on every platform.
PINNED_FIXTURE_FINGERPRINT = (
    "sha256:547424d3f4a3daf87cca1b0f56e5c4044ee17c11224b31fafffeee8fec23a814"
)

# The published v1 suite's hashes from before the finish line and pinned maps existed.
# They must never move: reports already recorded carry them.
PUBLIC_V1_MANIFEST_SHA256 = (
    "302884825036449d00568aebddf8ed3d3659ebc5f0d0bcdd0229b094baa5eea8"
)
PUBLIC_V1_ENVIRONMENT_SHA256 = {
    "practice-01-straight-clear": (
        "5e938ed67ab240bdb33e2ab95697a9105ac8dd2d8328566269896173e5f68a9a"
    ),
    "practice-02-curve-traffic": (
        "4b81a82d0418b32471d76d1ab44792ac7435b42d7720da4eb544d784176e7567"
    ),
    "practice-03-intersection-traffic": (
        "bdc99a3efe2b2ed550acdc96cff28107bf89668e37e5159d5341117ead3320cf"
    ),
    "practice-04-stopped-lead": (
        "952f95d8c78ff7075917631a9d323f41d30b7886ec74e0210c5db0d1d3f9132e"
    ),
    "practice-05-mixed-traffic-obstacles": (
        "6b6a94008309dc3bfa9b064fd8eab8496c4c66eb29fa7aba15fca961314744e1"
    ),
}

_RACE_HEADER = """version: 1
id: test-race
visibility: public
runtime:
  decision_repeat: 5
  physics_world_step_size: 0.02
  realtime_factor: 1.0
scenarios:
"""


def _write_race(tmp_path: Path, scenario: str, name: str = "race.yaml") -> Path:
    path = tmp_path / name
    path.write_text(_RACE_HEADER + scenario, encoding="utf-8")
    return path


def _pinned_scenario(map_file: Path | str, extra: str = "") -> str:
    return f"""  - id: pinned
    seed: 5
    map_file: {map_file}
    traffic_density: 0.0
    obstacle_probability: 0.0
    horizon: 50
{extra}"""


def _fixture_data() -> dict:
    return json.loads(PINNED_FIXTURE.read_text(encoding="utf-8"))


def _write_map(tmp_path: Path, data: object, name: str = "map.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_published_v1_hashes_and_metadrive_config_do_not_move(tmp_path) -> None:
    plan = load_race_plan(PROJECT_ROOT / "configs/race-public-v1.yaml")

    assert race_manifest_sha256(plan) == PUBLIC_V1_MANIFEST_SHA256
    assert {
        scenario.scenario_id: race_environment_sha256(plan, scenario)
        for scenario in plan.scenarios
    } == PUBLIC_V1_ENVIRONMENT_SHA256
    base = config_from_dict({})
    assert "pinned_map" not in base.to_dict()["simulator"]
    for scenario in plan.scenarios:
        assert scenario.arrival_distance_m is None
        assert scenario.pinned_map is None
        config = build_race_config(
            base, plan, scenario, event_log_path=tmp_path / "events.jsonl"
        )
        assert config.scenario.arrival_distance_m is None
        assert "pinned_map" not in config.to_dict()["simulator"]
        emitted = to_metadrive_config(config.simulator)
        assert emitted["map"] == scenario.map
        assert "map_config" not in emitted


def test_finish_line_reaches_the_run_and_its_hashes(tmp_path) -> None:
    case = """  - id: finish
    seed: 3
    map: XTOC
    traffic_density: 0.0
    obstacle_probability: 0.0
    horizon: 50
"""
    without = load_race_plan(_write_race(tmp_path, case, "without.yaml"))
    with_finish = load_race_plan(
        _write_race(tmp_path, case + "    arrival_distance_m: 180.5\n", "with.yaml")
    )
    scenario = with_finish.scenarios[0]

    assert scenario.arrival_distance_m == 180.5
    config = build_race_config(
        config_from_dict({}),
        with_finish,
        scenario,
        event_log_path=tmp_path / "events.jsonl",
    )
    assert config.scenario.arrival_distance_m == 180.5
    assert race_environment_sha256(with_finish, scenario) != race_environment_sha256(
        without, without.scenarios[0]
    )
    assert race_manifest_sha256(with_finish) != race_manifest_sha256(without)


@pytest.mark.parametrize("value", ["0", "-5.0", ".nan", ".inf", "true", "'200'"])
def test_finish_line_must_be_finite_and_positive(tmp_path, value: str) -> None:
    path = _write_race(
        tmp_path,
        f"""  - id: finish
    seed: 3
    map: S
    traffic_density: 0.0
    obstacle_probability: 0.0
    horizon: 50
    arrival_distance_m: {value}
""",
    )

    with pytest.raises(ValueError, match="arrival_distance_m"):
        load_race_plan(path)


def test_race_case_drives_a_pinned_map_file(tmp_path) -> None:
    plan = load_race_plan(_write_race(tmp_path, _pinned_scenario(PINNED_FIXTURE)))
    scenario = plan.scenarios[0]
    data = _fixture_data()

    assert scenario.map is None
    assert scenario.map_file == str(PINNED_FIXTURE)
    assert scenario.pinned_map is not None
    assert scenario.pinned_map.block_string == "CTOS"
    config = build_race_config(
        config_from_dict({}), plan, scenario, event_log_path=tmp_path / "e.jsonl"
    )
    assert config.simulator.map == "CTOS"
    assert config.simulator.pinned_map == scenario.pinned_map

    emitted = to_metadrive_config(config.simulator)
    assert emitted["map"] == 3
    map_config = emitted["map_config"]
    assert map_config["type"] == "pg_map_file"
    assert map_config["config"] == data["block_sequence"]
    for key in ("lane_width", "lane_num", "exit_length"):
        assert map_config[key] == data["map_config"][key]
    assert map_config["start_position"] == [0.0, 0.0]
    # MetaDrive pops keys from the entries it builds: each emitted config is fresh.
    map_config["config"][1].pop("id")
    assert to_metadrive_config(config.simulator)["map_config"]["config"][1]["id"] == "C"


def test_recorded_config_rebuilds_the_pinned_map(tmp_path) -> None:
    plan = load_race_plan(_write_race(tmp_path, _pinned_scenario(PINNED_FIXTURE)))
    config = build_race_config(
        config_from_dict({}),
        plan,
        plan.scenarios[0],
        event_log_path=tmp_path / "e.jsonl",
    )
    recorded = json.loads(json.dumps(config.to_dict()))

    assert recorded["simulator"]["pinned_map"] == {
        "block_sequence": _fixture_data()["block_sequence"],
        "map_config": {
            "lane_width": 3.5,
            "lane_num": 3,
            "exit_length": 50.0,
            "start_position": [0.0, 0.0],
        },
    }
    rebuilt = config_from_dict(recorded)
    assert rebuilt.simulator.pinned_map == config.simulator.pinned_map
    assert to_metadrive_config(rebuilt.simulator) == to_metadrive_config(
        config.simulator
    )


def test_pinned_map_label_must_match_its_blocks() -> None:
    pinned = load_pinned_map(PINNED_FIXTURE)

    with pytest.raises(ValueError, match="CTOS"):
        SimulatorSettings(map="XTOC", pinned_map=pinned)
    settings = SimulatorSettings(map="CTOS", pinned_map=pinned)
    settings.map = "S"
    with pytest.raises(ValueError, match="CTOS"):
        to_metadrive_config(settings)


def test_pinned_map_hashes_cover_content_not_path(tmp_path) -> None:
    data = _fixture_data()
    first = tmp_path / "a" / "map.json"
    second = tmp_path / "b" / "elsewhere.json"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text(json.dumps(data), encoding="utf-8")
    second.write_text(json.dumps(data, indent=4), encoding="utf-8")
    changed = copy.deepcopy(data)
    changed["block_sequence"][4]["length"] += 1.0
    third = _write_map(tmp_path, changed, "changed.json")

    plans = [
        load_race_plan(_write_race(tmp_path, _pinned_scenario(path), f"{index}.yaml"))
        for index, path in enumerate((first, second, third))
    ]
    environment = [race_environment_sha256(plan, plan.scenarios[0]) for plan in plans]
    manifest = [race_manifest_sha256(plan) for plan in plans]

    assert environment[0] == environment[1]
    assert manifest[0] == manifest[1]
    assert environment[2] != environment[0]
    assert manifest[2] != manifest[0]


@pytest.mark.parametrize(
    "fields",
    [
        "    map: S\n    map_file: {path}\n",
        "",
        "    map: ''\n",
        "    map_file: ''\n",
    ],
)
def test_race_case_names_exactly_one_map(tmp_path, fields: str) -> None:
    path = _write_race(
        tmp_path,
        """  - id: case
    seed: 3
    traffic_density: 0.0
    obstacle_probability: 0.0
    horizon: 50
"""
        + fields.format(path=PINNED_FIXTURE),
    )

    with pytest.raises(ValueError, match="map"):
        load_race_plan(path)


def _mutate(change):
    def build() -> dict:
        data = _fixture_data()
        change(data)
        return data

    return build


def _set(path: tuple, value):
    def change(data: dict) -> None:
        target = data
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


def _delete(path: tuple):
    def change(data: dict) -> None:
        target = data
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return change


@pytest.mark.parametrize(
    ("label", "build", "message"),
    [
        # MetaDrive skips the first entry, whatever it holds.
        ("first entry not I", _mutate(_set(("block_sequence", 0, "id"), "S")), "first"),
        (
            "first entry with parameters",
            _mutate(_set(("block_sequence", 0, "length"), 70.0)),
            "first",
        ),
        (
            "first entry with a socket",
            _mutate(_set(("block_sequence", 0, "pre_block_socket_index"), "0I-socket0")),
            "first",
        ),
        (
            "no block after the first",
            _mutate(lambda d: d.__setitem__("block_sequence", d["block_sequence"][:1])),
            "block",
        ),
        # MetaDrive refills a missing parameter from the seed.
        ("missing radius", _mutate(_delete(("block_sequence", 1, "radius"))), "radius"),
        ("missing t_type", _mutate(_delete(("block_sequence", 2, "t_type"))), "t_type"),
        ("unknown parameter", _mutate(_set(("block_sequence", 4, "width"), 3.0)), "width"),
        ("unknown block", _mutate(_set(("block_sequence", 4, "id"), "P")), "P"),
        # MetaDrive accepts values outside its own sampling ranges.
        ("long straight", _mutate(_set(("block_sequence", 4, "length"), 150.0)), "length"),
        ("wide curve", _mutate(_set(("block_sequence", 1, "radius"), 200.0)), "radius"),
        ("sharp curve", _mutate(_set(("block_sequence", 1, "angle"), 10.0)), "angle"),
        ("curve direction 2", _mutate(_set(("block_sequence", 1, "dir"), 2)), "dir"),
        ("t_type 3", _mutate(_set(("block_sequence", 2, "t_type"), 3)), "t_type"),
        ("fractional direction", _mutate(_set(("block_sequence", 1, "dir"), 0.5)), "dir"),
        ("boolean direction", _mutate(_set(("block_sequence", 1, "dir"), True)), "dir"),
        ("string length", _mutate(_set(("block_sequence", 4, "length"), "60")), "length"),
        ("constant changed", _mutate(_set(("block_sequence", 2, "radius"), 12.0)), "radius"),
        ("roundabout angle", _mutate(_set(("block_sequence", 3, "angle"), 90.0)), "angle"),
        # A socket must belong to the block just before.
        (
            "socket of an earlier block",
            _mutate(_set(("block_sequence", 4, "pre_block_socket_index"), "2T-socket1")),
            "socket",
        ),
        (
            "socket out of range",
            _mutate(_set(("block_sequence", 4, "pre_block_socket_index"), "3O-socket3")),
            "socket",
        ),
        (
            "integer socket",
            _mutate(_set(("block_sequence", 4, "pre_block_socket_index"), 1)),
            "socket",
        ),
        ("missing socket", _mutate(_delete(("block_sequence", 4, "pre_block_socket_index"))), "socket"),
        # The lane layout is read only from the file, and must be one MetaDrive builds.
        ("missing lane width", _mutate(_delete(("map_config", "lane_width"))), "lane_width"),
        ("extra layout key", _mutate(_set(("map_config", "seed"), 0)), "seed"),
        ("no lanes", _mutate(_set(("map_config", "lane_num"), 0)), "lane_num"),
        ("six lanes", _mutate(_set(("map_config", "lane_num"), 6)), "lane_num"),
        ("narrow lanes", _mutate(_set(("map_config", "lane_width"), 2.5)), "lane_width"),
        ("short exit", _mutate(_set(("map_config", "exit_length"), 5.0)), "exit_length"),
        (
            "start position of three",
            _mutate(_set(("map_config", "start_position"), [0, 0, 0])),
            "start_position",
        ),
        ("map features", _mutate(_set(("map_features",), {})), "map_features"),
        ("not a mapping", lambda: [1, 2], "mapping"),
    ],
)
def test_pinned_map_loader_refuses_what_metadrive_would_accept(
    tmp_path,
    label: str,
    build,
    message: str,
) -> None:
    path = _write_map(tmp_path, build())

    with pytest.raises(PinnedMapError, match=message):
        load_pinned_map(path)


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("map.json", '{"block_sequence": [], "block_sequence": []}', "duplicate"),
        ("map.json", '{"map_config": {"lane_width": NaN}}', "NaN"),
        ("map.json", "block_sequence: []\n", "JSON"),
        ("map.yaml", "{}", ".json"),
        ("map.pkl", "{}", ".json"),
    ],
)
def test_pinned_map_loader_reads_plain_json_only(
    tmp_path,
    name: str,
    content: str,
    message: str,
) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")

    with pytest.raises(PinnedMapError, match=message):
        load_pinned_map(path)


def test_pinned_map_loader_never_unpickles(tmp_path) -> None:
    path = tmp_path / "map.json"
    path.write_bytes(pickle.dumps(_fixture_data()))

    with pytest.raises(PinnedMapError):
        load_pinned_map(path)


def test_missing_pinned_map_file_is_named(tmp_path) -> None:
    path = _write_race(tmp_path, _pinned_scenario(tmp_path / "absent.json"))

    with pytest.raises(ValueError, match="absent.json"):
        load_race_plan(path)


def test_pinned_block_parameters_match_metadrive() -> None:
    from metadrive.component.algorithm.blocks_prob_dist import PGBlockDistConfig

    for block_id, parameters in PINNED_BLOCK_PARAMETERS.items():
        space = PGBlockDistConfig.get_block(block_id).PARAMETER_SPACE
        assert set(parameters) == set(space.parameters), block_id
        for name, bounds in parameters.items():
            box = space.spaces[name]
            assert (float(box.low[0]), float(box.high[0])) == (
                bounds.minimum,
                bounds.maximum,
            ), (block_id, name)
            assert bounds.integer == (box.dtype.kind == "i"), (block_id, name)


def test_geometry_fingerprint_writes_metres_to_one_millimetre() -> None:
    class Lane:
        line_types = ("broken", "solid")

        def __init__(self, x0: float, length: float) -> None:
            self.x0 = x0
            self.length = length

        def width_at(self, _: float) -> float:
            return 3.5

        def position(self, longitudinal: float, lateral: float):
            return (self.x0 + longitudinal, lateral)

    class Network:
        def __init__(self, graph) -> None:
            self.graph = graph

    def network(x0: float, order: tuple[str, ...]):
        roads = {"a": {"b": [Lane(x0, 40.0)]}, "c": {"d": [Lane(5.0, 20.0)]}}
        return Network({name: roads[name] for name in order})

    reference = geometry_fingerprint(network(0.0, ("a", "c")))

    assert reference.startswith("sha256:")
    assert geometry_fingerprint(network(0.0, ("c", "a"))) == reference
    assert geometry_fingerprint(network(-0.0001, ("a", "c"))) == reference
    assert geometry_fingerprint(network(0.0004, ("a", "c"))) == reference
    assert geometry_fingerprint(network(0.002, ("a", "c"))) != reference


def _built_fingerprint(settings: SimulatorSettings) -> str:
    env = make_env(settings)
    try:
        env.reset()
        return geometry_fingerprint(env.current_map.road_network)
    finally:
        env.close()


def test_pinned_map_rebuilds_the_same_road_under_every_seed(tmp_path) -> None:
    manifest = _write_race(
        tmp_path,
        _pinned_scenario(PINNED_FIXTURE)
        + _pinned_scenario(PINNED_FIXTURE).replace("id: pinned", "id: other").replace(
            "seed: 5", "seed: 1234"
        ),
    )
    plan = load_race_plan(manifest)
    built = [
        _built_fingerprint(
            build_race_config(
                config_from_dict({}),
                plan,
                scenario,
                event_log_path=tmp_path / scenario.scenario_id / "e.jsonl",
            ).simulator
        )
        for scenario in plan.scenarios
    ]

    assert built == [PINNED_FIXTURE_FINGERPRINT, PINNED_FIXTURE_FINGERPRINT]
    generated = SimulatorSettings(map="CTOS", traffic_density=0.0, start_seed=0)
    assert _built_fingerprint(generated) == PINNED_FIXTURE_FINGERPRINT
    generated.start_seed = 5
    assert _built_fingerprint(generated) != PINNED_FIXTURE_FINGERPRINT


@pytest.mark.instructor
def test_real_pinned_race_replays_from_its_recorded_config(tmp_path) -> None:
    output = tmp_path / "results"
    plan = load_race_plan(
        _write_race(
            tmp_path,
            _pinned_scenario(PINNED_FIXTURE).replace("horizon: 50", "horizon: 3"),
        )
    )

    report = run_race(config_from_dict({}), plan, output)

    assert report.successful is True
    replay = replay_race_output(output, trusted=True, render=False, paced=False)
    assert replay.successful is True
    assert replay.replays[0].recorded_steps == 3


# --- T-junction sockets and a pin's recorded source -------------------------------

# A T-junction is a four-way junction with one arm removed: it keeps the junction's
# socket names, less the one its t_type removes.
_T_SOCKETS = {0: ("2T-socket1", "2T-socket2"), 1: ("2T-socket0", "2T-socket2"), 2: ("2T-socket0", "2T-socket1")}


@pytest.mark.parametrize("t_type", [0, 1, 2])
def test_t_junction_sockets_are_the_junction_names_its_type_keeps(
    tmp_path, t_type: int
) -> None:
    kept = _T_SOCKETS[t_type]
    removed = f"2T-socket{t_type}"
    for socket in kept:
        data = _fixture_data()
        data["block_sequence"][2]["t_type"] = t_type
        data["block_sequence"][3]["pre_block_socket_index"] = socket
        assert load_pinned_map(_write_map(tmp_path, data)).block_string == "CTOS"
    data = _fixture_data()
    data["block_sequence"][2]["t_type"] = t_type
    data["block_sequence"][3]["pre_block_socket_index"] = removed
    with pytest.raises(PinnedMapError, match=", ".join(kept)):
        load_pinned_map(_write_map(tmp_path, data))


@pytest.mark.parametrize("t_type", [0, 1, 2])
def test_socket_names_match_what_metadrive_builds(tmp_path, t_type: int) -> None:
    data = _fixture_data()
    data["block_sequence"][2]["t_type"] = t_type
    data["block_sequence"][3]["pre_block_socket_index"] = _T_SOCKETS[t_type][0]
    pinned = load_pinned_map(_write_map(tmp_path, data))
    env = make_env(
        SimulatorSettings(map="CTOS", pinned_map=pinned, traffic_density=0.0)
    )
    try:
        env.reset()
        built = {block.name: tuple(block._sockets) for block in env.current_map.blocks}
    finally:
        env.close()

    assert built == {
        f"{index}{block.block_id}": socket_names(index, block)
        for index, block in enumerate(pinned.blocks)
    }


_SOURCE = {
    "blocks": "CTOS",
    "seed": 0,
    "lanes": 3,
    "width": 3.5,
    "fingerprint": PINNED_FIXTURE_FINGERPRINT,
    "metadrive": "0.4.3",
}


def test_pinned_map_may_record_its_source(tmp_path) -> None:
    data = _fixture_data()
    data["source"] = dict(_SOURCE)
    pinned = load_pinned_map(_write_map(tmp_path, data))

    assert pinned.source == _SOURCE
    assert pinned.to_dict()["source"] == _SOURCE
    assert "source" not in pinned.metadrive_map_config()
    assert "source" not in load_pinned_map(PINNED_FIXTURE).to_dict()
    settings = config_from_dict(
        {"simulator": {"map": "CTOS", "pinned_map": pinned.to_dict()}}
    ).simulator
    assert settings.pinned_map == pinned
    data["source"]["metadrive"] = "0.4.4"
    other = load_pinned_map(_write_map(tmp_path, data, "other.json"))
    assert other.to_dict() != pinned.to_dict()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("blocks", "CTOC", "blocks"),
        ("lanes", 2, "lanes"),
        ("width", 4.0, "width"),
        ("seed", -1, "seed"),
        ("seed", 1.5, "seed"),
        ("fingerprint", "sha256:abc", "fingerprint"),
        ("metadrive", "", "metadrive"),
        ("author", "someone", "author"),
    ],
)
def test_pinned_map_source_must_agree_with_the_road(
    tmp_path, key: str, value: object, message: str
) -> None:
    data = _fixture_data()
    data["source"] = {**_SOURCE, key: value}

    with pytest.raises(PinnedMapError, match=message):
        load_pinned_map(_write_map(tmp_path, data))


def test_recorded_fingerprint_is_checked_against_the_built_road(tmp_path) -> None:
    data = _fixture_data()
    data["source"] = dict(_SOURCE)
    pinned = load_pinned_map(_write_map(tmp_path, data))
    data["source"]["fingerprint"] = "sha256:" + "0" * 64
    wrong = load_pinned_map(_write_map(tmp_path, data, "wrong.json"))
    env = make_env(SimulatorSettings(map="CTOS", pinned_map=pinned, traffic_density=0.0))
    try:
        env.reset()
        network = env.current_map.road_network
        pinned.check_geometry(network)
        load_pinned_map(PINNED_FIXTURE).check_geometry(network)
        with pytest.raises(PinnedMapError, match="fingerprint"):
            wrong.check_geometry(network)
    finally:
        env.close()
