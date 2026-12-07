"""What of the measured scene team code receives: vla.team_scene_fields.

The arbiter and the request policy receive the measured scene less the fields the
instructor withholds. A version 2 race withholds objects, traffic lights, and whether
each lane beside is clear, so the image, through the model, is the only place team
code learns that an object is there. The model's own request loses whether each lane
beside is clear too, so no team file, the observation included, reads it.
The safety floor and command validation still judge against the whole scene. By
default nothing is withheld, and every run is as it was.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from metadrive_starter import race
from metadrive_starter.config import (
    RequestSceneFields,
    EventLogSettings,
    TeamSceneFields,
    config_from_dict,
    load_config,
)
from metadrive_starter.overlay import (
    INSTRUCTOR_OWNED,
    Allowlist,
    OverlayError,
    PermittedKey,
    apply_overlay,
)
from metadrive_starter.perception import LaneRelation, LocalScene, TrackedObject
from metadrive_starter.perception.scene import TrafficLightObservation, TrafficLightState
from metadrive_starter.planning.command_executor import VLACommandExecutor
from metadrive_starter.race import (
    RACE_BASE_CONFIGS,
    RACE_REQUEST_SCENE_FIELDS,
    RACE_TEAM_SCENE_FIELDS,
    build_race_config,
    load_race_plan,
    race_allowlist,
    race_base_config,
)
from metadrive_starter.safety import CommandDisposition, VLACommandValidator
from metadrive_starter.submission import (
    REFERENCE_SUBMISSION,
    SubmissionError,
    apply_submission_overlay,
    load_observation,
)
from metadrive_starter.vla import (
    RGBFrame,
    ScriptedModelProvider,
    VLAInferencePipeline,
    VLAInferenceScheduler,
)
from metadrive_starter.vla.observation import ObservationRequest
from metadrive_starter.vla.prompting import DefaultObservationBuilder, withhold_scene
from metadrive_starter.vla_control import VLACommandRuntime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROVISIONAL = PROJECT_ROOT / "configs/race-public-v2-provisional.yaml"
PUBLIC_V1 = PROJECT_ROOT / "configs/race-public-v1.yaml"
LOCAL_RACE = PROJECT_ROOT / "configs/race/model-local.yaml"
FIXTURE_CONFIG = PROJECT_ROOT / "configs/demo-vla-fixture.yaml"
RACE_WITHHELD = frozenset({"objects", "traffic_controls", "lane_clearance"})

STOPPED_LEAD = TrackedObject(
    object_id="lead",
    kind="vehicle",
    relative_position_m=(22.0, 0.0),
    relative_velocity_mps=(-5.0, 0.0),
    length_m=4.5,
    width_m=1.8,
    lane_relation=LaneRelation.SAME,
    in_path=True,
    path_distance_m=22.0,
    path_relative_velocity_mps=-5.0,
)
# A car alongside in the lane to the left: no lane change may start now.
CAR_ALONGSIDE = TrackedObject(
    object_id="alongside",
    kind="vehicle",
    relative_position_m=(1.0, 3.5),
    relative_velocity_mps=(0.0, 0.0),
    length_m=4.5,
    width_m=1.8,
    lane_relation=LaneRelation.LEFT,
)
RED_LIGHT = TrafficLightObservation(
    light_id="light-1",
    state=TrafficLightState.RED,
    relative_position_m=(40.0, 0.0),
    in_path=True,
    path_distance_m=40.0,
)


def _scene(timestamp_s: float, *, alongside: bool = True) -> LocalScene:
    return LocalScene(
        timestamp_s=timestamp_s,
        ego_speed_mps=5.0,
        ego_length_m=4.5,
        ego_width_m=1.8,
        lane_offset_m=0.0,
        heading_error_rad=0.0,
        objects=(STOPPED_LEAD, CAR_ALONGSIDE) if alongside else (STOPPED_LEAD,),
        traffic_lights=(RED_LIGHT,),
        left_lane_available=True,
        right_lane_available=False,
        distance_to_left_boundary_m=5.25,
        distance_to_right_boundary_m=1.75,
    )


def _answer(action: str) -> str:
    return json.dumps(
        {
            "scene_summary": "Scripted scene.",
            "relevant_hazards": [],
            "meta_action": action,
            "target_speed_mps": 9.72,
            "confidence": 0.9,
            "brief_justification": "Scripted decision.",
        }
    )


KEEP_LANE = _answer("KEEP_LANE")


class _Camera:
    def capture(self, env: object, *, timestamp_s: float) -> RGBFrame:
        return RGBFrame(timestamp_s, 1, 1, b"\x01\x02\x03")


class _Arbiter:
    """Endorses everything, and keeps every scene it is handed."""

    def __init__(self, settings=None) -> None:
        self.scenes: list[LocalScene] = []

    def begin_episode(self) -> None:
        pass

    def arbitrate(self, request):
        self.scenes.append(request.scene)
        return request.assessment

    def review(self, request) -> bool:
        self.scenes.append(request.scene)
        return True


class _Policy:
    """Asks whenever it may, and keeps every scene it is handed."""

    def __init__(self, settings=None) -> None:
        self.scenes: list[LocalScene] = []

    def begin_episode(self) -> None:
        pass

    def should_request(self, tick) -> bool:
        self.scenes.append(tick.scene)
        return True


def _drive(
    withheld: frozenset[str],
    answer: str = KEEP_LANE,
    *,
    alongside: bool = True,
    request_withheld: frozenset[str] = frozenset(),
    prompts: list[str] | None = None,
):
    arbiter, policy = _Arbiter(), _Policy()
    provider = ScriptedModelProvider([answer])
    runtime = VLACommandRuntime(
        VLAInferenceScheduler(
            VLAInferencePipeline(provider, withheld_scene_fields=request_withheld),
            minimum_interval_s=0.0,
        ),
        VLACommandValidator(),
        VLACommandExecutor(9.72),
        run_id="run-1",
        camera=_Camera(),  # type: ignore[arg-type]
        arbiter=arbiter,
        request_policy=policy,
        team_withheld=withheld,
    )
    scenes = [_scene(1.0, alongside=alongside), _scene(1.1, alongside=alongside)]
    validation = None
    try:
        runtime.update(object(), scenes[0], now_s=1.0, ego_speed_mps=5.0, cruise_speed_mps=9.72)
        deadline = time.monotonic() + 1.0
        while validation is None and time.monotonic() < deadline:
            validation = runtime.update(
                object(), scenes[1], now_s=1.1, ego_speed_mps=5.0, cruise_speed_mps=9.72
            ).validation
            time.sleep(0.001)
    finally:
        runtime.scheduler.close()
    assert validation is not None, "inference did not complete"
    if prompts is not None:
        prompts.extend(request.prompt for request in provider.requests)
    return scenes, arbiter, policy, validation


# --- The runtime ---------------------------------------------------------------


def test_withheld_fields_reach_neither_the_arbiter_nor_the_request_policy() -> None:
    _, arbiter, policy, _ = _drive(RACE_WITHHELD)

    handed = arbiter.scenes + policy.scenes
    assert len(arbiter.scenes) >= 2 and len(policy.scenes) >= 2  # arbitrate, review, ticks
    for scene in handed:
        # The seams' protocol is unchanged: a LocalScene, only emptier.
        assert isinstance(scene, LocalScene)
        assert scene.objects == () and scene.traffic_lights == ()
        # Which lanes beside are clear is judged on the objects, so it goes too; which
        # lanes exist comes from the map, and stays.
        assert scene.left_lane_clear is None and scene.right_lane_clear is None
        assert "lane_clearance" in scene.withheld
        assert scene.left_lane_available is True and scene.right_lane_available is False
        assert scene.distance_to_left_boundary_m == 5.25


def test_the_floor_still_judges_against_the_whole_scene() -> None:
    left = _answer("CHANGE_LANE_LEFT")
    _, arbiter, _, withheld = _drive(RACE_WITHHELD, left)
    _, _, _, whole = _drive(frozenset(), left)

    # The arbiter never saw the car alongside, and endorsed the change; the floor
    # refuses it against the whole scene, exactly as it does by default.
    assert all(scene.objects == () for scene in arbiter.scenes)
    assert withheld == whole
    assert withheld.disposition is not CommandDisposition.ACCEPTED


def test_the_floors_lane_change_check_is_unchanged_with_the_lane_clear_flags_withheld() -> None:
    # The floor judges a lane change on the objects in the whole scene, never on the
    # lane-clear flags: into a clear lane beside, it decides exactly as by default.
    left = _answer("CHANGE_LANE_LEFT")
    _, arbiter, _, withheld = _drive(RACE_WITHHELD, left, alongside=False)
    _, _, _, whole = _drive(frozenset(), left, alongside=False)

    assert all(scene.left_lane_clear is None for scene in arbiter.scenes)
    assert withheld == whole
    assert withheld.disposition is CommandDisposition.ACCEPTED


def test_a_race_request_says_which_lanes_exist_and_never_whether_one_is_clear() -> None:
    occupied: list[str] = []
    clear: list[str] = []
    _drive(RACE_WITHHELD, request_withheld=RACE_WITHHELD, prompts=occupied)
    _drive(RACE_WITHHELD, request_withheld=RACE_WITHHELD, alongside=False, prompts=clear)

    # The car alongside changes nothing the model is told: only the image shows it.
    assert occupied and occupied == clear
    assert '"lanes":{"left":{"available":true},"right":{"available":false}}' in occupied[0]
    assert "observed_clear" not in occupied[0]
    # With the flags kept, as outside a race, the same two scenes are told apart.
    kept: list[str] = []
    _drive(RACE_WITHHELD, request_withheld=frozenset({"objects"}), prompts=kept)
    assert '"observed_clear":false' in kept[0]


def test_the_floor_refuses_a_change_into_an_occupied_lane_that_no_team_file_was_told_of() -> None:
    left = _answer("CHANGE_LANE_LEFT")
    _, arbiter, policy, raced = _drive(RACE_WITHHELD, left, request_withheld=RACE_WITHHELD)
    _, _, _, whole = _drive(frozenset(), left)

    assert all(
        scene.objects == () and scene.left_lane_clear is None
        for scene in arbiter.scenes + policy.scenes
    )
    assert raced == whole
    assert raced.disposition is not CommandDisposition.ACCEPTED
    # Into a clear lane the floor lets the same change start.
    _, _, _, free = _drive(RACE_WITHHELD, left, alongside=False, request_withheld=RACE_WITHHELD)
    assert free.disposition is CommandDisposition.ACCEPTED


def test_by_default_team_code_receives_the_measured_scene_itself() -> None:
    scenes, arbiter, policy, _ = _drive(frozenset())

    assert arbiter.scenes and policy.scenes
    assert all(any(scene is s for s in scenes) for scene in arbiter.scenes + policy.scenes)


def test_the_runtime_refuses_an_unknown_field() -> None:
    with pytest.raises(ValueError, match="team_withheld"):
        VLACommandRuntime(
            VLAInferenceScheduler(
                VLAInferencePipeline(ScriptedModelProvider([KEEP_LANE])), minimum_interval_s=0.0
            ),
            VLACommandValidator(),
            VLACommandExecutor(9.72),
            run_id="run-1",
            team_withheld=frozenset({"lidar"}),
        )


# --- Configuration ---------------------------------------------------------------


def test_by_default_nothing_is_withheld_and_no_recorded_config_changes() -> None:
    assert TeamSceneFields().withheld == frozenset()
    for path in sorted((PROJECT_ROOT / "configs").rglob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        if "\nvla:" not in f"\n{text}" or "scenarios:" in text:
            continue
        config = load_config(path)
        assert config.vla.team_scene_fields.withheld == frozenset(), path.name
        # A config that does not narrow it records it no more than before.
        assert "team_scene_fields" not in config.to_dict()["vla"], path.name


def test_the_key_reads_and_records_like_the_observations_own() -> None:
    config = config_from_dict({"vla": {"team_scene_fields": {"objects": False}}})

    assert config.vla.team_scene_fields.withheld == {"objects"}
    assert config.to_dict()["vla"]["team_scene_fields"]["objects"] is False
    recorded = config.to_dict()["vla"]["team_scene_fields"]
    assert config_from_dict({"vla": {"team_scene_fields": recorded}}).vla == config.vla
    with pytest.raises(ValueError, match=r"vla\.team_scene_fields\.objects must be a boolean"):
        config_from_dict({"vla": {"team_scene_fields": {"objects": "no"}}})
    with pytest.raises(ValueError, match=r"vla\.team_scene_fields\.lane_clearance needs lanes"):
        config_from_dict({"vla": {"team_scene_fields": {"lanes": False}}})


# --- The race -----------------------------------------------------------------


def _keeping_lane_clearance(config):
    """``config`` with its request's lane clearance kept, as a base might say."""
    config.vla = replace(
        config.vla,
        request_scene_fields=replace(config.vla.request_scene_fields, lane_clearance=True),
    )
    return config


def _allowing_everything(config):
    """``config`` whose request carries the whole measured scene, as another base
    configuration given with --config might."""
    config.vla = replace(config.vla, request_scene_fields=RequestSceneFields())
    return config


@pytest.mark.parametrize(
    "allow", [_keeping_lane_clearance, _allowing_everything], ids=["lane-clearance", "everything"]
)
def test_a_version_2_race_withholds_objects_lights_and_lane_clearance_from_team_code(
    tmp_path, allow
) -> None:
    plan = load_race_plan(PROVISIONAL)
    base = race_base_config(allow(load_config(LOCAL_RACE)), plan)
    assert base.vla.request_scene_fields.lane_clearance is True

    for case in plan.scenarios:
        config = build_race_config(base, plan, case, event_log_path=tmp_path / "e.jsonl")
        assert config.vla.team_scene_fields == RACE_TEAM_SCENE_FIELDS
        assert config.vla.team_scene_fields.withheld == RACE_WITHHELD
        # The model's request carries no objects, traffic lights or lane clearance
        # whatever the base says; which lanes exist stays, from the map.
        assert config.vla.request_scene_fields == RACE_REQUEST_SCENE_FIELDS
        assert config.vla.request_scene_fields.lanes is True
        assert config.vla.request_scene_fields.withheld == RACE_WITHHELD


def test_a_version_1_race_hands_team_code_the_whole_scene(tmp_path) -> None:
    plan = load_race_plan(PUBLIC_V1)
    base = _keeping_lane_clearance(load_config(LOCAL_RACE))
    base.vla = replace(base.vla, team_scene_fields=TeamSceneFields(objects=False))

    config = build_race_config(base, plan, plan.scenarios[0], event_log_path=tmp_path / "e.jsonl")

    assert config.vla.team_scene_fields.withheld == frozenset()
    assert "team_scene_fields" not in config.to_dict()["vla"]
    # Its request is what the base configuration allows, as when its suites were published.
    assert config.vla.request_scene_fields == base.vla.request_scene_fields
    assert config.vla.request_scene_fields.lane_clearance is True


@pytest.mark.parametrize("path", RACE_BASE_CONFIGS)
def test_the_race_base_configurations_state_the_request_the_race_sends(path: str) -> None:
    fields = load_config(PROJECT_ROOT / path).vla.request_scene_fields
    assert fields == RACE_REQUEST_SCENE_FIELDS
    assert fields.withheld == RACE_WITHHELD


def _race_observation_prompts(tmp_path, factory) -> dict[bool, str]:
    """What ``factory``'s builder writes in a version 2 race, with a car alongside
    in the lane to the left and without."""
    plan = load_race_plan(PROVISIONAL)
    base = race_base_config(load_config(LOCAL_RACE), plan)
    config = build_race_config(base, plan, plan.scenarios[0], event_log_path=tmp_path / "e.jsonl")
    withheld = config.vla.request_scene_fields.withheld
    builder = factory(config.observation)
    return {
        alongside: builder.build(
            ObservationRequest(
                frame=RGBFrame(1.0, 1, 1, b"\x01\x02\x03"),
                now_s=1.0,
                action_horizon_s=config.vla.action_horizon_s,
                scene=withhold_scene(_scene(1.0, alongside=alongside), withheld),
                ego_speed_mps=5.0,
                cruise_speed_mps=9.72,
                model_id=config.vla.http.model_id,
                withheld=withheld,
            )
        ).prompt
        for alongside in (True, False)
    }


@pytest.mark.parametrize(
    "factory",
    [lambda settings: DefaultObservationBuilder(), load_observation(PROJECT_ROOT / "submission")],
    ids=["default", "stub"],
)
def test_the_default_and_shipped_observations_write_no_lane_clearance_in_a_race(
    tmp_path, factory
) -> None:
    prompts = _race_observation_prompts(tmp_path, factory)

    assert prompts[True] == prompts[False]
    assert '"lanes":{"left":{"available":true},"right":{"available":false}}' in prompts[True]
    assert "observed_clear" not in prompts[True]


@pytest.mark.instructor
def test_the_reference_observation_says_a_lane_exists_and_not_whether_it_is_clear(
    tmp_path,
) -> None:
    prompts = _race_observation_prompts(tmp_path, load_observation(REFERENCE_SUBMISSION))

    assert prompts[True] == prompts[False]
    assert "The lane to the left exists.\n" in prompts[True]
    assert "The lane to the right does not exist." in prompts[True]


def test_no_team_file_can_set_the_key(tmp_path) -> None:
    assert "vla.team_scene_fields" in INSTRUCTOR_OWNED
    with pytest.raises(ValueError, match="instructor-owned"):
        Allowlist("widened", (PermittedKey("vla.team_scene_fields.objects"),))
    plan = load_race_plan(PROVISIONAL)
    base = race_base_config(load_config(LOCAL_RACE), plan)
    with pytest.raises(OverlayError, match=r"vla\.team_scene_fields\.objects is not permitted"):
        apply_overlay(base, {"vla": {"team_scene_fields": {"objects": True}}}, race_allowlist(plan))
    submission = tmp_path / "submission"
    submission.mkdir()
    (submission / "agent.yaml").write_text(
        "vla:\n  team_scene_fields:\n    objects: true\n", encoding="utf-8"
    )
    with pytest.raises(SubmissionError, match=r"vla\.team_scene_fields\.objects is not permitted"):
        apply_submission_overlay(base, submission, allowlist=race_allowlist(plan))


def test_the_race_states_what_team_code_receives_in_its_version_2_hash() -> None:
    assert race.race_only_settings()["vla.team_scene_fields"] == RACE_TEAM_SCENE_FIELDS
    assert race.race_only_settings()["vla.request_scene_fields"] == RACE_REQUEST_SCENE_FIELDS


# --- In MetaDrive -------------------------------------------------------------

# What the floor decides each tick, and what it validates.
FLOOR_EVENTS = {"control_applied", "command_validation", "safety_intervention", "safety_transition"}


def _floor(payload, run_id: str) -> object:
    """An event's payload less what differs between two runs of the same drive:
    the run's own id, inside command ids, and how long arbitration took."""
    if isinstance(payload, dict):
        return {
            key: _floor(value, run_id) for key, value in payload.items() if key != "elapsed_s"
        }
    if isinstance(payload, list):
        return [_floor(value, run_id) for value in payload]
    if isinstance(payload, str):
        return payload.replace(run_id, "<run>")
    return payload


@pytest.mark.needs("fixtures")
def test_in_a_drive_team_code_sees_no_stopped_car_while_the_floor_brakes_for_it(
    tmp_path,
) -> None:
    pytest.importorskip("metadrive")

    def drive(withheld: TeamSceneFields, name: str):
        config = load_config(FIXTURE_CONFIG)
        config.vla = replace(
            config.vla,
            fixture=replace(config.vla.fixture, path=str(PROJECT_ROOT / config.vla.fixture.path)),
            team_scene_fields=withheld,
        )
        config.simulator.horizon = 60
        config.scenario = replace(config.scenario, stopped_vehicle_ahead_m=15.0)
        config.event_log = EventLogSettings(
            enabled=True, path=str(tmp_path / name / "events.jsonl"), scenario_id=name
        )
        arbiter, policy = _Arbiter(), _Policy()
        summary = run_simulation(
            config,
            # The shipped controller: a student release has no reference.
            controller_factory=load_controller(PROJECT_ROOT / "submission"),
            arbitration_factory=lambda settings: arbiter,
            request_policy_factory=lambda settings: policy,
        )
        safety = [
            (record.sim_time_s, record.event_type, _floor(record.payload, record.run_id))
            for record in read_event_log(config.event_log.path)
            if record.event_type in FLOOR_EVENTS
        ]
        return summary, arbiter, policy, safety

    from metadrive_starter.events import read_event_log
    from metadrive_starter.simulation import run_simulation
    from metadrive_starter.submission import load_controller

    _, whole_arbiter, whole_policy, whole_safety = drive(TeamSceneFields(), "whole")
    summary, arbiter, policy, safety = drive(RACE_TEAM_SCENE_FIELDS, "race")

    # By default the team sees the stopped car; in the race it never does.
    assert any(scene.objects for scene in whole_policy.scenes)
    assert policy.scenes and all(scene.objects == () for scene in policy.scenes)
    assert all(scene.objects == () for scene in arbiter.scenes)
    # The floor brakes for it all the same: every safety and validation record matches.
    assert safety and safety == whole_safety
    assert summary.safety_interventions > 0
    assert not summary.crashed
