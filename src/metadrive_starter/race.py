from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

import yaml

from metadrive_starter.config import (
    AppConfig,
    EpisodeRecordingSettings,
    EventLogSettings,
    RequestSceneFields,
    ScenarioSettings,
    TeamSceneFields,
)
from metadrive_starter.evaluation import aggregate_run_summaries
from metadrive_starter.events import to_json_value
from metadrive_starter.overlay import Allowlist, assignment_4
from metadrive_starter.pinned_map import PinnedMap, load_pinned_map
from metadrive_starter.race_cases import (
    CASE_FIELDS,
    RACE_VEHICLE_MODEL,
    CaseStart,
    check_benchmark_time,
    parse_case_start,
)
from metadrive_starter.race_limits import (
    OpenSetting,
    RequestLimits,
    apply_request_limits,
    check_open_settings,
    check_settings,
    limits_record,
    parse_open_settings,
    parse_request_limits,
    start_request_interval,
)
from metadrive_starter.simulation import RunSummary, run_simulation


RACE_MANIFEST_VERSION = 1
# The floor's crawl-out, part of the race world (ADR-0009, amended 25 November): a
# car that emergency braking holds about 3 m behind a stopped vehicle may still leave
# it on the short transition, so one refused lane change no longer ends its race.
RACE_CRAWL_OUT_FRONT_GAP_M = 2.95
_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


@dataclass(frozen=True)
class RaceRuntime:
    decision_repeat: int
    physics_world_step_size: float
    realtime_factor: float

    def __post_init__(self) -> None:
        if not _positive_integer(self.decision_repeat):
            raise ValueError("race runtime decision_repeat must be a positive integer")
        if not _positive_finite(self.physics_world_step_size):
            raise ValueError(
                "race runtime physics_world_step_size must be finite and positive"
            )
        if not _positive_finite(self.realtime_factor):
            raise ValueError("race runtime realtime_factor must be finite and positive")
        if self.realtime_factor != 1.0:
            raise ValueError("race runtime realtime_factor must be 1.0")


@dataclass(frozen=True)
class RaceScenario:
    scenario_id: str
    seed: int
    # A block string drawn from the seed; None when the case drives a pinned map.
    map: str | None
    traffic_density: float
    obstacle_probability: float
    horizon: int
    stopped_vehicle_ahead_m: float | None = None
    # The finish line: route distance from the ego's start at which the case arrives
    # and ends; None arrives at MetaDrive's destination, the end of the map.
    arrival_distance_m: float | None = None
    # The pinned map file as the manifest names it, and the road it holds. Hashes
    # cover the road, never the path.
    map_file: str | None = None
    pinned_map: PinnedMap | None = None
    # Version 2 only: the start lane, with the car's fixed forces, and what the case
    # places along the route (race_cases).
    start: CaseStart | None = None
    # Version 2 only: a reference drive's median finish time, in simulated seconds.
    benchmark_time_s: float | None = None

    def __post_init__(self) -> None:
        _validate_id(self.scenario_id, "race scenario id")
        if self.start is not None:
            if not isinstance(self.start, CaseStart):
                raise ValueError("race scenario start must be a CaseStart")
            if self.pinned_map is not None:
                self.start.check_lanes(
                    self.pinned_map.lane_num,
                    f"race scenario {self.scenario_id}",
                    lane_count_changes=self.pinned_map.changes_lane_count,
                )
        check_benchmark_time(self.benchmark_time_s, f"race scenario {self.scenario_id}")
        if not _non_negative_integer(self.seed):
            raise ValueError("race scenario seed must be a non-negative integer")
        if (self.map is None) == (self.pinned_map is None):
            raise ValueError("race scenario must name exactly one of map and map_file")
        if self.map is not None and (
            not isinstance(self.map, str) or not self.map.strip()
        ):
            raise ValueError("race scenario map must not be empty")
        if self.pinned_map is not None and not isinstance(self.pinned_map, PinnedMap):
            raise ValueError("race scenario pinned_map must be a pinned map")
        if (self.map_file is None) != (self.pinned_map is None):
            raise ValueError("race scenario map_file must come with its pinned map")
        if not _unit_interval(self.traffic_density):
            raise ValueError(
                "race scenario traffic_density must be finite and between 0 and 1"
            )
        if not _unit_interval(self.obstacle_probability):
            raise ValueError(
                "race scenario obstacle_probability must be finite and between 0 and 1"
            )
        if not _positive_integer(self.horizon):
            raise ValueError("race scenario horizon must be a positive integer")
        if self.stopped_vehicle_ahead_m is not None and not _positive_finite(
            self.stopped_vehicle_ahead_m
        ):
            raise ValueError(
                "race scenario stopped_vehicle_ahead_m must be finite and positive"
            )
        if self.arrival_distance_m is not None and not _positive_finite(
            self.arrival_distance_m
        ):
            raise ValueError(
                "race scenario arrival_distance_m must be finite and positive"
            )


@dataclass(frozen=True)
class RacePlan:
    suite_id: str
    visibility: str
    runtime: RaceRuntime
    scenarios: tuple[RaceScenario, ...]
    version: int = RACE_MANIFEST_VERSION
    # Version 2 only: the settings opened upward, each with its limit, and the
    # request limits every case runs under (race_limits).
    open_settings: tuple[OpenSetting, ...] = ()
    requests: RequestLimits | None = None

    def __post_init__(self) -> None:
        _check_version(self.version)
        if self.version < RACE_LIMITS_VERSION and (self.open_settings or self.requests):
            raise ValueError(
                f"race open_settings and requests need manifest version {RACE_LIMITS_VERSION}"
            )
        if self.version >= RACE_LIMITS_VERSION and not isinstance(self.requests, RequestLimits):
            raise ValueError(
                f"a version {self.version} race manifest must state its requests"
            )
        if not isinstance(self.open_settings, tuple) or any(
            not isinstance(setting, OpenSetting) for setting in self.open_settings
        ):
            raise ValueError("race open_settings must be a tuple of OpenSetting")
        check_settings(self.open_settings)
        _validate_id(self.suite_id, "race suite id")
        if self.visibility not in {"public", "hidden"}:
            raise ValueError("race visibility must be 'public' or 'hidden'")
        if not isinstance(self.runtime, RaceRuntime):
            raise ValueError("race runtime must be RaceRuntime")
        if not self.scenarios:
            raise ValueError("race scenarios must not be empty")
        scenario_ids = [scenario.scenario_id for scenario in self.scenarios]
        if len(set(scenario_ids)) != len(scenario_ids):
            raise ValueError("race scenario ids must be unique")
        for scenario in self.scenarios:
            stated = scenario.start is not None or scenario.benchmark_time_s is not None
            if self.version < RACE_LIMITS_VERSION and stated:
                raise ValueError(
                    f"race scenario {scenario.scenario_id} states a start or a benchmark, "
                    f"which need manifest version {RACE_LIMITS_VERSION}"
                )
            if self.version >= RACE_LIMITS_VERSION and scenario.start is None:
                raise ValueError(
                    f"race scenario {scenario.scenario_id} must state start_lane in a "
                    f"version {self.version} manifest"
                )


@dataclass(frozen=True)
class RaceRunResult:
    scenario_id: str
    status: str
    environment_sha256: str
    event_log_path: str
    replay_artifact_path: str | None = None
    replay_artifact_sha256: str | None = None
    summary: RunSummary | None = None
    error_category: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class RaceReport:
    suite_id: str
    visibility: str
    rendered: bool
    manifest_sha256: str
    base_config_sha256: str
    output_dir: str
    runs: tuple[RaceRunResult, ...]
    aggregate: Mapping[str, object]
    # The cases a run drove when it drove only some (``race --case``); None for a
    # run of every case, whose report keeps its fields as before.
    cases_run: tuple[str, ...] | None = None

    @property
    def partial(self) -> bool:
        return self.cases_run is not None

    @property
    def successful(self) -> bool:
        return all(run.status == "completed" for run in self.runs)

    def to_dict(self) -> dict[str, object]:
        value = to_json_value(self)
        assert isinstance(value, dict)
        if self.cases_run is None:
            del value["cases_run"]
        else:
            # A partial run is for iterating; grading takes only a run of every case.
            value["partial"] = True
        value["successful"] = self.successful
        return value


# Version 2 adds the race's limits: the settings it opens upward and its request
# limits. Version 1 suites load and hash exactly as they always have.
RACE_LIMITS_VERSION = 2
RACE_MANIFEST_VERSIONS = (RACE_MANIFEST_VERSION, RACE_LIMITS_VERSION)


def load_race_plan(path: Path | str) -> RacePlan:
    manifest_path = Path(path)
    text = manifest_path.read_text(encoding="utf-8")
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError("race manifest must be a mapping")
    version = _whole_number(value.get("version"))
    _check_version(version)
    if version >= RACE_LIMITS_VERSION:
        # yaml.safe_load keeps the last of a repeated key without a word, which
        # would let a second open_settings entry silently replace the first.
        # Version 1 manifests load as they always have.
        value = yaml.load(text, Loader=_UniqueKeyLoader)  # a SafeLoader subclass
    allowed = {"version", "id", "visibility", "runtime", "scenarios"}
    if version >= RACE_LIMITS_VERSION:
        allowed |= {"open_settings", "requests"}
    _reject_unknown(value, allowed, "race manifest")
    open_settings: tuple[OpenSetting, ...] = ()
    requests: RequestLimits | None = None
    if version >= RACE_LIMITS_VERSION:
        open_settings = parse_open_settings(value.get("open_settings"))
        if "requests" not in value:
            raise ValueError(
                f"a version {version} race manifest must state its requests: "
                "minimum_interval_s and maximum_per_case"
            )
        requests = parse_request_limits(value["requests"])

    runtime_value = value.get("runtime")
    if not isinstance(runtime_value, dict):
        raise ValueError("race runtime must be a mapping")
    _reject_unknown(
        runtime_value,
        {"decision_repeat", "physics_world_step_size", "realtime_factor"},
        "race runtime",
    )
    runtime = RaceRuntime(
        decision_repeat=_required(runtime_value, "decision_repeat", "race runtime"),
        physics_world_step_size=_required(
            runtime_value,
            "physics_world_step_size",
            "race runtime",
        ),
        realtime_factor=_required(runtime_value, "realtime_factor", "race runtime"),
    )

    raw_scenarios = value.get("scenarios")
    if not isinstance(raw_scenarios, list):
        raise ValueError("race scenarios must be a list")
    return RacePlan(
        suite_id=_required(value, "id", "race manifest"),
        visibility=_required(value, "visibility", "race manifest"),
        runtime=runtime,
        scenarios=tuple(_parse_scenario(item, version) for item in raw_scenarios),
        version=version,
        open_settings=open_settings,
        requests=requests,
    )


class _UniqueKeyLoader(yaml.SafeLoader):
    """A safe YAML loader that refuses a mapping key repeated anywhere in the file."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                repeated = key in seen
            except TypeError:
                continue  # an unhashable key; the safe constructor refuses it
            if repeated:
                raise ValueError(
                    f"race manifest repeats the key {key!r} on line "
                    f"{key_node.start_mark.line + 1}"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _whole_number(version: object) -> object:
    # Main reads `version: 1.0` as version 1 and hashes it as 1; keep that, and read
    # 2.0 as 2 by the same rule.
    if isinstance(version, float) and version.is_integer():
        return int(version)
    return version


def _check_version(version: object) -> None:
    # An integer only, once a manifest's whole-number float is read as one: a plan
    # holding 1.0 would hash as 1.0 and move the manifest hash.
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version not in RACE_MANIFEST_VERSIONS
    ):
        raise ValueError(
            "race manifest version must be one of "
            + ", ".join(str(item) for item in RACE_MANIFEST_VERSIONS)
        )


# A version 2 race drives the model with the safety floor on; these start it so.
RACE_BASE_CONFIGS = (
    "configs/race/model-vertex.yaml",
    "configs/race/model-local.yaml",
    "configs/race/model-fixture.yaml",
)


def race_base_config(base_config: AppConfig, plan: RacePlan) -> AppConfig:
    """The configuration a race starts from, before a team's ``agent.yaml``.

    A version 1 plan returns a copy of ``base_config`` unchanged. A version 2 plan
    refuses a base without the safety floor on or the model driving, and starts the
    request interval at the manifest's least interval, whatever the base says, so a
    team's ``agent.yaml`` may raise it from there and never lower it.
    """
    config = copy.deepcopy(base_config)
    if plan.version < RACE_LIMITS_VERSION:
        return config
    _check_race_base(config)
    start_request_interval(config, plan.requests)
    return config


def _check_race_base(config: AppConfig) -> None:
    off = [
        name
        for name, enabled in (
            ("safety.enabled", config.safety.enabled),
            ("vla.enabled", config.vla.enabled),
        )
        if not enabled
    ]
    if off:
        raise ValueError(
            "a version 2 race drives the model with the safety floor on, but "
            + " and ".join(f"{name} is false" for name in off)
            + "; start from "
            + ", ".join(RACE_BASE_CONFIGS[:-1])
            + " or "
            + RACE_BASE_CONFIGS[-1]
        )


def race_allowlist(plan: RacePlan) -> Allowlist:
    """Assignment 4's allowlist under this plan's limits.

    A version 1 plan states none, so it permits exactly what Assignment 3 does.
    """
    return assignment_4(
        {setting.path: setting.maximum for setting in plan.open_settings},
        minimum_interval_s=None
        if plan.requests is None
        else plan.requests.minimum_interval_s,
    )


def run_race(
    base_config: AppConfig,
    plan: RacePlan,
    output_dir: Path | str,
    *,
    dry_run: bool = False,
    render: bool = False,
    runner: Callable[..., RunSummary] = run_simulation,
    case_ids: Sequence[str] | None = None,
) -> RaceReport:
    """Run every case of ``plan`` on ``base_config``, the configuration a team drives.

    For a version 2 plan, ``base_config`` must already hold the manifest's request
    interval: apply ``race_base_config`` to the instructor base configuration first,
    then the team's ``agent.yaml``, as the ``race`` command does. ``run_race`` cannot
    do it itself, since after the team's overlay it would erase a raised interval.
    Without that step the base configuration's interval stands, and a team value
    between the manifest's and the base's is refused as a lowering.

    ``case_ids`` drives only those cases, in manifest order, and marks the report
    partial; each case is built and hashed exactly as in a run of every case.
    """
    if not isinstance(base_config, AppConfig):
        raise TypeError("base_config must be an AppConfig")
    if not isinstance(plan, RacePlan):
        raise TypeError("plan must be a RacePlan")
    if not isinstance(render, bool):
        raise TypeError("render must be a boolean")

    scenarios = select_race_cases(plan, case_ids)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    runs: list[RaceRunResult] = []

    for scenario in scenarios:
        event_log_path = root / scenario.scenario_id / "events.jsonl"
        config = build_race_config(
            base_config,
            plan,
            scenario,
            event_log_path=event_log_path,
            render=render,
        )
        environment_sha256 = race_environment_sha256(
            plan,
            scenario,
            render=render,
        )
        try:
            summary = runner(config, dry_run=dry_run)
            if not dry_run and (
                summary.replay_artifact_path is None
                or summary.replay_artifact_sha256 is None
            ):
                raise RuntimeError("race run did not produce a replay artifact")
        except Exception as exc:
            runs.append(
                RaceRunResult(
                    scenario_id=scenario.scenario_id,
                    status="failed",
                    environment_sha256=environment_sha256,
                    event_log_path=str(event_log_path.resolve()),
                    error_category=type(exc).__name__,
                    error_message=str(exc),
                )
            )
        else:
            runs.append(
                RaceRunResult(
                    scenario_id=scenario.scenario_id,
                    status="completed",
                    environment_sha256=environment_sha256,
                    event_log_path=str(event_log_path.resolve()),
                    replay_artifact_path=summary.replay_artifact_path,
                    replay_artifact_sha256=summary.replay_artifact_sha256,
                    summary=summary,
                )
            )

    summaries = tuple(run.summary for run in runs if run.summary is not None)
    report = RaceReport(
        suite_id=plan.suite_id,
        visibility=plan.visibility,
        rendered=render,
        manifest_sha256=race_manifest_sha256(plan),
        base_config_sha256=_sha256(base_config.to_dict()),
        output_dir=str(root),
        runs=tuple(runs),
        aggregate=aggregate_run_summaries(summaries, total_runs=len(runs)),
        cases_run=None
        if case_ids is None
        else tuple(scenario.scenario_id for scenario in scenarios),
    )
    (root / "summary.json").write_text(
        json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def select_race_cases(
    plan: RacePlan, case_ids: Sequence[str] | None
) -> tuple[RaceScenario, ...]:
    """The plan's cases named by ``case_ids``, in manifest order; all without any."""
    if case_ids is None:
        return plan.scenarios
    available = [scenario.scenario_id for scenario in plan.scenarios]
    unknown = [case_id for case_id in case_ids if case_id not in available]
    if unknown:
        raise ValueError(
            f"unknown race case id: {', '.join(unknown)}; "
            f"{plan.suite_id} has {', '.join(available)}"
        )
    if not case_ids:
        raise ValueError("at least one race case id is required")
    return tuple(scenario for scenario in plan.scenarios if scenario.scenario_id in case_ids)


# The floor's route tracker finds an ego it lost on a stretch with nothing in range,
# so a stopped car just past a bend is in the path as soon as it is in range. Race
# only: Assignments 1 to 3 drive with the tracker as they were measured.
RACE_FUTURE_PATH_RECOVERY_DISTANCE_M = 5.0
# The crawl-out's transition, the planner's default, held fixed in a version 2 race so
# its environment hash can state it (a base configuration could otherwise move it).
RACE_CRAWL_OUT_TRANSITION_M = 7.0
# A lane change at speed, in a version 2 race (TA, 4 December): its transition is
# 1.6 s of travel when the change starts, never under the 18 m every change takes
# elsewhere. On a fixed 18 m path an edge-lane change at the race's largest curve
# limit, 6 m/s², left the road from 17 m/s: the path's own curve limit, about 11 m/s,
# braked the car fully through the change and it swung 27-30 degrees toward the edge.
# A 30 m path kept every change tried on the road at 18 and 22 m/s. At 1.6 s the path's
# sharpest radius grows with the square of the speed, so at a 6 m/s² curve limit the
# change's own limit stays near 95% of the speed it starts at: 18 m up to 11.25 m/s,
# 30 m at 18.75 m/s, 44.8 m at 28 m/s. The crawl-out keeps its own 7 m.
RACE_LANE_CHANGE_TRANSITION_M = 18.0
RACE_LANE_CHANGE_TRANSITION_S = 1.6
# An aborted lane change at speed, in a version 2 race (TA, 4 December): the route
# snapped back to the measured lane's centreline with no transition, the change's curve
# limit went with its path, and the speed loop opened the throttle while the car was
# still turned, so an abort 0.5-0.7 s into a change at 18-19 m/s left the road. Now the
# car returns over a path from where it is, as long as the change's own (1.6 s of
# travel, never under 18 m), whose curve limit the planner keeps while the floor still
# judges against the lane's centre.
RACE_ABORT_RETURN_TRANSITION_S = 1.6
# What the arbiter and the request policy receive of the measured scene in a version
# 2 race: no objects, no traffic lights, and no lane clearance, which is judged on the
# objects up to 47 m ahead in the lanes beside. The image, through the model, is the
# only place team code learns of them. Lanes stay: which lanes exist and the road's
# edges come from the map, not from objects. The floor judges against the whole scene.
RACE_TEAM_SCENE_FIELDS = TeamSceneFields(
    lane_clearance=False, traffic_controls=False, objects=False
)
# What the model's own request (vla.request_scene_fields), and so a team's observation,
# carries of the measured scene in a version 2 race, whatever the base configuration
# says: no objects, no traffic lights, and no lane clearance, so no measured fact
# about other road users reaches any team file. The lane-clear flags are judged on the
# objects up to 47 m ahead in the lanes beside, enough for a team's observation to pick
# the free side without the image. Which lanes exist stays, as for the arbiter: it
# comes from the map. The floor still judges against the whole scene.
RACE_REQUEST_SCENE_FIELDS = RequestSceneFields(
    lanes=True, lane_clearance=False, traffic_controls=False, objects=False
)


def race_only_settings() -> dict[str, object]:
    """The settings a race sets that no manifest states, as a version 2 hash sees them.

    A version 1 hash leaves them out, so published suites keep their hashes.
    """
    return {
        "planner.future_path_recovery_distance_m": RACE_FUTURE_PATH_RECOVERY_DISTANCE_M,
        "planner.lane_change_transition_m": RACE_LANE_CHANGE_TRANSITION_M,
        "planner.lane_change_transition_s": RACE_LANE_CHANGE_TRANSITION_S,
        "planner.abort_return_transition_s": RACE_ABORT_RETURN_TRANSITION_S,
        "command_validation.crawl_out_front_gap_m": RACE_CRAWL_OUT_FRONT_GAP_M,
        "planner.crawl_out_transition_m": RACE_CRAWL_OUT_TRANSITION_M,
        "vla.team_scene_fields": RACE_TEAM_SCENE_FIELDS,
        "vla.request_scene_fields": RACE_REQUEST_SCENE_FIELDS,
    }


def build_race_config(
    base_config: AppConfig,
    plan: RacePlan,
    scenario: RaceScenario,
    *,
    event_log_path: Path | str,
    render: bool = False,
) -> AppConfig:
    """Apply an immutable race world around a tunable controller/model config.

    ``base_config`` is the team's configuration. For a version 2 plan it comes from
    ``race_base_config`` followed by the team's ``agent.yaml`` (see ``run_race``);
    this holds every case to the manifest's limits but never lowers the interval to
    the manifest's, since a team may have raised it.
    """
    if scenario not in plan.scenarios:
        raise ValueError("race scenario does not belong to plan")
    if not isinstance(render, bool):
        raise TypeError("render must be a boolean")
    if plan.version >= RACE_LIMITS_VERSION:
        _check_race_base(base_config)
    config = copy.deepcopy(base_config)
    simulator = config.simulator
    if scenario.pinned_map is not None:
        simulator.map = scenario.pinned_map.block_string
        simulator.pinned_map = scenario.pinned_map
    else:
        simulator.map = scenario.map
        simulator.pinned_map = None
    simulator.traffic_density = scenario.traffic_density
    simulator.random_traffic = False
    simulator.traffic_mode = "trigger"
    simulator.obstacle_probability = scenario.obstacle_probability
    simulator.num_scenarios = 1
    simulator.start_seed = scenario.seed
    simulator.decision_repeat = plan.runtime.decision_repeat
    simulator.physics_world_step_size = plan.runtime.physics_world_step_size
    simulator.horizon = scenario.horizon
    simulator.headless = not render
    simulator.manual_control = False
    simulator.realtime = True
    simulator.realtime_factor = plan.runtime.realtime_factor
    simulator.out_of_road_done = True
    simulator.crash_vehicle_done = True
    simulator.crash_object_done = True
    config.planner.future_path_recovery_distance_m = RACE_FUTURE_PATH_RECOVERY_DISTANCE_M
    if plan.version >= RACE_LIMITS_VERSION:
        config.planner.crawl_out_transition_m = RACE_CRAWL_OUT_TRANSITION_M
    # Team code receives less of the scene only in a version 2 race; a version 1
    # race hands it the whole scene, as when its suites were published, and its
    # observation what the base configuration allows.
    if plan.version >= RACE_LIMITS_VERSION:
        config.vla = replace(
            config.vla,
            team_scene_fields=RACE_TEAM_SCENE_FIELDS,
            request_scene_fields=RACE_REQUEST_SCENE_FIELDS,
        )
    else:
        config.vla = replace(config.vla, team_scene_fields=TeamSceneFields())

    # A version 2 case starts in its stated lane, in the car with fixed forces;
    # a version 1 case lets MetaDrive draw both from the seed, as it always has.
    simulator.spawn_lane = None if scenario.start is None else scenario.start.lane
    simulator.vehicle_model = None if scenario.start is None else RACE_VEHICLE_MODEL
    # A version 2 race's lane change at speed takes a path that grows with speed; a
    # version 1 race changes lane on the fixed transition, as when its suites were
    # published, whatever the base configuration says.
    if plan.version >= RACE_LIMITS_VERSION:
        config.planner.lane_change_transition_m = RACE_LANE_CHANGE_TRANSITION_M
        config.planner.lane_change_transition_s = RACE_LANE_CHANGE_TRANSITION_S
        config.planner.abort_return_transition_s = RACE_ABORT_RETURN_TRANSITION_S
    else:
        config.planner.lane_change_transition_s = None
        config.planner.abort_return_transition_s = None

    if scenario.start is None:
        config.scenario = ScenarioSettings(
            stopped_vehicle_ahead_m=scenario.stopped_vehicle_ahead_m,
            arrival_distance_m=scenario.arrival_distance_m,
        )
    else:
        config.scenario = scenario.start.scenario_settings(
            stopped_vehicle_ahead_m=scenario.stopped_vehicle_ahead_m,
            arrival_distance_m=scenario.arrival_distance_m,
        )
    config.faults = ()
    config.command_validation = replace(
        config.command_validation,
        crawl_out_front_gap_m=RACE_CRAWL_OUT_FRONT_GAP_M,
    )
    config.event_log = EventLogSettings(
        enabled=True,
        path=str(Path(event_log_path).resolve()),
        scenario_id=scenario.scenario_id,
    )
    config.episode_recording = EpisodeRecordingSettings(
        enabled=True,
        path=str((Path(event_log_path).resolve().parent / "replay")),
    )
    check_open_settings(config, plan.open_settings)
    if plan.requests is not None:
        apply_request_limits(config, plan.requests)
    config.__post_init__()
    return config


def race_manifest_sha256(plan: RacePlan) -> str:
    record: dict[str, object] = {
        "suite_id": plan.suite_id,
        "visibility": plan.visibility,
        "runtime": plan.runtime,
        "scenarios": [_scenario_record(item) for item in plan.scenarios],
    }
    record.update(_plan_limits(plan))
    return _sha256({"version": plan.version, "plan": record})


def _plan_limits(plan: RacePlan) -> dict[str, object]:
    """A version 2 plan's limits; a version 1 plan has none, and hashes as before."""
    if plan.version < RACE_LIMITS_VERSION:
        return {}
    return {"limits": limits_record(plan.open_settings, plan.requests)}


def _scenario_record(scenario: RaceScenario) -> dict[str, object]:
    """A case as its hash sees it.

    A case without a finish line or a pinned map hashes exactly as it did before
    either existed, so published suites keep their hashes. A pinned map enters as its
    content, so moving or renaming its file changes nothing.
    """
    record: dict[str, object] = {
        "scenario_id": scenario.scenario_id,
        "seed": scenario.seed,
        "map": scenario.map,
        "traffic_density": scenario.traffic_density,
        "obstacle_probability": scenario.obstacle_probability,
        "horizon": scenario.horizon,
        "stopped_vehicle_ahead_m": scenario.stopped_vehicle_ahead_m,
    }
    record.update(_optional_world(scenario))
    # A benchmark changes no drive, so it enters the manifest hash only.
    if scenario.benchmark_time_s is not None:
        record["benchmark_time_s"] = scenario.benchmark_time_s
    return record


def _optional_world(scenario: RaceScenario) -> dict[str, object]:
    """The world fields a case sets only when it has them, so absent ones hash as before."""
    world: dict[str, object] = {}
    if scenario.pinned_map is not None:
        world["pinned_map"] = scenario.pinned_map.to_dict()
    if scenario.arrival_distance_m is not None:
        world["arrival_distance_m"] = scenario.arrival_distance_m
    if scenario.start is not None:
        world["start"] = scenario.start.record()
    return world


def race_environment_sha256(
    plan: RacePlan,
    scenario: RaceScenario,
    *,
    render: bool = False,
) -> str:
    if scenario not in plan.scenarios:
        raise ValueError("race scenario does not belong to plan")
    if not isinstance(render, bool):
        raise TypeError("render must be a boolean")
    return _sha256(
        {
            **_plan_limits(plan),
            **(
                {"race_settings": race_only_settings()}
                if plan.version >= RACE_LIMITS_VERSION
                else {}
            ),
            "runtime": plan.runtime,
            "world": {
                "map": scenario.map,
                "traffic_density": scenario.traffic_density,
                "random_traffic": False,
                "traffic_mode": "trigger",
                "obstacle_probability": scenario.obstacle_probability,
                "num_scenarios": 1,
                "seed": scenario.seed,
                "horizon": scenario.horizon,
                "headless": not render,
                "manual_control": False,
                "realtime": True,
                "out_of_road_done": True,
                "crash_vehicle_done": True,
                "crash_object_done": True,
                "stopped_vehicle_ahead_m": scenario.stopped_vehicle_ahead_m,
                **_optional_world(scenario),
            },
        }
    )


def _parse_scenario(value: object, version: int = RACE_MANIFEST_VERSION) -> RaceScenario:
    if not isinstance(value, dict):
        raise ValueError("race scenario must be a mapping")
    allowed = {
        "id",
        "seed",
        "map",
        "traffic_density",
        "obstacle_probability",
        "horizon",
        "stopped_vehicle_ahead_m",
        "arrival_distance_m",
        "map_file",
    }
    if version >= RACE_LIMITS_VERSION:
        allowed |= set(CASE_FIELDS)
    _reject_unknown(value, allowed, "race scenario")
    if ("map" in value) == ("map_file" in value):
        raise ValueError("race scenario must name exactly one of map and map_file")
    map_file = value.get("map_file")
    pinned_map = None
    if "map_file" in value:
        if not isinstance(map_file, str) or not map_file.strip():
            raise ValueError("race scenario map_file must not be empty")
        # Relative to the working directory, as every path in a config is.
        pinned_map = load_pinned_map(map_file)
    return RaceScenario(
        scenario_id=_required(value, "id", "race scenario"),
        seed=_required(value, "seed", "race scenario"),
        map=value.get("map"),
        traffic_density=_required(value, "traffic_density", "race scenario"),
        obstacle_probability=_required(
            value,
            "obstacle_probability",
            "race scenario",
        ),
        horizon=_required(value, "horizon", "race scenario"),
        stopped_vehicle_ahead_m=value.get("stopped_vehicle_ahead_m"),
        arrival_distance_m=value.get("arrival_distance_m"),
        map_file=map_file,
        pinned_map=pinned_map,
        start=parse_case_start(value, f"race scenario {value.get('id')}")
        if version >= RACE_LIMITS_VERSION
        else None,
        benchmark_time_s=value.get("benchmark_time_s"),
    )


def _sha256(value: object) -> str:
    primitive = to_json_value(value)
    encoded = json.dumps(
        primitive,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _required(value: Mapping[str, object], field: str, label: str) -> object:
    try:
        return value[field]
    except KeyError as exc:
        raise ValueError(f"{label} is missing field {field!r}") from exc


def _reject_unknown(
    value: Mapping[str, object],
    allowed: set[str],
    label: str,
) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{label} has unknown fields: {', '.join(unknown)}")


def _validate_id(value: object, label: str) -> None:
    if not isinstance(value, str) or _ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{label} must contain only letters, numbers, '.', '_', or '-'"
        )


def _positive_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _non_negative_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _positive_finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    )


def _unit_interval(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )
