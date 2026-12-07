"""The race's open settings, its request limits, and its base configurations.

A version 2 race manifest states how far three settings may rise and the least time
between model requests, and caps the requests each case may make. Version 1 suites
stay exactly as they were.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from metadrive_starter.config import config_from_dict, load_config
from metadrive_starter.overlay import (
    ASSIGNMENT_1,
    ASSIGNMENT_2,
    ASSIGNMENT_3,
    ASSIGNMENT_4,
    RACE_RAISABLE,
    OverlayError,
    apply_overlay,
    assignment_4,
)
from metadrive_starter.race import (
    build_race_config,
    load_race_plan,
    race_allowlist,
    race_base_config,
    race_environment_sha256,
    race_manifest_sha256,
)
from metadrive_starter.race_limits import OpenSetting
from metadrive_starter.submission import SubmissionError, apply_submission_overlay

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE = PROJECT_ROOT / "tests/fixtures/race/race-v2-sample.yaml"
RACE_CONFIGS = (
    PROJECT_ROOT / "configs/race/model-local.yaml",
    PROJECT_ROOT / "configs/race/model-vertex.yaml",
)

SPEED = "controller.target_speed_mps"
CEILING = "command_validation.maximum_target_speed_mps"
CURVE = "planner.maximum_lateral_acceleration_mps2"
INTERVAL = "vla.minimum_interval_s"


def _race_base(**vla: object) -> object:
    """A base a version 2 race accepts: the safety floor on and the model driving."""
    return config_from_dict({"safety": {"enabled": True}, "vla": {"enabled": True, **vla}})


def _overlay(path: str, value: object) -> dict:
    section, *rest = path.split(".")
    nested: object = value
    for part in reversed(rest):
        nested = {part: nested}
    return {section: nested}


def _manifest(tmp_path: Path, limits: str, name: str = "race.yaml") -> Path:
    text = SAMPLE.read_text(encoding="utf-8")
    start = text.index("open_settings:")
    end = text.index("scenarios:")
    path = tmp_path / name
    path.write_text(text[:start] + limits + text[end:], encoding="utf-8")
    return path


_LIMITS = """open_settings:
  controller.target_speed_mps: {maximum: null}
  command_validation.maximum_target_speed_mps: {maximum: null}
  planner.maximum_lateral_acceleration_mps2: {maximum: 6.0}
requests:
  minimum_interval_s: 1.5
  maximum_per_case: 40
"""


# --- The allowlist ---------------------------------------------------------------


def test_outside_a_race_assignment_4_permits_exactly_what_assignment_3_does() -> None:
    assert ASSIGNMENT_4.keys == ASSIGNMENT_3.keys
    assert ASSIGNMENT_4.name == "assignment 4"
    with pytest.raises(OverlayError, match=rf"{re.escape(SPEED)} may only be lowered"):
        apply_overlay(config_from_dict({}), _overlay(SPEED, 12.0), ASSIGNMENT_4)


def test_assignments_1_to_3_are_unchanged_by_the_race() -> None:
    for allowlist in (ASSIGNMENT_1, ASSIGNMENT_2, ASSIGNMENT_3):
        assert all(key.limit_source is None for key in allowlist.keys)
    raised = assignment_4({SPEED: None, CEILING: None, CURVE: 6.0}, minimum_interval_s=1.5)
    for allowlist in (ASSIGNMENT_1, ASSIGNMENT_2, ASSIGNMENT_3):
        for path in RACE_RAISABLE:
            with pytest.raises(OverlayError):
                apply_overlay(config_from_dict({}), _overlay(path, 30.0), allowlist)
    assert {key.path for key in raised.keys} == {key.path for key in ASSIGNMENT_3.keys}


def test_only_the_three_race_settings_can_open_upward() -> None:
    assert set(RACE_RAISABLE) == {SPEED, CEILING, CURVE}
    with pytest.raises(ValueError, match="safety.caution_ttc_s"):
        assignment_4({"safety.caution_ttc_s": 1.0})


@pytest.mark.parametrize(
    "path",
    ["safety.caution_ttc_s", "safety.minimum_headway_s", "safety.service_brake",
     "safety.headway_speed_cap_mode", "vla.maximum_requests_per_run"],
)
def test_the_safety_settings_and_the_request_cap_stay_closed(tmp_path, path: str) -> None:
    plan = load_race_plan(SAMPLE)
    value = "enforce" if path.endswith("mode") else 1.0

    with pytest.raises(OverlayError, match=rf"{re.escape(path)} is not permitted in assignment 4"):
        apply_overlay(config_from_dict({}), _overlay(path, value), race_allowlist(plan))


# --- The sample manifest ---------------------------------------------------------


def test_a_speed_raised_inside_the_limit_is_accepted(tmp_path) -> None:
    plan = load_race_plan(SAMPLE)
    allowlist = race_allowlist(plan)

    faster = apply_overlay(
        _race_base(),
        {
            "controller": {"target_speed_mps": 16.67},
            "command_validation": {"maximum_target_speed_mps": 16.67},
            "planner": {"maximum_lateral_acceleration_mps2": 4.5},
        },
        allowlist,
    )

    assert faster.controller.target_speed_mps == 16.67
    assert faster.command_validation.maximum_target_speed_mps == 16.67
    assert faster.planner.maximum_lateral_acceleration_mps2 == 4.5
    slower = apply_overlay(config_from_dict({}), _overlay(SPEED, 5.0), allowlist)
    assert slower.controller.target_speed_mps == 5.0
    config = build_race_config(
        faster, plan, plan.scenarios[0], event_log_path=tmp_path / "e.jsonl"
    )
    assert config.controller.target_speed_mps == 16.67


@pytest.mark.parametrize(
    ("path", "value", "limit"),
    [(SPEED, 22.5, "22.22"), (CEILING, 23.0, "22.22"), (CURVE, 6.5, "6")],
)
def test_a_value_beyond_the_limit_is_refused_by_key_and_limit(
    path: str, value: float, limit: str
) -> None:
    plan = load_race_plan(SAMPLE)

    with pytest.raises(
        OverlayError,
        match=rf"{re.escape(path)} must be at most {re.escape(limit)} \(the race manifest's limit\)",
    ):
        apply_overlay(config_from_dict({}), _overlay(path, value), race_allowlist(plan))


def test_a_request_interval_below_the_manifests_is_refused() -> None:
    plan = load_race_plan(SAMPLE)
    allowlist = race_allowlist(plan)

    with pytest.raises(
        OverlayError,
        match=rf"{re.escape(INTERVAL)} must be at least 2 \(the race manifest's limit\)",
    ):
        apply_overlay(config_from_dict({}), _overlay(INTERVAL, 1.0), allowlist)
    slower = apply_overlay(config_from_dict({}), _overlay(INTERVAL, 3.0), allowlist)
    assert slower.vla.minimum_interval_s == 3.0


def test_the_request_limits_reach_every_case(tmp_path) -> None:
    plan = load_race_plan(SAMPLE)
    base = race_base_config(
        _race_base(minimum_interval_s=0.5, maximum_requests_per_run=500), plan
    )

    for scenario in plan.scenarios:
        config = build_race_config(
            base, plan, scenario, event_log_path=tmp_path / scenario.scenario_id / "e.jsonl"
        )
        assert config.vla.maximum_requests_per_run == 60
        assert config.vla.minimum_interval_s == 2.0
    slower = apply_overlay(base, _overlay(INTERVAL, 3.0), race_allowlist(plan))
    config = build_race_config(
        slower, plan, plan.scenarios[0], event_log_path=tmp_path / "s" / "e.jsonl"
    )
    assert config.vla.minimum_interval_s == 3.0
    assert config.vla.maximum_requests_per_run == 60


def test_a_race_config_beyond_a_limit_never_runs(tmp_path) -> None:
    plan = load_race_plan(SAMPLE)
    base = replace(
        _race_base(),
        planner=replace(_race_base().planner, maximum_lateral_acceleration_mps2=7.0),
    )

    with pytest.raises(ValueError, match=rf"{re.escape(CURVE)} is 7, above .*limit of 6"):
        build_race_config(base, plan, plan.scenarios[0], event_log_path=tmp_path / "e.jsonl")


def test_a_submission_overlay_is_checked_against_the_race_manifest(tmp_path) -> None:
    plan = load_race_plan(SAMPLE)
    submission = tmp_path / "submission"
    submission.mkdir()
    (submission / "agent.yaml").write_text(
        "planner:\n  maximum_lateral_acceleration_mps2: 6.5\n", encoding="utf-8"
    )

    with pytest.raises(SubmissionError, match=r"at most 6 \(the race manifest's limit\)"):
        apply_submission_overlay(
            config_from_dict({}), submission, allowlist=race_allowlist(plan)
        )


def test_a_version_1_suite_opens_nothing_and_limits_no_request() -> None:
    plan = load_race_plan(PROJECT_ROOT / "configs/race-public-v1.yaml")

    assert plan.version == 1
    assert plan.open_settings == ()
    assert plan.requests is None
    assert race_allowlist(plan).keys == ASSIGNMENT_3.keys


# --- Hashes ----------------------------------------------------------------------


def test_limits_enter_the_environment_and_manifest_hashes(tmp_path) -> None:
    first = load_race_plan(_manifest(tmp_path, _LIMITS, "a.yaml"))
    looser = load_race_plan(
        _manifest(tmp_path, _LIMITS.replace("maximum: 6.0", "maximum: 5.0"), "b.yaml")
    )
    slower = load_race_plan(
        _manifest(tmp_path, _LIMITS.replace("minimum_interval_s: 1.5", "minimum_interval_s: 2.5"), "c.yaml")
    )
    fewer = load_race_plan(
        _manifest(tmp_path, _LIMITS.replace("maximum_per_case: 40", "maximum_per_case: 30"), "d.yaml")
    )
    same = load_race_plan(_manifest(tmp_path, _LIMITS, "e.yaml"))

    def environment(plan):
        return race_environment_sha256(plan, plan.scenarios[0])

    assert environment(first) == environment(same)
    assert race_manifest_sha256(first) == race_manifest_sha256(same)
    for other in (looser, slower, fewer):
        assert environment(other) != environment(first)
        assert race_manifest_sha256(other) != race_manifest_sha256(first)


# --- The manifest's own checks ---------------------------------------------------


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        (_LIMITS.replace(f"  {CEILING}: {{maximum: null}}\n", ""), "pair"),
        (_LIMITS.replace(f"{CEILING}: {{maximum: null}}", f"{CEILING}: {{maximum: 20.0}}"), "pair"),
        (_LIMITS.replace(CURVE, "safety.service_brake"), "safety.service_brake"),
        (_LIMITS.replace("maximum: 6.0", "maximum: -1.0"), "maximum"),
        (_LIMITS.replace("maximum: 6.0", "maximum: .inf"), "maximum"),
        (_LIMITS.replace("{maximum: 6.0}", "{maximum: 6.0, minimum: 1.0}"), "minimum"),
        (_LIMITS.replace("minimum_interval_s: 1.5", "minimum_interval_s: 0"), "minimum_interval_s"),
        (_LIMITS.replace("maximum_per_case: 40", "maximum_per_case: 2.5"), "maximum_per_case"),
        (_LIMITS.replace("  maximum_per_case: 40\n", ""), "maximum_per_case"),
        (_LIMITS.split("requests:")[0], "requests"),
    ],
)
def test_a_version_2_manifest_states_sound_limits(tmp_path, limits: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_race_plan(_manifest(tmp_path, limits))


def test_version_1_cannot_carry_race_limits(tmp_path) -> None:
    path = _manifest(tmp_path, _LIMITS)
    path.write_text(path.read_text(encoding="utf-8").replace("version: 2", "version: 1"), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown fields"):
        load_race_plan(path)


# --- The race base configurations ------------------------------------------------


@pytest.mark.parametrize("path", RACE_CONFIGS, ids=lambda path: path.name)
def test_race_base_configs_drive_the_model_with_the_floor_on(tmp_path, path: Path) -> None:
    config = load_config(path)

    assert config.vla.enabled is True
    assert config.safety.enabled is True
    assert config.camera.enabled is True
    assert config.planner.lane_change_enabled is True
    assert config.vla.request_scene_fields.withheld == frozenset(
        {"objects", "traffic_controls", "lane_clearance"}
    )
    # The policy sends the model to the image for whether a lane beside is clear,
    # since the request never says.
    assert "observed_clear" not in config.vla.prompt_policy
    plan = load_race_plan(SAMPLE)
    raced = build_race_config(
        apply_overlay(config, _overlay(SPEED, 16.67), race_allowlist(plan)),
        plan,
        plan.scenarios[0],
        event_log_path=tmp_path / "e.jsonl",
    )
    assert raced.vla.maximum_requests_per_run == 60
    assert raced.vla.minimum_interval_s >= 2.0
    assert raced.safety.enabled is True


def test_race_base_configs_differ_only_in_the_backend() -> None:
    local, vertex = (load_config(path).to_dict() for path in RACE_CONFIGS)

    for name in local:
        if name != "vla":
            assert local[name] == vertex[name], name
    backend = {"provider", "http", "vertex", "request_timeout_s", "maximum_requests_per_run"}
    assert {
        key for key in local["vla"] if local["vla"][key] != vertex["vla"][key]
    } <= backend


def test_the_race_command_refuses_an_agent_yaml_beyond_the_manifest(tmp_path, capsys) -> None:
    from metadrive_starter.cli import main

    submission = tmp_path / "submission"
    submission.mkdir()
    (submission / "agent.yaml").write_text(
        "controller:\n  target_speed_mps: 25.0\n", encoding="utf-8"
    )
    output = tmp_path / "race"

    assert main(
        [
            "race",
            "--manifest",
            str(SAMPLE),
            "--config",
            str(RACE_CONFIGS[0]),
            "--submission",
            str(submission),
            "--output-dir",
            str(output),
            "--dry-run",
        ]
    ) == 1

    assert re.search(
        r"controller\.target_speed_mps must be at most 22\.22 \(the race manifest's limit\)",
        capsys.readouterr().err,
    )
    assert not output.exists()


# --- Review of 25 November: the floor, the interval, the version, duplicates -------


@pytest.mark.parametrize(
    ("section", "missing"),
    [("safety", "safety.enabled is false"), ("vla", "vla.enabled is false")],
)
def test_a_version_2_race_needs_the_floor_on_and_the_model_driving(
    tmp_path, section: str, missing: str
) -> None:
    plan = load_race_plan(SAMPLE)
    base = _race_base()
    base = replace(base, **{section: replace(getattr(base, section), enabled=False)})
    names = r".*configs/race/model-vertex\.yaml.*configs/race/model-local\.yaml"

    with pytest.raises(ValueError, match=re.escape(missing) + names):
        race_base_config(base, plan)
    with pytest.raises(ValueError, match=re.escape(missing) + names):
        build_race_config(base, plan, plan.scenarios[0], event_log_path=tmp_path / "e.jsonl")


def test_a_version_1_race_still_builds_on_the_default_config(tmp_path) -> None:
    plan = load_race_plan(PROJECT_ROOT / "configs/race-public-v1.yaml")
    base = load_config(PROJECT_ROOT / "configs/default.yaml")

    assert base.safety.enabled is False
    assert race_base_config(base, plan).to_dict() == base.to_dict()
    config = build_race_config(
        base, plan, plan.scenarios[0], event_log_path=tmp_path / "e.jsonl"
    )
    assert config.safety.enabled is False
    assert config.vla.minimum_interval_s == base.vla.minimum_interval_s


def test_the_race_command_refuses_a_version_2_race_on_the_default_config(
    tmp_path, capsys
) -> None:
    from metadrive_starter.cli import main

    output = tmp_path / "race"
    with pytest.raises(SystemExit):
        main(["race", "--manifest", str(SAMPLE), "--output-dir", str(output), "--dry-run"])

    error = capsys.readouterr().err
    assert "safety.enabled is false" in error
    assert "configs/race/model-vertex.yaml" in error
    assert not output.exists()


def _fast_requests(tmp_path: Path) -> object:
    return load_race_plan(
        _manifest(
            tmp_path,
            _LIMITS.replace("minimum_interval_s: 1.5", "minimum_interval_s: 0.2"),
            "fast.yaml",
        )
    )


def test_the_manifest_is_the_one_floor_for_the_request_interval(tmp_path) -> None:
    plan = _fast_requests(tmp_path)
    start = race_base_config(_race_base(minimum_interval_s=0.5), plan)
    allowlist = race_allowlist(plan)

    def raced(config, name):
        return build_race_config(
            config, plan, plan.scenarios[0], event_log_path=tmp_path / name / "e.jsonl"
        ).vla.minimum_interval_s

    assert start.vla.minimum_interval_s == 0.2
    assert raced(start, "base") == 0.2
    assert raced(apply_overlay(start, _overlay(INTERVAL, 0.3), allowlist), "team") == 0.3
    with pytest.raises(OverlayError, match=r"at least 0\.2 \(the race manifest's limit\)"):
        apply_overlay(start, _overlay(INTERVAL, 0.1), allowlist)
    slow_manifest = load_race_plan(SAMPLE)
    assert race_base_config(_race_base(minimum_interval_s=0.1), slow_manifest).vla.minimum_interval_s == 2.0


def test_the_race_command_starts_the_interval_at_the_manifests(tmp_path, monkeypatch) -> None:
    from metadrive_starter import cli

    plan_path = _manifest(
        tmp_path, _LIMITS.replace("minimum_interval_s: 1.5", "minimum_interval_s: 0.2")
    )
    submission = tmp_path / "submission"
    shutil.copytree(PROJECT_ROOT / "submission", submission)
    (submission / "agent.yaml").write_text("vla:\n  minimum_interval_s: 0.3\n", encoding="utf-8")
    seen = {}

    class _Report:
        successful = True

        def to_dict(self) -> dict:
            return {}

    def fake_run_race(config, plan, output_dir, **kwargs):
        seen["interval"] = config.vla.minimum_interval_s
        return _Report()

    monkeypatch.setattr(cli, "run_race", fake_run_race)
    assert load_config(RACE_CONFIGS[0]).vla.minimum_interval_s == 0.5
    assert cli.main(
        [
            "race",
            "--manifest",
            str(plan_path),
            "--config",
            str(RACE_CONFIGS[0]),
            "--submission",
            str(submission),
            "--output-dir",
            str(tmp_path / "race"),
            "--dry-run",
        ]
    ) == 0
    assert seen["interval"] == 0.3


PUBLIC_V1 = "configs/race-public-v1.yaml"
# race-public-v1's manifest hash on main, which both spellings of version 1 keep.
PUBLIC_V1_MANIFEST_SHA256 = "302884825036449d00568aebddf8ed3d3659ebc5f0d0bcdd0229b094baa5eea8"


def _respelled(tmp_path: Path, source: str, written: str) -> Path:
    text = (PROJECT_ROOT / source).read_text(encoding="utf-8")
    line = re.search(r"^version: \d+$", text, flags=re.MULTILINE).group(0)
    path = tmp_path / "race.yaml"
    path.write_text(text.replace(line, written, 1), encoding="utf-8")
    return path


@pytest.mark.parametrize("written", ["version: 1", "version: 1.0"])
def test_version_1_hashes_as_on_main_in_either_spelling(tmp_path, written: str) -> None:
    plan = load_race_plan(_respelled(tmp_path, PUBLIC_V1, written))

    assert plan.version == 1 and type(plan.version) is int
    assert race_manifest_sha256(plan) == PUBLIC_V1_MANIFEST_SHA256


def test_version_2_reads_2_0_as_2(tmp_path) -> None:
    plan = load_race_plan(_respelled(tmp_path, str(SAMPLE), "version: 2.0"))

    assert plan.version == 2 and type(plan.version) is int
    assert race_manifest_sha256(plan) == race_manifest_sha256(load_race_plan(SAMPLE))


@pytest.mark.parametrize(
    ("source", "written"),
    [
        (PUBLIC_V1, "version: true"),
        (PUBLIC_V1, 'version: "1"'),
        (PUBLIC_V1, "version: 1.5"),
        (PUBLIC_V1, "version: 3"),
        (str(SAMPLE), "version: 2.5"),
    ],
)
def test_a_manifest_version_must_be_a_whole_number(tmp_path, source: str, written: str) -> None:
    with pytest.raises(ValueError, match="race manifest version must be one of 1, 2"):
        load_race_plan(_respelled(tmp_path, source, written))


def test_a_race_plan_version_must_be_an_integer() -> None:
    plan = load_race_plan(PROJECT_ROOT / "configs/race-public-v1.yaml")

    for version in (1.0, True):
        with pytest.raises(ValueError, match="race manifest version must be one of 1, 2"):
            replace(plan, version=version)


def test_an_open_setting_is_stated_once() -> None:
    plan = load_race_plan(SAMPLE)

    with pytest.raises(ValueError, match=rf"{re.escape(CURVE)} more than once"):
        replace(plan, open_settings=(*plan.open_settings, OpenSetting(CURVE, 5.0)))


def test_a_version_2_manifest_refuses_a_repeated_key(tmp_path) -> None:
    repeated = _LIMITS.replace(
        f"  {CURVE}: {{maximum: 6.0}}\n",
        f"  {CURVE}: {{maximum: 2.0}}\n  {CURVE}: {{maximum: 6.0}}\n",
    )

    with pytest.raises(ValueError, match=rf"repeats the key '{re.escape(CURVE)}' on line \d+"):
        load_race_plan(_manifest(tmp_path, repeated))


def test_a_version_2_manifest_refuses_a_repeated_key_anywhere(tmp_path) -> None:
    path = tmp_path / "race.yaml"
    path.write_text(
        SAMPLE.read_text(encoding="utf-8").replace(
            "    horizon: 400\n", "    horizon: 400\n    horizon: 800\n", 1
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="repeats the key 'horizon'"):
        load_race_plan(path)


def test_a_version_1_manifest_still_loads_a_repeated_key_as_before(tmp_path) -> None:
    text = (PROJECT_ROOT / PUBLIC_V1).read_text(encoding="utf-8")
    path = tmp_path / "race.yaml"
    path.write_text(text.replace("id: ", "id: repeated-earlier\nid: ", 1), encoding="utf-8")

    plan = load_race_plan(path)
    assert plan.suite_id == load_race_plan(PROJECT_ROOT / PUBLIC_V1).suite_id


def test_a_direct_caller_applies_race_base_config_before_the_team_overlay(tmp_path) -> None:
    from metadrive_starter.race import run_race
    from metadrive_starter.simulation import RunSummary

    plan = _fast_requests(tmp_path)
    base = _race_base(minimum_interval_s=0.5)
    team = _overlay(INTERVAL, 0.3)
    allowlist = race_allowlist(plan)
    seen = []

    def runner(config, *, dry_run: bool):
        seen.append(config.vla.minimum_interval_s)
        return RunSummary(steps=1, total_reward=0.0, control_mode="autopilot")

    def race(config, name):
        seen.clear()
        run_race(config, plan, tmp_path / name, dry_run=True, runner=runner)
        return set(seen)

    # The order the CLI uses: race_base_config, then the team's agent.yaml.
    started = race_base_config(base, plan)
    assert race(apply_overlay(started, team, allowlist), "team") == {0.3}
    assert race(started, "no-team") == {0.2}
    # Without race_base_config the base's interval stands, and the team's 0.3 s
    # is refused as lower than the base's 0.5 s.
    assert race(base, "skipped") == {0.5}
    with pytest.raises(OverlayError, match=r"may only be raised from 0\.5"):
        apply_overlay(base, team, allowlist)
