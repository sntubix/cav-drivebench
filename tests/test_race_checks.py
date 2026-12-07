"""Checks a team runs on its race settings without a drive or a model.

``config --race`` prints what ``race`` drives, under the race manifest's limits, and
``race --case`` drives only the cases named. Neither changes anything for a run that
does not ask for it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from metadrive_starter.cli import main
from metadrive_starter.config import load_config
from metadrive_starter.race import (
    build_race_config,
    load_race_plan,
    race_allowlist,
    race_base_config,
    race_environment_sha256,
)
from metadrive_starter.submission import apply_submission_overlay

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RACE_V2 = PROJECT_ROOT / "configs/race-public-v2-provisional.yaml"
RACE_V1 = PROJECT_ROOT / "configs/race-public-v1.yaml"
LOCAL = PROJECT_ROOT / "configs/race/model-local.yaml"
RACE_SETTINGS = """controller:
  target_speed_mps: 12.0
command_validation:
  maximum_target_speed_mps: 12.0
planner:
  maximum_lateral_acceleration_mps2: 3.0
"""


def _team(tmp_path: Path, agent_yaml: str = RACE_SETTINGS) -> Path:
    team = tmp_path / "team"
    shutil.copytree(PROJECT_ROOT / "submission", team)
    (team / "agent.yaml").write_text(agent_yaml, encoding="utf-8")
    return team


def _config(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict | None, str]:
    status = main(["config", *argv])
    captured = capsys.readouterr()
    return status, (json.loads(captured.out) if status == 0 else None), captured.err


# --- config --race ----------------------------------------------------------------


def test_config_race_accepts_settings_raised_within_the_race_and_prints_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    team = _team(tmp_path)

    status, printed, _ = _config(
        capsys, "--race", str(RACE_V2), "--config", str(LOCAL), "--submission", str(team)
    )

    assert status == 0
    plan = load_race_plan(RACE_V2)
    expected = apply_submission_overlay(
        race_base_config(load_config(LOCAL), plan), team, allowlist=race_allowlist(plan)
    )
    assert printed == json.loads(json.dumps(expected.to_dict()))
    assert printed["controller"]["target_speed_mps"] == 12.0
    assert printed["planner"]["maximum_lateral_acceleration_mps2"] == 3.0
    # The race starts the request interval at its manifest's.
    assert printed["vla"]["minimum_interval_s"] == plan.requests.minimum_interval_s


def test_config_without_race_keeps_assignment_3s_limits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status, _, err = _config(capsys, "--config", str(LOCAL), "--submission", str(_team(tmp_path)))

    assert status == 1
    assert "controller.target_speed_mps may only be lowered" in err


def test_config_race_refuses_what_the_race_refuses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    team = _team(tmp_path, "planner:\n  maximum_lateral_acceleration_mps2: 7.0\n")

    status, _, err = _config(
        capsys, "--race", str(RACE_V2), "--config", str(LOCAL), "--submission", str(team)
    )

    assert status == 1
    assert "at most 6 (the race manifest's limit)" in err


def test_config_race_refuses_a_base_a_version_2_race_refuses(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["config", "--race", str(RACE_V2)])

    assert "a version 2 race drives the model" in capsys.readouterr().err


def test_config_race_case_prints_the_world_that_case_drives(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    team = _team(tmp_path)

    status, printed, _ = _config(
        capsys,
        "--race",
        str(RACE_V2),
        "--case",
        "two-stopped",
        "--config",
        str(LOCAL),
        "--submission",
        str(team),
    )

    assert status == 0
    plan = load_race_plan(RACE_V2)
    case = next(case for case in plan.scenarios if case.scenario_id == "two-stopped")
    team_config = apply_submission_overlay(
        race_base_config(load_config(LOCAL), plan), team, allowlist=race_allowlist(plan)
    )
    expected = build_race_config(
        team_config,
        plan,
        case,
        event_log_path=Path("tmp/race/two-stopped/events.jsonl"),
    )
    assert printed == json.loads(json.dumps(expected.to_dict()))
    assert printed["simulator"]["spawn_lane"] == case.start.lane
    assert [vehicle["vehicle_id"] for vehicle in printed["scenario"]["stopped_vehicles"]] == [
        "stopped-1",
        "stopped-2",
    ]
    assert printed["vla"]["team_scene_fields"]["objects"] is False


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--case", "empty"], "--case needs --race"),
        (["--race", str(RACE_V2), "--map", "S"], "drop --map"),
        (["--race", str(RACE_V2), "--unpaced", "--seed", "3"], "drop --realtime/--unpaced, --seed"),
        (["--race", str(RACE_V2), "--case", "nope"], "unknown race case id: nope"),
    ],
    ids=["case-without-race", "world-option", "pacing-and-seed", "unknown-case"],
)
def test_config_race_refuses_options_the_race_sets_itself(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["config", "--config", str(LOCAL), *argv])

    assert message in capsys.readouterr().err


def test_config_race_on_a_version_1_suite_applies_agent_yaml_as_its_race_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status, _, err = _config(
        capsys, "--race", str(RACE_V1), "--config", str(LOCAL), "--submission", str(_team(tmp_path))
    )

    # A version 1 race states no limits, so a raised cruise speed is refused there.
    assert status == 1
    assert "controller.target_speed_mps may only be lowered" in err


# --- race --case ------------------------------------------------------------------

FULL_REPORT_KEYS = {
    "suite_id",
    "visibility",
    "rendered",
    "manifest_sha256",
    "base_config_sha256",
    "output_dir",
    "runs",
    "aggregate",
    "successful",
}


def _race(capsys: pytest.CaptureFixture[str], output: Path, *argv: str) -> dict:
    # The shipped stubs drive: a student release has no reference to fall back on.
    team = output.parent / f"{output.name}-team"
    shutil.copytree(PROJECT_ROOT / "submission", team)
    status = main(
        [
            "race",
            "--config",
            str(LOCAL),
            "--submission",
            str(team),
            "--output-dir",
            str(output),
            "--dry-run",
            *argv,
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert status == 0, report
    return report


def test_race_case_drives_only_the_named_cases_in_manifest_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _race(
        capsys,
        tmp_path / "some",
        "--manifest",
        str(RACE_V2),
        "--case",
        "slow-ahead",
        "--case",
        "empty",
    )

    assert [run["scenario_id"] for run in report["runs"]] == ["empty", "slow-ahead"]
    assert report["partial"] is True
    assert report["cases_run"] == ["empty", "slow-ahead"]
    summary = json.loads((tmp_path / "some" / "summary.json").read_text())
    assert summary["partial"] is True and summary["cases_run"] == ["empty", "slow-ahead"]
    # Each case is built and hashed as in a run of every case.
    plan = load_race_plan(RACE_V2)
    hashes = {
        case.scenario_id: race_environment_sha256(plan, case) for case in plan.scenarios
    }
    assert {run["scenario_id"]: run["environment_sha256"] for run in report["runs"]} == {
        name: hashes[name] for name in ("empty", "slow-ahead")
    }


@pytest.mark.parametrize("manifest", [RACE_V1, RACE_V2], ids=["v1", "v2"])
def test_a_race_of_every_case_reports_as_before(
    manifest: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _race(capsys, tmp_path / "all", "--manifest", str(manifest))

    assert set(report) == FULL_REPORT_KEYS
    assert set(json.loads((tmp_path / "all" / "summary.json").read_text())) == FULL_REPORT_KEYS
    assert len(report["runs"]) == len(load_race_plan(manifest).scenarios)


def test_race_case_works_on_a_version_1_suite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = load_race_plan(RACE_V1).scenarios[0].scenario_id

    report = _race(capsys, tmp_path / "one", "--manifest", str(RACE_V1), "--case", first)

    assert report["cases_run"] == [first]


def test_race_refuses_an_unknown_case_before_writing_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "race",
                "--manifest",
                str(RACE_V2),
                "--config",
                str(LOCAL),
                "--case",
                "nope",
                "--output-dir",
                str(tmp_path / "race"),
                "--dry-run",
            ]
        )

    assert "unknown race case id: nope" in capsys.readouterr().err
    assert not (tmp_path / "race").exists()


SHORT_RACE = """version: 1
id: short-two
visibility: public
runtime:
  decision_repeat: 5
  physics_world_step_size: 0.02
  realtime_factor: 1.0
scenarios:
  - id: first
    seed: 77
    map: S
    traffic_density: 0.0
    obstacle_probability: 0.0
    horizon: 3
  - id: second
    seed: 78
    map: S
    traffic_density: 0.0
    obstacle_probability: 0.0
    horizon: 3
"""


@pytest.mark.parametrize("case_ids", [None, ["second"]], ids=["every-case", "one-case"])
def test_race_replay_says_when_the_race_it_replays_was_partial(
    tmp_path: Path, case_ids: list[str] | None
) -> None:
    from metadrive_starter.cli import _prepare_runs
    from metadrive_starter.config import config_from_dict
    from metadrive_starter.episode_replay import replay_race_output
    from metadrive_starter.race import run_race

    manifest = tmp_path / "race.yaml"
    manifest.write_text(SHORT_RACE, encoding="utf-8")
    output = tmp_path / "race"
    # The shipped controller drives, as in a student release.
    config, runner = _prepare_runs(config_from_dict({}), _team(tmp_path, "{}\n"))
    run_race(config, load_race_plan(manifest), output, runner=runner, case_ids=case_ids)

    replay = replay_race_output(output, trusted=True, render=False, paced=False).to_dict()

    assert replay["successful"] is True
    if case_ids is None:
        assert "partial" not in replay and "cases_run" not in replay
    else:
        assert replay["partial"] is True and replay["cases_run"] == ["second"]
        assert [item["scenario_id"] for item in replay["replays"]] == ["second"]
