"""The limits a version 2 race manifest states, and how a race case applies them.

A version 2 manifest may open three settings upward, each to an upper limit it
states (``overlay.RACE_RAISABLE``, ADR-0010), and must state its request limits:
the least time between model requests, which a team may only raise, and the most
requests one case may make. The limits live in the manifest, never in
``agent.yaml``, so every team races under the same ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

from metadrive_starter.config import AppConfig
from metadrive_starter.overlay import RACE_MANIFEST_LIMIT, RACE_RAISABLE

# The cruise speed and the model's speed ceiling open together, to one limit: the
# car drives at the lower of the two, so raising one alone changes nothing.
SPEED_PAIR = (
    "controller.target_speed_mps",
    "command_validation.maximum_target_speed_mps",
)


@dataclass(frozen=True)
class OpenSetting:
    path: str
    # None states no upper limit.
    maximum: float | None

    def __post_init__(self) -> None:
        if self.path not in RACE_RAISABLE:
            raise ValueError(
                f"race open_settings may not open {self.path}; only "
                f"{', '.join(RACE_RAISABLE)} can open"
            )
        if self.maximum is not None and not _positive_finite(self.maximum):
            raise ValueError(
                f"race open_settings {self.path} maximum must be finite and positive, "
                "or null for no upper limit"
            )


@dataclass(frozen=True)
class RequestLimits:
    # The least time between model requests; a team's agent.yaml may only raise it.
    minimum_interval_s: float
    # The most model requests one case may make.
    maximum_per_case: int

    def __post_init__(self) -> None:
        if not _positive_finite(self.minimum_interval_s):
            raise ValueError("race requests minimum_interval_s must be finite and positive")
        if (
            not isinstance(self.maximum_per_case, int)
            or isinstance(self.maximum_per_case, bool)
            or self.maximum_per_case <= 0
        ):
            raise ValueError("race requests maximum_per_case must be a positive integer")


def parse_open_settings(value: object) -> tuple[OpenSetting, ...]:
    if value is None:
        return ()
    if not isinstance(value, Mapping):
        raise ValueError("race open_settings must be a mapping of setting to its limit")
    settings = []
    for path, limit in value.items():
        if not isinstance(limit, Mapping):
            raise ValueError(f"race open_settings {path} must be a mapping with a maximum")
        unknown = sorted(set(limit) - {"maximum"})
        if unknown:
            raise ValueError(
                f"race open_settings {path} has unknown fields: {', '.join(unknown)}"
            )
        if "maximum" not in limit:
            raise ValueError(f"race open_settings {path} is missing field 'maximum'")
        settings.append(OpenSetting(path=str(path), maximum=limit["maximum"]))
    check_settings(settings)
    return tuple(sorted(settings, key=lambda setting: setting.path))


def check_settings(settings: tuple[OpenSetting, ...] | list[OpenSetting]) -> None:
    """Refuse a setting opened twice, and a speed setting opened without its pair."""
    seen: set[str] = set()
    for setting in settings:
        if setting.path in seen:
            raise ValueError(f"race open_settings opens {setting.path} more than once")
        seen.add(setting.path)
    check_speed_pair(settings)


def check_speed_pair(settings: tuple[OpenSetting, ...] | list[OpenSetting]) -> None:
    limits = {setting.path: setting.maximum for setting in settings}
    opened = [path for path in SPEED_PAIR if path in limits]
    if opened and (len(opened) != len(SPEED_PAIR) or len({limits[p] for p in SPEED_PAIR}) != 1):
        raise ValueError(
            f"race open_settings must open {' and '.join(SPEED_PAIR)} as a pair, "
            "with one maximum"
        )


def parse_request_limits(value: object) -> RequestLimits:
    if not isinstance(value, Mapping):
        raise ValueError(
            "race requests must be a mapping with minimum_interval_s and maximum_per_case"
        )
    unknown = sorted(set(value) - {"minimum_interval_s", "maximum_per_case"})
    if unknown:
        raise ValueError(f"race requests has unknown fields: {', '.join(unknown)}")
    for name in ("minimum_interval_s", "maximum_per_case"):
        if name not in value:
            raise ValueError(f"race requests is missing field {name!r}")
    return RequestLimits(
        minimum_interval_s=value["minimum_interval_s"],
        maximum_per_case=value["maximum_per_case"],
    )


def check_open_settings(config: AppConfig, settings: tuple[OpenSetting, ...]) -> None:
    """Refuse a race configuration that sets an opened setting above its limit."""
    for setting in settings:
        if setting.maximum is None:
            continue
        value = _lookup(config, setting.path)
        if value > setting.maximum:
            raise ValueError(
                f"{setting.path} is {value:g}, above {RACE_MANIFEST_LIMIT} of "
                f"{setting.maximum:g}"
            )


def start_request_interval(config: AppConfig, limits: RequestLimits) -> None:
    """Start ``config``'s request interval at the manifest's least interval, in place.

    The manifest is the one floor for the interval, whatever the base configuration
    says; a team's ``agent.yaml``, applied after this, may only raise it.
    """
    config.vla = replace(config.vla, minimum_interval_s=limits.minimum_interval_s)


def apply_request_limits(config: AppConfig, limits: RequestLimits) -> None:
    """Hold ``config`` to the manifest's request limits, in place.

    Every case gets the manifest's request cap. The interval never falls below the
    manifest's: ``start_request_interval`` starts it there, the overlay only raises
    it, and this refuses nothing but raises a faster one to the manifest's.
    """
    config.vla = replace(
        config.vla,
        minimum_interval_s=max(float(config.vla.minimum_interval_s), limits.minimum_interval_s),
        maximum_requests_per_run=limits.maximum_per_case,
    )


def limits_record(
    settings: tuple[OpenSetting, ...],
    limits: RequestLimits | None,
) -> dict[str, Any]:
    """The limits as the hashes see them."""
    return {
        "open_settings": {setting.path: setting.maximum for setting in settings},
        "requests": None
        if limits is None
        else {
            "minimum_interval_s": limits.minimum_interval_s,
            "maximum_per_case": limits.maximum_per_case,
        },
    }


def _lookup(config: AppConfig, path: str) -> Any:
    value: Any = config
    for part in path.split("."):
        value = getattr(value, part)
    return value


def _positive_finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    )
