"""What a version 2 race case states beyond a version 1 case.

A version 2 case starts every drive the same way: in the lane it states, in a car
whose engine and brake forces are fixed (MetaDrive's ``static_default``), where a
version 1 case lets MetaDrive draw both from the seed. It may also place what a
configuration's ``scenario`` already can: stopped vehicles, vehicles that keep a
set speed, and cones and barriers, each by route distance from the start and by
lane relative to the start lane. An optional benchmark time records how long a
reference drive took, as ``par_steps`` does for Assignment 1's gates.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

from metadrive_starter.config import (
    MovingVehicleSettings,
    ScenarioObjectSettings,
    ScenarioSettings,
    StoppedVehicleSettings,
)

# The car every version 2 case drives: MetaDrive's default car with fixed forces.
RACE_VEHICLE_MODEL = "static_default"

CASE_FIELDS = ("start_lane", "stopped_vehicles", "moving_vehicles", "objects", "benchmark_time_s")

_PLACEMENTS = (
    ("stopped_vehicles", StoppedVehicleSettings),
    ("moving_vehicles", MovingVehicleSettings),
    ("objects", ScenarioObjectSettings),
)


@dataclass(frozen=True)
class CaseStart:
    """A version 2 case's start lane and what it places along the route."""

    lane: int
    stopped_vehicles: tuple[StoppedVehicleSettings, ...] = ()
    moving_vehicles: tuple[MovingVehicleSettings, ...] = ()
    objects: tuple[ScenarioObjectSettings, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.lane, bool) or not isinstance(self.lane, int) or self.lane < 0:
            raise ValueError("race scenario start_lane must be a non-negative integer")
        # The scenario settings check every placement's types, and that ids are unique
        # within vehicles and within objects.
        self.scenario_settings()
        # A run names every placed actor scenario-<id>, and the replay keys each spawn
        # by that name, so an id may not repeat across kinds either.
        seen: set[str] = set()
        for item in self.placements():
            name = _placement_id(item)
            if name in seen:
                raise ValueError(
                    f"race scenario placement id {name!r} is used twice; ids must be "
                    "unique across stopped_vehicles, moving_vehicles and objects"
                )
            seen.add(name)

    def scenario_settings(self, **others: Any) -> ScenarioSettings:
        return ScenarioSettings(
            stopped_vehicles=self.stopped_vehicles,
            moving_vehicles=self.moving_vehicles,
            objects=self.objects,
            **others,
        )

    def placements(self) -> tuple[Any, ...]:
        return (*self.stopped_vehicles, *self.moving_vehicles, *self.objects)

    def check_lanes(self, lane_num: int, label: str, *, lane_count_changes: bool = False) -> None:
        """Refuse a start lane or a placement lane the road does not have.

        ``lane_num`` is the first road's lane count. On a road that keeps it the whole
        way, that is every placement's road too. On one whose junctions change it
        (``lane_count_changes``), the count where a placement stands depends on the
        built road, so a case on such a road may place nothing.
        """
        if self.lane >= lane_num:
            raise ValueError(
                f"{label} start_lane {self.lane} is not on a road of {lane_num} lanes"
            )
        if lane_count_changes and self.placements():
            raise ValueError(
                f"{label} places vehicles or objects on a pinned road whose junctions "
                "change its lane count; a placement's lane can be checked only on a "
                "road that keeps its lane count"
            )
        for item in self.placements():
            lane = self.lane + item.lane_offset
            if not 0 <= lane < lane_num:
                name = _placement_id(item)
                raise ValueError(
                    f"{label} places {name} in lane {lane} (start lane {self.lane}, "
                    f"lane_offset {item.lane_offset}), not on a road of {lane_num} lanes"
                )

    def record(self) -> dict[str, Any]:
        """The start as the hashes see it; placements enter only when a case has them."""
        value: dict[str, Any] = {"lane": self.lane, "vehicle_model": RACE_VEHICLE_MODEL}
        for name, _ in _PLACEMENTS:
            items = getattr(self, name)
            if items:
                value[name] = [asdict(item) for item in items]
        return value


def _placement_id(item: Any) -> str:
    return item.object_id if isinstance(item, ScenarioObjectSettings) else item.vehicle_id


def parse_case_start(value: Mapping[str, Any], label: str) -> CaseStart:
    if "start_lane" not in value:
        raise ValueError(f"{label} must state start_lane in a version 2 manifest")
    placed: dict[str, tuple[Any, ...]] = {}
    for name, kind in _PLACEMENTS:
        raw = value.get(name, [])
        if not isinstance(raw, list) or any(not isinstance(item, Mapping) for item in raw):
            raise ValueError(f"{label} {name} must be a list of mappings")
        allowed = {field.name for field in fields(kind)}
        items = []
        for item in raw:
            unknown = sorted(set(item) - allowed)
            if unknown:
                raise ValueError(f"{label} {name} entry has unknown fields: {', '.join(unknown)}")
            try:
                items.append(kind(**item))
            except TypeError as exc:
                raise ValueError(f"{label} {name} entry is incomplete: {exc}") from exc
        placed[name] = tuple(items)
    return CaseStart(lane=value["start_lane"], **placed)


def check_benchmark_time(value: object, label: str) -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{label} benchmark_time_s must be finite and positive")
