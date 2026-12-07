"""Pinned maps: a road fixed in a small JSON file of MetaDrive block parameters.

A block string such as ``XTOC`` draws every block's parameters from the seed, so the
road moves with the seed. A pinned map names each block's parameters, and MetaDrive
builds it through its ``pg_map_file`` method, so the seed then moves only the world on
the road: traffic, obstacles, the ego's spawn lane and its engine and brake forces.

MetaDrive builds such a file without complaint in cases that silently undo the pin, so
this loader refuses them (issue 35's research, ``MAP_GEOMETRY_PINNING_RESEARCH.md`` on
``research/geometry-pinning``):

- it skips the first entry, whatever it holds, and builds the first block from the
  lane layout; the first entry must therefore be exactly the first block, ``I``;
- it refills a missing parameter from the seed; every block must name exactly its
  block type's parameters;
- it accepts values outside its own sampling ranges, and never checks that roads do
  not overlap; every parameter must lie within MetaDrive's range, so a pinned map is
  one MetaDrive's generator could itself have drawn. Generate a map from a block
  string and save it, rather than writing one by hand: overlap is still unchecked.

The file is plain JSON, read with ``json`` and nothing else: never a pickle, which is
what MetaDrive's own ``dump_all_maps`` writes. Beside ``block_sequence`` and
``map_config`` it may hold a ``source`` record of how it was made; whatever that record
says is checked, and a recorded fingerprint is checked against the road MetaDrive
builds, before a run drives it.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from metadrive_starter.map_geometry import geometry_fingerprint

FIRST_BLOCK_ID = "I"
_ID = "id"
_SOCKET = "pre_block_socket_index"
_LAYOUT_KEYS = ("lane_width", "lane_num", "exit_length", "start_position")

# MetaDrive's own lane-layout limits: 6 lanes never finishes building, and its own
# randomisation keeps lane widths within 3.0 to 4.5 m (issue 36's research).
MINIMUM_LANES = 1
MAXIMUM_LANES = 5
MINIMUM_LANE_WIDTH_M = 3.0
MAXIMUM_LANE_WIDTH_M = 4.5
# The first block is a 10 m spawn road plus the rest of the exit length.
MINIMUM_EXIT_LENGTH_M = 10.0


class PinnedMapError(ValueError):
    """A pinned map file MetaDrive would build differently from what it says."""


@dataclass(frozen=True)
class ParameterBounds:
    minimum: float
    maximum: float
    integer: bool = False


def _box(minimum: float, maximum: float) -> ParameterBounds:
    return ParameterBounds(float(minimum), float(maximum))


def _choice(minimum: int, maximum: int) -> ParameterBounds:
    return ParameterBounds(float(minimum), float(maximum), integer=True)


# Each supported block type's exact parameters and MetaDrive 0.4.3's sampling ranges
# (metadrive/component/pg_space.py, BlockParameterSpace). A test checks this table
# against MetaDrive itself, so an upgrade that moves a range fails loudly.
PINNED_BLOCK_PARAMETERS: Mapping[str, Mapping[str, ParameterBounds]] = MappingProxyType(
    {
        "S": MappingProxyType({"length": _box(40, 80)}),
        "C": MappingProxyType(
            {
                "length": _box(40, 80),
                "radius": _box(25, 60),
                "angle": _box(45, 135),
                "dir": _choice(0, 1),
            }
        ),
        "X": MappingProxyType(
            {
                "radius": _box(10, 10),
                "change_lane_num": _choice(0, 1),
                "decrease_increase": _choice(0, 1),
            }
        ),
        "T": MappingProxyType(
            {
                "radius": _box(10, 10),
                "t_type": _choice(0, 2),
                "change_lane_num": _choice(0, 1),
                "decrease_increase": _choice(0, 1),
            }
        ),
        "O": MappingProxyType(
            {
                "exit_radius": _box(5, 15),
                "inner_radius": _box(15, 45),
                "angle": _box(60, 60),
            }
        ),
        "r": MappingProxyType({"length": _box(20, 40), "extension_length": _box(20, 40)}),
        "R": MappingProxyType({"length": _box(20, 40), "extension_length": _box(20, 40)}),
    }
)

# How many sockets, the places a next block can attach, each block type has. A
# T-junction is the exception, in socket_names.
_SOCKET_COUNTS = MappingProxyType(
    {FIRST_BLOCK_ID: 1, "S": 1, "C": 1, "X": 3, "O": 3, "r": 1, "R": 1}
)
# A four-way junction's sockets, of which a T-junction keeps all but one.
_JUNCTION_SOCKETS = 3

# What a pin may record about how it was made. Each value is checked where it can be:
# against the road's own blocks and lane layout, or, for the fingerprint, against the
# road MetaDrive builds (PinnedMap.check_geometry).
_SOURCE_KEYS = ("blocks", "seed", "lanes", "width", "fingerprint", "metadrive")
_FINGERPRINT = re.compile(r"sha256:[0-9a-f]{64}")


@dataclass(frozen=True)
class PinnedBlock:
    block_id: str
    pre_block_socket_index: str | None
    # (name, value) in name order; continuous values are floats, choices ints.
    parameters: tuple[tuple[str, float | int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = dict(self.parameters)
        value[_ID] = self.block_id
        value[_SOCKET] = self.pre_block_socket_index
        return value


@dataclass(frozen=True)
class PinnedMap:
    # Every block MetaDrive builds, the first block ``I`` included.
    blocks: tuple[PinnedBlock, ...]
    lane_width: float
    lane_num: int
    exit_length: float
    start_position: tuple[float, float]
    # The file's optional ``source`` record, as (key, value) in key order.
    source_items: tuple[tuple[str, Any], ...] | None = None

    @property
    def block_string(self) -> str:
        """The block letters after the first block, as a generated map would name them."""
        return "".join(block.block_id for block in self.blocks[1:])

    @property
    def changes_lane_count(self) -> bool:
        """Whether a junction gives some of its exits another lane count.

        Only X and T blocks can, by ``change_lane_num``; with it 0 at every one, every
        road keeps ``lane_num``. Which exits differ depends on how MetaDrive builds
        each junction, so this says only whether any can.
        """
        return any(dict(block.parameters).get("change_lane_num", 0) != 0 for block in self.blocks)

    @property
    def source(self) -> dict[str, Any] | None:
        """How the pin says it was made, or None when it does not say."""
        return None if self.source_items is None else dict(self.source_items)

    def to_dict(self) -> dict[str, Any]:
        """The file's own shape, canonical: what hashes and recorded configs carry."""
        value: dict[str, Any] = {
            "block_sequence": [block.to_dict() for block in self.blocks],
            "map_config": {
                "lane_width": self.lane_width,
                "lane_num": self.lane_num,
                "exit_length": self.exit_length,
                "start_position": list(self.start_position),
            },
        }
        if self.source_items is not None:
            value["source"] = dict(self.source_items)
        return value

    def check_geometry(self, road_network: Any) -> None:
        """Refuse a built road that differs from the fingerprint the pin recorded."""
        source = self.source or {}
        expected = source.get("fingerprint")
        if expected is None:
            return
        built = geometry_fingerprint(road_network)
        if built != expected:
            raise PinnedMapError(
                f"pinned map {self.block_string} built a road with fingerprint {built}, "
                f"not the {expected} its source records"
            )

    def metadrive_map_config(self) -> dict[str, Any]:
        """MetaDrive's ``map_config`` for this road; a fresh copy every call."""
        content = self.to_dict()
        return {
            "type": "pg_map_file",
            "config": content["block_sequence"],
            **content["map_config"],
        }


def load_pinned_map(path: Path | str) -> PinnedMap:
    source = Path(path)
    if source.suffix != ".json":
        raise PinnedMapError(f"pinned map {source} must be a .json file")
    try:
        text = source.read_bytes().decode("utf-8")
    except FileNotFoundError as exc:
        raise PinnedMapError(f"pinned map {source} does not exist") from exc
    except UnicodeDecodeError as exc:
        raise PinnedMapError(f"pinned map {source} is not UTF-8 JSON") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_refuse_duplicate_keys,
            parse_constant=_refuse_constant,
        )
    except json.JSONDecodeError as exc:
        raise PinnedMapError(f"pinned map {source} is not JSON: {exc}") from exc
    except PinnedMapError as exc:
        raise PinnedMapError(f"pinned map {source}: {exc}") from exc
    try:
        return pinned_map_from_dict(value)
    except PinnedMapError as exc:
        raise PinnedMapError(f"pinned map {source}: {exc}") from exc


def pinned_map_from_dict(value: object) -> PinnedMap:
    """Validate a pinned map's content, as read from its file or a recorded config."""
    if not isinstance(value, Mapping):
        raise PinnedMapError("a pinned map must be a mapping")
    _reject_unknown(value, {"block_sequence", "map_config", "source"}, "a pinned map")
    sequence = _required(value, "block_sequence", "a pinned map")
    if not isinstance(sequence, list) or len(sequence) < 2:
        raise PinnedMapError(
            "block_sequence must be a list of the first block and at least one block after it"
        )
    blocks = [_first_block(sequence[0])]
    for index, entry in enumerate(sequence[1:], start=1):
        blocks.append(_block(entry, index, blocks[-1], index - 1))
    layout = _required(value, "map_config", "a pinned map")
    if not isinstance(layout, Mapping):
        raise PinnedMapError("map_config must be a mapping")
    _reject_unknown(layout, set(_LAYOUT_KEYS), "map_config")
    for key in _LAYOUT_KEYS:
        _required(layout, key, "map_config")
    pinned = PinnedMap(
        blocks=tuple(blocks),
        lane_width=_lane_width(layout["lane_width"]),
        lane_num=_lane_num(layout["lane_num"]),
        exit_length=_exit_length(layout["exit_length"]),
        start_position=_start_position(layout["start_position"]),
    )
    if "source" not in value:
        return pinned
    return PinnedMap(
        blocks=pinned.blocks,
        lane_width=pinned.lane_width,
        lane_num=pinned.lane_num,
        exit_length=pinned.exit_length,
        start_position=pinned.start_position,
        source_items=_source(value["source"], pinned),
    )


def socket_names(index: int, block: PinnedBlock) -> tuple[str, ...]:
    """The sockets MetaDrive gives the block at ``index``: where the next block attaches.

    A T-junction is a four-way junction with one arm removed, and keeps the junction's
    socket names less the one its ``t_type`` removes: a T-junction of type 0 has
    sockets 1 and 2.
    """
    name = f"{index}{block.block_id}"
    if block.block_id == "T":
        removed = dict(block.parameters)["t_type"]
        numbers: tuple[int, ...] = tuple(
            number for number in range(_JUNCTION_SOCKETS) if number != removed
        )
    else:
        numbers = tuple(range(_SOCKET_COUNTS[block.block_id]))
    return tuple(f"{name}-socket{number}" for number in numbers)


def _first_block(entry: object) -> PinnedBlock:
    if not isinstance(entry, Mapping) or dict(entry) != {
        _ID: FIRST_BLOCK_ID,
        _SOCKET: None,
    }:
        raise PinnedMapError(
            "the first block must be exactly "
            '{"id": "I", "pre_block_socket_index": null}: MetaDrive skips the first '
            "entry and builds the first block from map_config"
        )
    return PinnedBlock(FIRST_BLOCK_ID, None)


def _block(entry: object, index: int, previous: PinnedBlock, previous_index: int) -> PinnedBlock:
    label = f"block {index}"
    if not isinstance(entry, Mapping):
        raise PinnedMapError(f"{label} must be a mapping")
    block_id = _required(entry, _ID, label)
    if block_id not in PINNED_BLOCK_PARAMETERS:
        raise PinnedMapError(
            f"{label} has block id {block_id!r}; supported: "
            + ", ".join(sorted(PINNED_BLOCK_PARAMETERS))
        )
    label = f"block {index} ({block_id})"
    socket = _required(entry, _SOCKET, label)
    sockets = socket_names(previous_index, previous)
    if not isinstance(socket, str) or socket not in sockets:
        raise PinnedMapError(
            f"{label} pre_block_socket_index {socket!r} must name a socket of the block "
            f"before it: one of {', '.join(sockets)}"
        )
    expected = PINNED_BLOCK_PARAMETERS[block_id]
    given = {key: item for key, item in entry.items() if key not in {_ID, _SOCKET}}
    missing = sorted(set(expected) - set(given))
    if missing:
        raise PinnedMapError(
            f"{label} is missing {', '.join(missing)}: MetaDrive would draw "
            "it from the seed"
        )
    unknown = sorted(set(given) - set(expected))
    if unknown:
        raise PinnedMapError(f"{label} has unknown parameters: {', '.join(unknown)}")
    parameters = tuple(
        (name, _parameter(given[name], bounds, f"{label} {name}"))
        for name, bounds in sorted(expected.items())
    )
    return PinnedBlock(block_id, socket, parameters)


def _source(value: object, pinned: PinnedMap) -> tuple[tuple[str, Any], ...]:
    if not isinstance(value, Mapping):
        raise PinnedMapError("source must be a mapping")
    _reject_unknown(value, set(_SOURCE_KEYS), "source")
    checks = {
        "blocks": (pinned.block_string, "the pinned blocks' letters"),
        "lanes": (pinned.lane_num, "map_config lane_num"),
        "width": (pinned.lane_width, "map_config lane_width"),
    }
    for key, (actual, what) in checks.items():
        if key in value and (
            isinstance(value[key], bool) or value[key] != actual
        ):
            raise PinnedMapError(f"source {key} {value[key]!r} is not {what}, {actual!r}")
    if "seed" in value and (
        not isinstance(value["seed"], int)
        or isinstance(value["seed"], bool)
        or value["seed"] < 0
    ):
        raise PinnedMapError("source seed must be a non-negative integer")
    if "fingerprint" in value and (
        not isinstance(value["fingerprint"], str)
        or _FINGERPRINT.fullmatch(value["fingerprint"]) is None
    ):
        raise PinnedMapError("source fingerprint must be 'sha256:' and 64 hex digits")
    if "metadrive" in value and (
        not isinstance(value["metadrive"], str) or not value["metadrive"].strip()
    ):
        raise PinnedMapError("source metadrive must name a MetaDrive version")
    return tuple(sorted(value.items()))


def _parameter(value: object, bounds: ParameterBounds, label: str) -> float | int:
    if bounds.integer:
        if not isinstance(value, int) or isinstance(value, bool):
            raise PinnedMapError(f"{label} must be an integer")
        number: float | int = value
    else:
        if not _finite_number(value):
            raise PinnedMapError(f"{label} must be a finite number")
        number = float(value)  # type: ignore[arg-type]
    if not bounds.minimum <= number <= bounds.maximum:
        raise PinnedMapError(
            f"{label} is {number}, outside MetaDrive's range "
            f"{_number(bounds.minimum)} to {_number(bounds.maximum)}"
        )
    return number


def _lane_num(value: object) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not MINIMUM_LANES <= value <= MAXIMUM_LANES
    ):
        raise PinnedMapError(
            f"map_config lane_num must be an integer from {MINIMUM_LANES} to {MAXIMUM_LANES}"
        )
    return value


def _lane_width(value: object) -> float:
    if not _finite_number(value) or not (
        MINIMUM_LANE_WIDTH_M <= float(value) <= MAXIMUM_LANE_WIDTH_M  # type: ignore[arg-type]
    ):
        raise PinnedMapError(
            f"map_config lane_width must be from {MINIMUM_LANE_WIDTH_M} to "
            f"{MAXIMUM_LANE_WIDTH_M} m"
        )
    return float(value)  # type: ignore[arg-type]


def _exit_length(value: object) -> float:
    if not _finite_number(value) or float(value) < MINIMUM_EXIT_LENGTH_M:  # type: ignore[arg-type]
        raise PinnedMapError(
            f"map_config exit_length must be finite and at least {MINIMUM_EXIT_LENGTH_M} m"
        )
    return float(value)  # type: ignore[arg-type]


def _start_position(value: object) -> tuple[float, float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(_finite_number(item) for item in value)
    ):
        raise PinnedMapError("map_config start_position must be two finite numbers")
    return (float(value[0]), float(value[1]))


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _number(value: float) -> str:
    return str(int(value)) if value.is_integer() else str(value)


def _required(value: Mapping[str, object], key: str, label: str) -> Any:
    if key not in value:
        raise PinnedMapError(f"{label} is missing {key}")
    return value[key]


def _reject_unknown(value: Mapping[str, object], allowed: set[str], label: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise PinnedMapError(f"{label} has unknown fields: {', '.join(unknown)}")


def _refuse_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, item in pairs:
        if key in result:
            raise PinnedMapError(f"duplicate key {key!r}")
        result[key] = item
    return result


def _refuse_constant(name: str) -> object:
    raise PinnedMapError(f"{name} is not a number a pinned map may hold")
