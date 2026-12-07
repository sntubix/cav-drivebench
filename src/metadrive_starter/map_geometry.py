"""A road's geometry fingerprint: the same road gives the same text on every platform.

MetaDrive builds lane coordinates through each platform's own ``cos``, ``sin`` and
``atan2``, so macOS and Linux agree to about 1e-12 m but not to the last bit. The
fingerprint writes every metre to 1 mm, far above that noise and far below anything a
vehicle notices, and leaves out the stored angles, which can differ by 2 pi on the
same road. The full measurements are in issue 37's research,
``MAP_CROSS_PLATFORM_GEOMETRY_RESEARCH.md`` on ``research/cross-platform-geometry``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

METRE_DECIMALS = 3  # 1 mm


def geometry_fingerprint(road_network: Any) -> str:
    """SHA-256 over a MetaDrive road network's lanes, metres written to 1 mm.

    Each lane, roads in sorted order and lanes in index order, is its type, line
    types, width, length, and its centre-line points at 0, half its length, and its
    length. Three points fix a straight lane or an arc, and the type says which.
    """
    record = []
    graph = road_network.graph
    for start in sorted(graph):
        for end in sorted(graph[start]):
            for index, lane in enumerate(graph[start][end]):
                record.append({"road": [start, end, index], **_lane_record(lane)})
    text = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


def _lane_record(lane: Any) -> dict[str, Any]:
    length = float(lane.length)
    points = []
    for longitudinal in (0.0, length / 2.0, length):
        position = lane.position(longitudinal, 0.0)
        points.append([_metres(position[0]), _metres(position[1])])
    return {
        "type": type(lane).__name__,
        "lines": [str(line) for line in lane.line_types],
        "width": _metres(lane.width_at(0.0)),
        "length": _metres(length),
        "points": points,
    }


def _metres(value: float) -> str:
    text = format(float(value), f".{METRE_DECIMALS}f")
    # -0.000 and 0.000 are the same road.
    if text.startswith("-") and float(text) == 0.0:
        return text[1:]
    return text
