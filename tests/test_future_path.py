import pytest

from metadrive_starter.planning import PolylineFuturePath


def test_projects_an_object_around_a_corner_by_path_distance() -> None:
    path = PolylineFuturePath([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)])

    projection = path.project((0.0, 0.0), (10.0, 8.0), max_distance_m=25.0)

    assert projection is not None
    assert projection.distance_along_path_m == pytest.approx(18.0)
    assert projection.cross_track_m == pytest.approx(0.0)
    assert projection.tangent_world == pytest.approx((0.0, 1.0))
    assert projection.ego_tangent_world == pytest.approx((1.0, 0.0))


def test_rejects_an_object_behind_the_ego() -> None:
    path = PolylineFuturePath([(0.0, 0.0), (10.0, 0.0)])

    assert path.project((5.0, 0.0), (2.0, 0.0), max_distance_m=20.0) is None


def test_respects_prediction_distance_along_the_route() -> None:
    path = PolylineFuturePath([(0.0, 0.0), (20.0, 0.0)])

    assert path.project((0.0, 0.0), (18.0, 0.0), max_distance_m=15.0) is None


def test_progress_never_jumps_back_to_an_earlier_segment() -> None:
    path = PolylineFuturePath([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])

    path.project((10.0, 8.0), (5.0, 10.0), max_distance_m=20.0)
    projection = path.project((10.0, 7.0), (5.0, 10.0), max_distance_m=20.0)

    assert projection is not None
    assert projection.distance_along_path_m == pytest.approx(7.0)


def _sampled(
    corners: list[tuple[float, float]],
    spacing_m: float = 2.0,
) -> list[tuple[float, float]]:
    """Sample a corner-to-corner route every few metres, as navigation_waypoints does."""
    points = [corners[0]]
    for start, end in zip(corners[:-1], corners[1:]):
        length = ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5
        steps = max(1, round(length / spacing_m))
        for step in range(1, steps + 1):
            fraction = step / steps
            points.append(
                (
                    start[0] + (end[0] - start[0]) * fraction,
                    start[1] + (end[1] - start[1]) * fraction,
                )
            )
    return points


# Nothing was in range for 900 m, so nothing asked the tracker where the ego is.
# The stopped car is 30 m ahead along the route, just past a bend.
_LONG_ROUTE = [(0.0, 0.0), (920.0, 0.0), (920.0, 200.0)]
_EGO_FAR_ALONG = (900.0, 0.4)
_CAR_PAST_THE_BEND = (920.0, 10.0)


def test_without_a_recovery_distance_a_lost_ego_stays_lost() -> None:
    # The tracker as Assignments 1 to 3 are measured: its window is the only search.
    path = PolylineFuturePath(_sampled(_LONG_ROUTE))

    assert path.project(_EGO_FAR_ALONG, _CAR_PAST_THE_BEND, max_distance_m=50.0) is None
    assert path.project(_EGO_FAR_ALONG, _CAR_PAST_THE_BEND, max_distance_m=50.0) is None


def test_first_projection_far_along_a_long_route_follows_the_ego() -> None:
    path = PolylineFuturePath(_sampled(_LONG_ROUTE), recovery_distance_m=5.0)

    projection = path.project(_EGO_FAR_ALONG, _CAR_PAST_THE_BEND, max_distance_m=50.0)

    assert projection is not None
    assert projection.distance_along_path_m == pytest.approx(30.0)
    assert projection.cross_track_m == pytest.approx(0.0)
    assert projection.tangent_world == pytest.approx((0.0, 1.0))
    assert projection.ego_tangent_world == pytest.approx((1.0, 0.0))


def test_keeps_the_ego_on_its_own_pass_where_the_route_comes_back_close_by() -> None:
    # The route loops round and later runs 3 m beside where the ego is now.
    path = PolylineFuturePath(
        _sampled(
            [(0.0, 0.0), (60.0, 0.0), (60.0, 60.0), (-20.0, 60.0), (-20.0, 3.0), (60.0, 3.0)]
        ),
        recovery_distance_m=5.0,
    )

    projection = path.project((10.0, 0.5), (30.0, 0.0), max_distance_m=50.0)

    assert projection is not None
    assert projection.distance_along_path_m == pytest.approx(20.0)


@pytest.mark.parametrize("distance_m", [0.0, -1.0, float("inf"), float("nan")])
def test_a_recovery_distance_must_be_finite_and_positive(distance_m: float) -> None:
    with pytest.raises(ValueError, match="recovery_distance_m must be finite and positive"):
        PolylineFuturePath([(0.0, 0.0), (10.0, 0.0)], recovery_distance_m=distance_m)
