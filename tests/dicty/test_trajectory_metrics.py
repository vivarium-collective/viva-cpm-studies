import math

import numpy as np
from pytest import approx

from viva_cpm_studies.dicty.trajectory_metrics import (
    aggregate_centroid, axial_angle_diff, elongation, elongation_rate, migration_speed,
    orientation, turning_angle,
)


def line_centroids(v, dt, n=6):
    return [(v * dt * i, 0.0, 0.0) for i in range(n)]


def right_angle_path():
    return [(0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (2, 2, 0)]


def ellipse_labels(a, b, angle_deg=0.0, nx=64, ny=64, cid=1):
    """Flat label array (index = x + y*nx) with a filled ellipse of id `cid`."""
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny))
    t = math.radians(angle_deg)
    dx, dy = xs - nx / 2, ys - ny / 2
    u = dx * math.cos(t) + dy * math.sin(t)
    w = -dx * math.sin(t) + dy * math.cos(t)
    lab = np.where((u / a) ** 2 + (w / b) ** 2 <= 1.0, cid, 0)
    return lab.ravel().tolist(), (nx, ny, 1)


def test_aggregate_centroid():
    assert aggregate_centroid([(0, 0, 0), (2, 4, 6)]) == approx((1, 2, 3))
    assert aggregate_centroid([]) == (0.0, 0.0, 0.0)


def test_migration_speed_constant_velocity():
    assert migration_speed(line_centroids(v=2.0, dt=1.0), dt=1.0) == approx(2.0)
    assert migration_speed(line_centroids(v=2.0, dt=0.5), dt=0.5) == approx(2.0)


def test_migration_speed_right_angle_uses_path_length():
    assert migration_speed(right_angle_path(), dt=1.0) == approx(1.0)


def test_turning_angle_right_angle_turn():
    assert turning_angle(right_angle_path()) == approx(90.0, abs=1.0)
    assert turning_angle([(0, 0, 0), (1, 0, 0), (1, -1, 0)]) == approx(-90.0, abs=1.0)


def test_elongation_of_known_ellipse():
    lab, dims = ellipse_labels(10, 5)
    assert elongation(lab, dims, 1) == approx(2.0, rel=0.1)
    # boolean mask selector gives the same answer
    assert elongation(lab, dims, np.array(lab) > 0) == approx(2.0, rel=0.1)


def test_orientation_axis_aligned_and_rotated():
    lab, dims = ellipse_labels(10, 5, 0.0)
    assert orientation(lab, dims, 1) == approx(0.0, abs=2.0)
    lab, dims = ellipse_labels(10, 5, 45.0)
    assert orientation(lab, dims, 1) == approx(45.0, abs=3.0)


def test_elongation_rate():
    assert elongation_rate([1.0, 1.5, 2.0], dt=0.5) == approx(1.0)


def test_degenerate_guards_are_zero_not_nan():
    assert migration_speed([(0, 0, 0)], dt=1.0) == 0.0
    assert migration_speed([], dt=1.0) == 0.0
    assert migration_speed([(1, 1, 1)] * 4, dt=1.0) == 0.0  # zero displacement
    assert migration_speed(line_centroids(1.0, 1.0), dt=0.0) == 0.0
    assert turning_angle([(0, 0, 0)]) == 0.0
    assert turning_angle([(1, 1, 0)] * 4) == 0.0
    assert turning_angle([(0, 0, 0), (1, 0, 0)]) == 0.0  # single heading
    assert elongation_rate([2.0], dt=1.0) == 0.0
    assert elongation_rate([1.0, 2.0], dt=0.0) == 0.0
    empty = [0] * 16
    assert elongation(empty, (4, 4, 1), 1) == 0.0
    assert orientation(empty, (4, 4, 1), 1) == 0.0
    one = [0] * 16
    one[5] = 1  # single pixel -> zero inertia
    assert elongation(one, (4, 4, 1), 1) == 0.0
    assert orientation(one, (4, 4, 1), 1) == 0.0
    line = [0] * 16
    for x in range(4):
        line[x] = 1  # 1-pixel-thick line: minor axis variance 0
    assert elongation(line, (4, 4, 1), 1) == 0.0


def test_axial_angle_diff_seam():
    assert axial_angle_diff(179.0, 1.0) == approx(2.0, abs=1e-6)
    assert axial_angle_diff(1.0, 179.0) == approx(-2.0, abs=1e-6)
    assert axial_angle_diff(10.0, 40.0) == approx(30.0, abs=1e-6)


def test_orientation_seam_plain_subtraction_wrong_helper_right():
    # ~+1 deg vs ~-1 deg (=179 deg axial): a real 2 deg rotation
    lab0, dims = ellipse_labels(20, 6, angle_deg=1.0)
    lab1, _ = ellipse_labels(20, 6, angle_deg=179.0)
    o0 = orientation(lab0, dims, 1)
    o1 = orientation(lab1, dims, 1)
    assert abs(o1 - o0) > 150.0                       # plain subtraction: wrong
    assert abs(axial_angle_diff(o0, o1)) < 5.0        # helper: ~2 deg
