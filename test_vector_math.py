"""Unit tests for vector_math and vector_plots."""

import math
import numpy as np
import pytest

from src.vector_math import (
    angle_between_vectors,
    cross_product,
    dot_product,
    scalar_multiplication,
    vector_addition,
    vector_magnitude,
    vector_projection,
    vector_subtraction,
)
from src.vector_plots import (
    plot_addition,
    plot_angle,
    plot_cross_product,
    plot_dot_product,
    plot_magnitude,
    plot_projection,
    plot_scalar_multiplication,
    plot_subtraction,
)


def test_vector_addition_2d_and_3d():
    assert np.allclose(vector_addition([1, 2], [3, -5]), [4, -3])
    assert np.allclose(vector_addition([1, 2, 3], [4, 5, 6]), [5, 7, 9])


def test_vector_subtraction_2d_and_3d():
    assert np.allclose(vector_subtraction([5, 3], [2, 7]), [3, -4])
    assert np.allclose(vector_subtraction([1, 2, 3], [1, 2, 3]), [0, 0, 0])


def test_scalar_multiplication():
    assert np.allclose(scalar_multiplication(2.5, [2, -4]), [5.0, -10.0])
    assert np.allclose(scalar_multiplication(-1, [1, -2, 3]), [-1, 2, -3])
    assert np.allclose(scalar_multiplication(0, [3, 4]), [0, 0])


def test_dot_product():
    assert math.isclose(dot_product([1, 2], [3, 4]), 11.0)
    assert math.isclose(dot_product([1, 0, 0], [0, 1, 0]), 0.0)
    assert math.isclose(dot_product([2, -1, 3], [-1, 4, 2]), 0.0)


def test_cross_product_3d():
    res = cross_product([1, 0, 0], [0, 1, 0])
    assert np.allclose(res.result, [0, 0, 1])
    assert math.isclose(res.parallelogram_area, 1.0)
    assert math.isclose(res.triangle_area, 0.5)
    assert not res.is_collinear
    assert abs(res.dot_with_u) < 1e-10
    assert abs(res.dot_with_v) < 1e-10

    collinear = cross_product([2, 4, 6], [1, 2, 3])
    assert np.allclose(collinear.result, [0, 0, 0])
    assert collinear.is_collinear

    with pytest.raises(ValueError):
        cross_product([1, 2], [3, 4])


def test_vector_magnitude():
    res = vector_magnitude([3, 4])
    assert math.isclose(res.magnitude, 5.0)
    assert math.isclose(res.squared_magnitude, 25.0)
    assert np.allclose(res.unit_vector, [0.6, 0.8])
    assert not res.is_zero

    zero_res = vector_magnitude([0, 0, 0])
    assert zero_res.is_zero
    assert zero_res.unit_vector is None


def test_angle_between_vectors():
    orth = angle_between_vectors([1, 0], [0, 2])
    assert math.isclose(orth.degrees, 90.0, abs_tol=1e-9)
    assert math.isclose(orth.radians, math.pi / 2, abs_tol=1e-9)
    assert "Orthogonal" in orth.classification

    same = angle_between_vectors([1, 2, 3], [2, 4, 6])
    assert math.isclose(same.degrees, 0.0, abs_tol=1e-7)

    opposite = angle_between_vectors([1, -1], [-3, 3])
    assert math.isclose(opposite.degrees, 180.0, abs_tol=1e-7)

    with pytest.raises(ValueError):
        angle_between_vectors([0, 0], [1, 2])


def test_vector_projection():
    proj = vector_projection([3, 4], [5, 0])
    assert np.allclose(proj.vector_projection, [3, 0])
    assert np.allclose(proj.orthogonal_component, [0, 4])
    assert math.isclose(proj.scalar_projection, 3.0)
    # Verify orthogonality of u_perp and v
    assert abs(float(np.dot(proj.orthogonal_component, [5, 0]))) < 1e-10

    with pytest.raises(ValueError):
        vector_projection([1, 2, 3], [0, 0, 0])


def test_all_plots_generate_figures():
    u2 = np.array([3.0, 2.0])
    v2 = np.array([1.0, 4.0])
    u3 = np.array([3.0, 2.0, 1.0])
    v3 = np.array([1.0, 4.0, 2.0])

    assert len(plot_addition(u2, v2, u2 + v2).data) >= 3
    assert len(plot_addition(u3, v3, u3 + v3).data) >= 3
    assert len(plot_subtraction(u2, v2, u2 - v2).data) >= 3
    assert len(plot_scalar_multiplication(u2, 2.0, 2.0 * u2).data) >= 2
    assert len(plot_dot_product(u2, v2, float(np.dot(u2, v2)), np.array([1.0, 1.0])).data) >= 3
    assert len(plot_cross_product(u3, v3, np.cross(u3, v3)).data) >= 4
    assert len(plot_magnitude(u2, u2 / np.linalg.norm(u2)).data) >= 2
    assert len(plot_angle(u3, v3, 45.0).data) >= 3
    assert len(plot_projection(u2, v2, np.array([1.0, 1.0]), np.array([2.0, 1.0])).data) >= 3
