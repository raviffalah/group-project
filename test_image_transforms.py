"""Unit tests for geometric image transformations."""

import math
import numpy as np
import pytest
from PIL import Image

from src.image_transforms import (
    apply_homogeneous_transform,
    build_reflection_matrix,
    build_rotation_matrix,
    build_scaling_matrix,
    build_shearing_matrix,
    build_translation_matrix,
    create_sample_image,
    image_to_png_bytes,
    matrix_to_latex,
    prepare_working_image,
)


def test_matrix_builders():
    rot = build_rotation_matrix(90)
    assert np.allclose(rot @ [1, 0, 1], [0, 1, 1], atol=1e-9)

    scale = build_scaling_matrix(2.0, 0.5)
    assert np.allclose(scale @ [3, 4, 1], [6, 2, 1])

    refl_x = build_reflection_matrix("X-axis (y -> -y)")
    assert np.allclose(refl_x @ [3, 4, 1], [3, -4, 1])

    refl_yx = build_reflection_matrix("Line y = x")
    assert np.allclose(refl_yx @ [3, 4, 1], [4, 3, 1])

    shear = build_shearing_matrix(0.5, 0.0)
    assert np.allclose(shear @ [2, 4, 1], [4, 4, 1])

    trans = build_translation_matrix(30, -20)
    assert np.allclose(trans @ [10, 50, 1], [40, 30, 1])


def test_apply_all_five_transformations_to_image():
    img = create_sample_image("Geometric Grid & Arrow", size=120)

    matrices = [
        ("Rotation", build_rotation_matrix(45)),
        ("Scaling", build_scaling_matrix(1.5, 0.75)),
        ("Reflection", build_reflection_matrix("Y-axis (x -> -x)")),
        ("Shearing", build_shearing_matrix(0.4, 0.2)),
        ("Translation", build_translation_matrix(40, -30)),
    ]

    for name, mat in matrices:
        res = apply_homogeneous_transform(
            img,
            mat,
            parameter_summary={"Transformation": name},
            description=f"Test {name}",
            show_reference_frame=True,
        )
        assert isinstance(res.transformed_image, Image.Image)
        assert res.output_size[0] >= 120
        assert res.output_size[1] >= 120
        assert math.isclose(res.determinant, float(np.linalg.det(mat)), rel_tol=1e-9)
        png_bytes = image_to_png_bytes(res.transformed_image)
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_rotation_180_maps_top_left_pixel_to_bottom_right():
    # Create asymmetric 40x40 image with a single red pixel in top-left quadrant
    img = Image.new("RGBA", (40, 40), (255, 255, 255, 255))
    for x in range(4, 10):
        for y in range(4, 10):
            img.putpixel((x, y), (255, 0, 0, 255))

    mat = build_rotation_matrix(180)
    res = apply_homogeneous_transform(
        img,
        mat,
        parameter_summary={"Angle": "180"},
        description="180 deg rotation",
        show_reference_frame=False,
        padding=0,
    )
    out = res.transformed_image
    w, h = out.size
    # Bottom-right quadrant should now contain the red square (top-left had low x, low y)
    br_pixel = out.getpixel((w - 7, h - 7))
    tl_pixel = out.getpixel((7, 7))
    assert br_pixel[0] > 200 and br_pixel[1] < 50
    assert tl_pixel[0] > 200 and tl_pixel[1] > 200


def test_singular_matrix_raises_value_error():
    img = create_sample_image(size=64)
    singular = build_shearing_matrix(1.0, 1.0)  # det = 1 - 1*1 = 0
    with pytest.raises(ValueError, match="singular"):
        apply_homogeneous_transform(img, singular, {}, "Singular shear")


def test_prepare_working_image_downscales_oversized():
    large = Image.new("RGB", (1440, 720), (10, 20, 30))
    working = prepare_working_image(large, max_side=720)
    assert working.mode == "RGBA"
    assert working.size == (720, 360)


def test_matrix_to_latex_formatting():
    mat = np.eye(3)
    tex = matrix_to_latex(mat, decimals=2)
    assert r"\begin{bmatrix}" in tex
    assert "1 & 0 & 0" in tex
