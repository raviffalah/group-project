"""Geometric image transformations using 3x3 homogeneous affine matrices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import io
import math
import numpy as np
from PIL import Image, ImageDraw

from src.vector_math import format_number

MAX_WORKING_SIDE = 720


@dataclass(frozen=True)
class TransformationResult:
    """Bundle containing the transformed image, matrices, and metadata."""

    transformed_image: Image.Image
    homogeneous_matrix: np.ndarray  # 3x3 matrix in Cartesian coordinates
    linear_matrix: np.ndarray       # 2x2 upper-left linear submatrix
    determinant: float
    parameter_summary: dict[str, str]
    description: str
    output_size: tuple[int, int]


def matrix_to_latex(mat: np.ndarray, decimals: int = 3) -> str:
    """Format a 2D NumPy matrix into a LaTeX bmatrix string."""
    rows = []
    for row in mat:
        rows.append(" & ".join(format_number(float(val), decimals) for val in row))
    body = r" \\ ".join(rows)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def create_sample_image(kind: str = "Geometric Grid & Arrow", size: int = 320) -> Image.Image:
    """Generate a crisp sample image for demonstrating geometric transformations."""
    img = Image.new("RGBA", (size, size), (248, 250, 252, 255))
    draw = ImageDraw.Draw(img)

    if kind == "Geometric Grid & Arrow":
        # Subtle grid
        step = size // 8
        for x in range(0, size, step):
            draw.line([(x, 0), (x, size)], fill=(226, 232, 240, 255), width=1)
        for y in range(0, size, step):
            draw.line([(0, y), (size, y)], fill=(226, 232, 240, 255), width=1)

        # Colored quadrant badges to make orientation, reflection, and rotation unmistakable
        pad = int(size * 0.08)
        box_s = int(size * 0.16)
        draw.rounded_rectangle(
            [pad, pad, pad + box_s, pad + box_s],
            radius=8,
            fill=(37, 99, 235, 255),
        )
        draw.ellipse(
            [size - pad - box_s, pad, size - pad, pad + box_s],
            fill=(13, 148, 136, 255),
        )
        draw.polygon(
            [
                (pad + box_s // 2, size - pad - box_s),
                (pad, size - pad),
                (pad + box_s, size - pad),
            ],
            fill=(234, 88, 12, 255),
        )
        # Bold asymmetric 'F' + upward arrow in center
        cx, cy = size // 2, size // 2
        s = int(size * 0.24)
        draw.rectangle([cx - s // 2, cy - s, cx - s // 4, cy + s], fill=(15, 23, 42, 255))
        draw.rectangle([cx - s // 2, cy - s, cx + s // 2, cy - int(s * 0.72)], fill=(15, 23, 42, 255))
        draw.rectangle([cx - s // 2, cy - int(s * 0.14), cx + int(s * 0.28), cy + int(s * 0.12)], fill=(15, 23, 42, 255))

        # Directional arrow on the right
        ax = int(size * 0.78)
        draw.line([(ax, int(size * 0.75)), (ax, int(size * 0.42))], fill=(124, 58, 237, 255), width=8)
        draw.polygon(
            [
                (ax, int(size * 0.34)),
                (ax - 16, int(size * 0.46)),
                (ax + 16, int(size * 0.46)),
            ],
            fill=(124, 58, 237, 255),
        )
        draw.rectangle([0, 0, size - 1, size - 1], outline=(100, 116, 139, 255), width=3)
        return img

    # Architectural / Perspective Cube sample
    cx, cy = size // 2, size // 2
    r = int(size * 0.30)
    top = [(cx, cy - r), (cx + r, cy - r // 2), (cx, cy), (cx - r, cy - r // 2)]
    left = [(cx - r, cy - r // 2), (cx, cy), (cx, cy + r), (cx - r, cy + r // 2)]
    right = [(cx, cy), (cx + r, cy - r // 2), (cx + r, cy + r // 2), (cx, cy + r)]
    draw.polygon(top, fill=(59, 130, 246, 255), outline=(15, 23, 42, 255))
    draw.polygon(left, fill=(20, 184, 166, 255), outline=(15, 23, 42, 255))
    draw.polygon(right, fill=(249, 115, 22, 255), outline=(15, 23, 42, 255))
    draw.rectangle([0, 0, size - 1, size - 1], outline=(100, 116, 139, 255), width=3)
    return img


def prepare_working_image(image: Image.Image, max_side: int = MAX_WORKING_SIDE) -> Image.Image:
    """Convert uploaded image to RGBA and cap oversized dimensions for fast rendering."""
    rgba = image.convert("RGBA")
    w, h = rgba.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        rgba = rgba.resize(new_size, Image.Resampling.LANCZOS)
    return rgba


def build_rotation_matrix(angle_deg: float) -> np.ndarray:
    """3x3 counterclockwise rotation matrix in Cartesian coordinates."""
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_scaling_matrix(sx: float, sy: float) -> np.ndarray:
    """3x3 scaling matrix."""
    return np.array(
        [
            [float(sx), 0.0, 0.0],
            [0.0, float(sy), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_reflection_matrix(mode: str) -> np.ndarray:
    """3x3 reflection matrix for standard axes and diagonals."""
    matrices = {
        "X-axis (y -> -y)": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
        "Y-axis (x -> -x)": np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        "Origin (x -> -x, y -> -y)": np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
        "Line y = x": np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        "Line y = -x": np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    }
    if mode not in matrices:
        raise ValueError(f"Unsupported reflection mode: {mode}")
    return matrices[mode].astype(np.float64)


def build_shearing_matrix(shx: float, shy: float) -> np.ndarray:
    """3x3 shearing matrix."""
    return np.array(
        [
            [1.0, float(shx), 0.0],
            [float(shy), 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_translation_matrix(tx: float, ty: float) -> np.ndarray:
    """3x3 homogeneous translation matrix (Cartesian: +x right, +y up)."""
    return np.array(
        [
            [1.0, 0.0, float(tx)],
            [0.0, 1.0, float(ty)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def apply_homogeneous_transform(
    image: Image.Image,
    matrix: np.ndarray,
    parameter_summary: dict[str, str],
    description: str,
    show_reference_frame: bool = True,
    padding: int = 20,
) -> TransformationResult:
    """Apply a 3x3 Cartesian homogeneous transform to an image with full canvas framing."""
    if matrix.shape != (3, 3):
        raise ValueError("Transformation matrix must be 3x3.")
    det = float(np.linalg.det(matrix))
    if abs(det) < 1e-8:
        raise ValueError(
            "Transformation matrix is singular (det = 0) and collapses 2D space onto a line or point."
        )

    rgba = image.convert("RGBA")
    w_in, h_in = rgba.size

    # Original corners in centered Cartesian coordinates
    half_w, half_h = w_in / 2.0, h_in / 2.0
    orig_corners = np.array(
        [
            [-half_w, half_w, half_w, -half_w],
            [-half_h, -half_h, half_h, half_h],
            [1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    trans_corners = matrix @ orig_corners

    # Frame encompasses both original reference bounds and transformed bounds
    all_x = np.concatenate([orig_corners[0], trans_corners[0]])
    all_y = np.concatenate([orig_corners[1], trans_corners[1]])

    x_min = float(np.min(all_x)) - padding
    x_max = float(np.max(all_x)) + padding
    y_min = float(np.min(all_y)) - padding
    y_max = float(np.max(all_y)) + padding

    w_out = max(1, int(math.ceil(x_max - x_min)))
    h_out = max(1, int(math.ceil(y_max - y_min)))

    # Cap extreme output dimensions to prevent excessive memory use
    max_canvas = 2200
    if max(w_out, h_out) > max_canvas:
        raise ValueError(
            f"Transformed canvas ({w_out}x{h_out} px) exceeds safe limit ({max_canvas}px). "
            "Reduce scaling, shearing, or translation magnitude."
        )

    # Input pixel (c_in, r_in) -> Cartesian (x, y)
    t_img_to_cart = np.array(
        [
            [1.0, 0.0, -half_w],
            [0.0, -1.0, half_h],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Cartesian (x', y') -> Output pixel (c_out, r_out)
    t_cart_to_out = np.array(
        [
            [1.0, 0.0, -x_min],
            [0.0, -1.0, y_max],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    forward_img = t_cart_to_out @ matrix @ t_img_to_cart
    inverse_img = np.linalg.inv(forward_img)
    coeffs = tuple(float(v) for v in inverse_img[:2, :].ravel())

    warped = rgba.transform(
        (w_out, h_out),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
    )

    if show_reference_frame:
        canvas = Image.new("RGBA", (w_out, h_out), (248, 250, 252, 255))
        draw = ImageDraw.Draw(canvas)

        # Draw Cartesian origin axes (x = 0, y = 0)
        ox = int(round(-x_min))
        oy = int(round(y_max))
        draw.line([(0, oy), (w_out, oy)], fill=(203, 213, 225, 255), width=1)
        draw.line([(ox, 0), (ox, h_out)], fill=(203, 213, 225, 255), width=1)

        # Draw original image reference boundary
        left = int(round(-half_w - x_min))
        right = int(round(half_w - x_min))
        top = int(round(y_max - half_h))
        bottom = int(round(y_max + half_h))
        _draw_dashed_rect(draw, (left, top, right, bottom), color=(148, 163, 184, 255))

        final_img = Image.alpha_composite(canvas, warped)
    else:
        final_img = warped

    return TransformationResult(
        transformed_image=final_img,
        homogeneous_matrix=matrix,
        linear_matrix=matrix[:2, :2].copy(),
        determinant=det,
        parameter_summary=parameter_summary,
        description=description,
        output_size=(w_out, h_out),
    )


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    bbox: tuple[int, int, int, int],
    color: tuple[int, int, int, int],
    dash: int = 8,
    gap: int = 6,
) -> None:
    x0, y0, x1, y1 = bbox
    for x in range(x0, x1, dash + gap):
        draw.line([(x, y0), (min(x + dash, x1), y0)], fill=color, width=2)
        draw.line([(x, y1), (min(x + dash, x1), y1)], fill=color, width=2)
    for y in range(y0, y1, dash + gap):
        draw.line([(x0, y), (x0, min(y + dash, y1))], fill=color, width=2)
        draw.line([(x1, y), (x1, min(y + dash, y1))], fill=color, width=2)


def image_to_png_bytes(image: Image.Image) -> bytes:
    """Serialize a PIL image to PNG bytes for download."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
