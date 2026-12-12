"""Accurate linear algebra vector operations for 2D and 3D spaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional
import math
import numpy as np

EPS = 1e-10


def to_vector(values: Iterable[float], expected_dim: Optional[int] = None) -> np.ndarray:
    """Convert an iterable of numbers into a 1D float64 NumPy vector."""
    vec = np.asarray(list(values), dtype=np.float64)
    if vec.ndim != 1 or vec.size not in (2, 3):
        raise ValueError("Vector must be 2D or 3D.")
    if expected_dim is not None and vec.size != expected_dim:
        raise ValueError(f"Expected a {expected_dim}D vector, got {vec.size}D.")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Vector components must be finite numbers.")
    return vec


def _ensure_same_dim(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u_arr = to_vector(u)
    v_arr = to_vector(v)
    if u_arr.size != v_arr.size:
        raise ValueError(
            f"Vectors must have the same dimension (got {u_arr.size}D and {v_arr.size}D)."
        )
    return u_arr, v_arr


def format_number(val: float, decimals: int = 4) -> str:
    """Format floating-point numbers cleanly, avoiding '-0.0000'."""
    if abs(val) < 10 ** (-(decimals + 2)):
        val = 0.0
    rounded = round(float(val), decimals)
    if rounded == 0:
        rounded = 0.0
    if float(rounded).is_integer():
        return str(int(rounded))
    return f"{rounded:.{decimals}f}".rstrip("0").rstrip(".")


def format_vector(vec: np.ndarray, decimals: int = 4) -> str:
    """Format a vector as a readable tuple string."""
    return "(" + ", ".join(format_number(x, decimals) for x in vec) + ")"


def vector_to_latex(vec: np.ndarray, decimals: int = 4) -> str:
    """Format a vector as a LaTeX column matrix."""
    entries = r" \\ ".join(format_number(x, decimals) for x in vec)
    return rf"\begin{{bmatrix}} {entries} \end{{bmatrix}}"


def vector_addition(u: Iterable[float], v: Iterable[float]) -> np.ndarray:
    """Return u + v."""
    u_arr, v_arr = _ensure_same_dim(to_vector(u), to_vector(v))
    return u_arr + v_arr


def vector_subtraction(u: Iterable[float], v: Iterable[float]) -> np.ndarray:
    """Return u - v."""
    u_arr, v_arr = _ensure_same_dim(to_vector(u), to_vector(v))
    return u_arr - v_arr


def scalar_multiplication(scalar: float, u: Iterable[float]) -> np.ndarray:
    """Return c * u."""
    if not math.isfinite(scalar):
        raise ValueError("Scalar must be a finite number.")
    u_arr = to_vector(u)
    return float(scalar) * u_arr


def dot_product(u: Iterable[float], v: Iterable[float]) -> float:
    """Return the Euclidean dot product u . v."""
    u_arr, v_arr = _ensure_same_dim(to_vector(u), to_vector(v))
    return float(np.dot(u_arr, v_arr))


@dataclass(frozen=True)
class CrossProductResult:
    """Result bundle for 3D cross product u x v."""

    result: np.ndarray
    parallelogram_area: float
    triangle_area: float
    is_collinear: bool
    dot_with_u: float
    dot_with_v: float


def cross_product(u: Iterable[float], v: Iterable[float]) -> CrossProductResult:
    """Return the 3D cross product u x v and geometric properties."""
    u_arr = to_vector(u, expected_dim=3)
    v_arr = to_vector(v, expected_dim=3)
    w = np.cross(u_arr, v_arr)
    area = float(np.linalg.norm(w))
    return CrossProductResult(
        result=w,
        parallelogram_area=area,
        triangle_area=0.5 * area,
        is_collinear=area < EPS,
        dot_with_u=float(np.dot(w, u_arr)),
        dot_with_v=float(np.dot(w, v_arr)),
    )


@dataclass(frozen=True)
class MagnitudeResult:
    """Result bundle for vector magnitude ||u||."""

    magnitude: float
    squared_magnitude: float
    unit_vector: Optional[np.ndarray]
    is_zero: bool


def vector_magnitude(u: Iterable[float]) -> MagnitudeResult:
    """Return ||u||, ||u||^2, and unit vector u / ||u|| if non-zero."""
    u_arr = to_vector(u)
    sq_norm = float(np.dot(u_arr, u_arr))
    mag = math.sqrt(sq_norm)
    if mag < EPS:
        return MagnitudeResult(
            magnitude=0.0,
            squared_magnitude=0.0,
            unit_vector=None,
            is_zero=True,
        )
    return MagnitudeResult(
        magnitude=mag,
        squared_magnitude=sq_norm,
        unit_vector=u_arr / mag,
        is_zero=False,
    )


@dataclass(frozen=True)
class AngleResult:
    """Result bundle for the angle between two vectors."""

    radians: float
    degrees: float
    cosine: float
    dot: float
    norm_u: float
    norm_v: float
    classification: str


def angle_between_vectors(u: Iterable[float], v: Iterable[float]) -> AngleResult:
    """Compute the angle between two non-zero vectors u and v."""
    u_arr, v_arr = _ensure_same_dim(to_vector(u), to_vector(v))
    norm_u = float(np.linalg.norm(u_arr))
    norm_v = float(np.linalg.norm(v_arr))
    if norm_u < EPS or norm_v < EPS:
        raise ValueError(
            "Angle is undefined when either vector is the zero vector (magnitude 0)."
        )

    dot = float(np.dot(u_arr, v_arr))
    cos_theta = max(-1.0, min(1.0, dot / (norm_u * norm_v)))
    radians = math.acos(cos_theta)
    degrees = math.degrees(radians)

    if abs(degrees - 90.0) < 1e-6:
        classification = "Orthogonal (Perpendicular)"
    elif degrees < 1e-6:
        classification = "Same Direction (Parallel)"
    elif abs(degrees - 180.0) < 1e-6:
        classification = "Opposite Direction (Anti-parallel)"
    elif degrees < 90.0:
        classification = "Acute Angle"
    else:
        classification = "Obtuse Angle"

    return AngleResult(
        radians=radians,
        degrees=degrees,
        cosine=cos_theta,
        dot=dot,
        norm_u=norm_u,
        norm_v=norm_v,
        classification=classification,
    )


@dataclass(frozen=True)
class ProjectionResult:
    """Result bundle for projecting u onto v."""

    scalar_projection: float
    vector_projection: np.ndarray
    orthogonal_component: np.ndarray
    scale_factor: float


def vector_projection(u: Iterable[float], v: Iterable[float]) -> ProjectionResult:
    """Compute the projection of vector u onto non-zero vector v."""
    u_arr, v_arr = _ensure_same_dim(to_vector(u), to_vector(v))
    v_norm_sq = float(np.dot(v_arr, v_arr))
    if v_norm_sq < EPS ** 2:
        raise ValueError(
            "Vector projection onto the zero vector is undefined because ||v|| = 0."
        )

    dot = float(np.dot(u_arr, v_arr))
    scale_factor = dot / v_norm_sq
    proj = scale_factor * v_arr
    orth = u_arr - proj
    scalar_proj = dot / math.sqrt(v_norm_sq)

    return ProjectionResult(
        scalar_projection=scalar_proj,
        vector_projection=proj,
        orthogonal_component=orth,
        scale_factor=scale_factor,
    )
