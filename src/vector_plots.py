"""Interactive 2D and 3D Plotly visualizations for vector operations."""

from __future__ import annotations

from typing import Optional, Sequence
import math
import numpy as np
import plotly.graph_objects as go

from src.vector_math import EPS, format_number, format_vector

COLOR_U = "#3B82F6"       # Bright royal blue
COLOR_V = "#14B8A6"       # Bright teal
COLOR_RES = "#F97316"     # Vivid orange
COLOR_AUX = "#94A3B8"     # Light slate gray
COLOR_PURPLE = "#A78BFA"  # Bright purple
COLOR_UNIT = "#FBBF24"    # Bright amber


def _compute_extent(points: Sequence[np.ndarray], min_extent: float = 2.0) -> float:
    """Compute symmetric padded axis half-width across all plotted points."""
    if not points:
        return min_extent
    coords = np.vstack([np.asarray(p, dtype=float) for p in points])
    max_abs = float(np.max(np.abs(coords))) if coords.size else 0.0
    extent = max(max_abs * 1.25, min_extent)
    return extent


def _base_2d_layout(title: str, extent: float) -> go.Layout:
    return go.Layout(
        title=dict(text=title, font=dict(size=16, color="#F8FAFC"), x=0.02),
        font=dict(color="#E2E8F0"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#111827",
        margin=dict(l=45, r=25, t=55, b=45),
        height=480,
        xaxis=dict(
            range=[-extent, extent],
            zeroline=True,
            zerolinecolor="#64748B",
            zerolinewidth=1.5,
            gridcolor="rgba(148, 163, 184, 0.18)",
            tickfont=dict(color="#CBD5E1"),
            title=dict(text="X", font=dict(color="#E2E8F0")),
        ),
        yaxis=dict(
            range=[-extent, extent],
            zeroline=True,
            zerolinecolor="#64748B",
            zerolinewidth=1.5,
            gridcolor="rgba(148, 163, 184, 0.18)",
            scaleanchor="x",
            scaleratio=1,
            tickfont=dict(color="#CBD5E1"),
            title=dict(text="Y", font=dict(color="#E2E8F0")),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="#334155",
            borderwidth=1,
            font=dict(color="#E2E8F0"),
        ),
        hovermode="closest",
    )


def _add_2d_vector(
    fig: go.Figure,
    start: np.ndarray,
    end: np.ndarray,
    name: str,
    color: str,
    width: float = 3.0,
    dash: str = "solid",
    show_arrow: bool = True,
) -> None:
    """Add a 2D vector with legend trace, hover marker, and crisp annotation arrow."""
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    vec = end - start
    is_zero = float(np.linalg.norm(vec)) < EPS

    fig.add_trace(
        go.Scatter(
            x=[sx, ex],
            y=[sy, ey],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=width, dash=dash),
            marker=dict(size=[4, 7], color=color),
            hovertemplate=f"<b>{name}</b><br>Tip: ({ex:.3f}, {ey:.3f})<extra></extra>",
        )
    )

    if show_arrow and not is_zero:
        fig.add_annotation(
            x=ex,
            y=ey,
            ax=sx,
            ay=sy,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.15,
            arrowwidth=max(width - 0.5, 1.5),
            arrowcolor=color,
        )


def _base_3d_layout(title: str, extent: float) -> go.Layout:
    axis_cfg = dict(
        range=[-extent, extent],
        backgroundcolor="#111827",
        gridcolor="rgba(148, 163, 184, 0.25)",
        zerolinecolor="#64748B",
        tickfont=dict(color="#CBD5E1"),
        showbackground=True,
    )
    return go.Layout(
        title=dict(text=title, font=dict(size=16, color="#F8FAFC"), x=0.02),
        font=dict(color="#E2E8F0"),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=55, b=10),
        height=520,
        scene=dict(
            xaxis=dict(**axis_cfg, title=dict(text="X", font=dict(color="#E2E8F0"))),
            yaxis=dict(**axis_cfg, title=dict(text="Y", font=dict(color="#E2E8F0"))),
            zaxis=dict(**axis_cfg, title=dict(text="Z", font=dict(color="#E2E8F0"))),
            aspectmode="cube",
            camera=dict(eye=dict(x=1.45, y=1.45, z=1.1)),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.0,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="#334155",
            borderwidth=1,
            font=dict(color="#E2E8F0"),
        ),
    )


def _add_3d_axes_guides(fig: go.Figure, extent: float) -> None:
    """Add faint reference coordinate axes through origin in 3D."""
    for idx, label in enumerate(("X-axis", "Y-axis", "Z-axis")):
        coords = [[0, 0], [0, 0], [0, 0]]
        coords[idx] = [-extent, extent]
        fig.add_trace(
            go.Scatter3d(
                x=coords[0],
                y=coords[1],
                z=coords[2],
                mode="lines",
                line=dict(color="#475569", width=1.5, dash="dot"),
                showlegend=False,
                hoverinfo="skip",
                name=label,
            )
        )


def _add_3d_vector(
    fig: go.Figure,
    start: np.ndarray,
    end: np.ndarray,
    name: str,
    color: str,
    extent: float,
    width: float = 5.0,
    dash: str = "solid",
    show_cone: bool = True,
) -> None:
    """Add a 3D vector shaft and directional cone arrowhead."""
    sx, sy, sz = float(start[0]), float(start[1]), float(start[2])
    ex, ey, ez = float(end[0]), float(end[1]), float(end[2])
    delta = end - start
    norm = float(np.linalg.norm(delta))

    fig.add_trace(
        go.Scatter3d(
            x=[sx, ex],
            y=[sy, ey],
            z=[sz, ez],
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=width, dash=dash),
            marker=dict(size=[3, 4], color=color),
            hovertemplate=(
                f"<b>{name}</b><br>"
                f"Tip: ({ex:.3f}, {ey:.3f}, {ez:.3f})<extra></extra>"
            ),
        )
    )

    if show_cone and norm > EPS:
        unit_dir = delta / norm
        cone_len = min(0.14 * extent, 0.35 * norm)
        fig.add_trace(
            go.Cone(
                x=[ex],
                y=[ey],
                z=[ez],
                u=[unit_dir[0] * cone_len],
                v=[unit_dir[1] * cone_len],
                w=[unit_dir[2] * cone_len],
                anchor="tip",
                sizemode="raw",
                sizeref=1.0,
                showscale=False,
                colorscale=[[0, color], [1, color]],
                showlegend=False,
                hoverinfo="skip",
            )
        )


def _arc_points(
    u: np.ndarray,
    v: np.ndarray,
    radius: float,
    steps: int = 36,
) -> Optional[np.ndarray]:
    """Generate arc points between directions of u and v in 2D or 3D."""
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < EPS or nv < EPS:
        return None
    u_hat = u / nu
    v_hat = v / nv
    dot = max(-1.0, min(1.0, float(np.dot(u_hat, v_hat))))
    theta = math.acos(dot)
    if theta < 1e-4:
        return None

    # Handle anti-parallel 180-degree case cleanly by choosing an orthogonal basis
    if abs(math.pi - theta) < 1e-4:
        if u_hat.size == 2:
            ortho = np.array([-u_hat[1], u_hat[0]])
        else:
            trial = np.array([1.0, 0.0, 0.0]) if abs(u_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            ortho = np.cross(u_hat, trial)
            ortho = ortho / np.linalg.norm(ortho)
        ts = np.linspace(0.0, math.pi, steps)
        return radius * (np.outer(np.cos(ts), u_hat) + np.outer(np.sin(ts), ortho))

    sin_theta = math.sin(theta)
    ts = np.linspace(0.0, 1.0, steps)
    pts = [
        radius
        * (
            (math.sin((1 - t) * theta) / sin_theta) * u_hat
            + (math.sin(t * theta) / sin_theta) * v_hat
        )
        for t in ts
    ]
    return np.vstack(pts)


def plot_addition(u: np.ndarray, v: np.ndarray, res: np.ndarray) -> go.Figure:
    dim = u.size
    zero = np.zeros(dim)
    extent = _compute_extent([zero, u, v, res])
    fig = go.Figure(
        layout=_base_2d_layout("Vector Addition: u + v", extent)
        if dim == 2
        else _base_3d_layout("Vector Addition: u + v (3D)", extent)
    )
    if dim == 2:
        _add_2d_vector(fig, u, res, "v (shifted)", COLOR_AUX, width=1.8, dash="dash", show_arrow=False)
        _add_2d_vector(fig, v, res, "u (shifted)", COLOR_AUX, width=1.8, dash="dash", show_arrow=False)
        _add_2d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, width=3.0)
        _add_2d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, width=3.0)
        _add_2d_vector(fig, zero, res, f"u + v {format_vector(res)}", COLOR_RES, width=4.0)
    else:
        _add_3d_axes_guides(fig, extent)
        _add_3d_vector(fig, u, res, "v (shifted)", COLOR_AUX, extent, width=2.5, dash="dash", show_cone=False)
        _add_3d_vector(fig, v, res, "u (shifted)", COLOR_AUX, extent, width=2.5, dash="dash", show_cone=False)
        _add_3d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, extent)
        _add_3d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, extent)
        _add_3d_vector(fig, zero, res, f"u + v {format_vector(res)}", COLOR_RES, extent, width=6.5)
    return fig


def plot_subtraction(u: np.ndarray, v: np.ndarray, res: np.ndarray) -> go.Figure:
    dim = u.size
    zero = np.zeros(dim)
    extent = _compute_extent([zero, u, v, res])
    fig = go.Figure(
        layout=_base_2d_layout("Vector Subtraction: u - v", extent)
        if dim == 2
        else _base_3d_layout("Vector Subtraction: u - v (3D)", extent)
    )
    if dim == 2:
        _add_2d_vector(fig, v, u, "v -> u (equivalent u - v)", COLOR_AUX, width=2.0, dash="dash")
        _add_2d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, width=3.0)
        _add_2d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, width=3.0)
        _add_2d_vector(fig, zero, res, f"u - v {format_vector(res)}", COLOR_RES, width=4.0)
    else:
        _add_3d_axes_guides(fig, extent)
        _add_3d_vector(fig, v, u, "v -> u (equivalent u - v)", COLOR_AUX, extent, width=2.8, dash="dash")
        _add_3d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, extent)
        _add_3d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, extent)
        _add_3d_vector(fig, zero, res, f"u - v {format_vector(res)}", COLOR_RES, extent, width=6.5)
    return fig


def plot_scalar_multiplication(u: np.ndarray, scalar: float, res: np.ndarray) -> go.Figure:
    dim = u.size
    zero = np.zeros(dim)
    extent = _compute_extent([zero, u, res])
    fig = go.Figure(
        layout=_base_2d_layout(f"Scalar Multiplication: {format_number(scalar)} * u", extent)
        if dim == 2
        else _base_3d_layout(f"Scalar Multiplication: {format_number(scalar)} * u (3D)", extent)
    )
    if dim == 2:
        # Draw the longer vector first so the shorter one remains clearly visible on top
        if np.linalg.norm(res) >= np.linalg.norm(u):
            _add_2d_vector(fig, zero, res, f"c*u {format_vector(res)}", COLOR_RES, width=5.0)
            _add_2d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, width=2.6)
        else:
            _add_2d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, width=4.5)
            _add_2d_vector(fig, zero, res, f"c*u {format_vector(res)}", COLOR_RES, width=2.8)
    else:
        _add_3d_axes_guides(fig, extent)
        if np.linalg.norm(res) >= np.linalg.norm(u):
            _add_3d_vector(fig, zero, res, f"c*u {format_vector(res)}", COLOR_RES, extent, width=7.5)
            _add_3d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, extent, width=4.5)
        else:
            _add_3d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, extent, width=7.0)
            _add_3d_vector(fig, zero, res, f"c*u {format_vector(res)}", COLOR_RES, extent, width=4.5)
    return fig


def plot_dot_product(
    u: np.ndarray,
    v: np.ndarray,
    dot_val: float,
    proj: Optional[np.ndarray] = None,
) -> go.Figure:
    dim = u.size
    zero = np.zeros(dim)
    pts = [zero, u, v]
    if proj is not None:
        pts.append(proj)
    extent = _compute_extent(pts)
    title = f"Dot Product: u . v = {format_number(dot_val)}"
    fig = go.Figure(
        layout=_base_2d_layout(title, extent)
        if dim == 2
        else _base_3d_layout(f"{title} (3D)", extent)
    )

    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    arc = _arc_points(u, v, radius=0.28 * min(nu, nv) if min(nu, nv) > EPS else 0.5)

    if dim == 2:
        if proj is not None and nv > EPS:
            _add_2d_vector(fig, proj, u, "Orthogonal drop", COLOR_AUX, width=1.6, dash="dot", show_arrow=False)
            _add_2d_vector(fig, zero, proj, "proj_v(u)", COLOR_PURPLE, width=3.2)
        if arc is not None:
            fig.add_trace(
                go.Scatter(
                    x=arc[:, 0],
                    y=arc[:, 1],
                    mode="lines",
                    name="Angle theta",
                    line=dict(color=COLOR_UNIT, width=2.2),
                )
            )
        _add_2d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, width=3.2)
        _add_2d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, width=3.2)
    else:
        _add_3d_axes_guides(fig, extent)
        if proj is not None and nv > EPS:
            _add_3d_vector(fig, proj, u, "Orthogonal drop", COLOR_AUX, extent, width=2.5, dash="dot", show_cone=False)
            _add_3d_vector(fig, zero, proj, "proj_v(u)", COLOR_PURPLE, extent, width=4.5)
        if arc is not None:
            fig.add_trace(
                go.Scatter3d(
                    x=arc[:, 0],
                    y=arc[:, 1],
                    z=arc[:, 2],
                    mode="lines",
                    name="Angle theta",
                    line=dict(color=COLOR_UNIT, width=4),
                )
            )
        _add_3d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, extent)
        _add_3d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, extent)
    return fig


def plot_cross_product(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> go.Figure:
    """3D plot of u, v, w = u x v, and the spanned parallelogram."""
    zero = np.zeros(3)
    uv_sum = u + v
    extent = _compute_extent([zero, u, v, w, uv_sum])
    fig = go.Figure(layout=_base_3d_layout("3D Cross Product: u x v", extent))
    _add_3d_axes_guides(fig, extent)

    # Spanned parallelogram mesh (O -> u -> u+v -> v)
    corners = np.vstack([zero, u, uv_sum, v])
    fig.add_trace(
        go.Mesh3d(
            x=corners[:, 0],
            y=corners[:, 1],
            z=corners[:, 2],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#38BDF8",
            opacity=0.28,
            name="Spanned Parallelogram",
            showlegend=True,
            hoverinfo="skip",
        )
    )
    # Parallelogram outline
    outline = np.vstack([zero, u, uv_sum, v, zero])
    fig.add_trace(
        go.Scatter3d(
            x=outline[:, 0],
            y=outline[:, 1],
            z=outline[:, 2],
            mode="lines",
            line=dict(color="#0284C7", width=2, dash="dash"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    _add_3d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, extent)
    _add_3d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, extent)
    _add_3d_vector(fig, zero, w, f"u x v {format_vector(w)}", COLOR_RES, extent, width=6.5)
    return fig


def plot_magnitude(u: np.ndarray, unit_u: Optional[np.ndarray]) -> go.Figure:
    dim = u.size
    zero = np.zeros(dim)
    pts = [zero, u]
    if unit_u is not None:
        pts.append(unit_u)
    extent = _compute_extent(pts)
    mag = float(np.linalg.norm(u))
    fig = go.Figure(
        layout=_base_2d_layout(f"Vector Magnitude: ||u|| = {format_number(mag)}", extent)
        if dim == 2
        else _base_3d_layout(f"Vector Magnitude: ||u|| = {format_number(mag)} (3D)", extent)
    )

    if dim == 2:
        # Component triangle guides
        fig.add_trace(
            go.Scatter(
                x=[0, u[0], u[0]],
                y=[0, 0, u[1]],
                mode="lines",
                name="Components (ux, uy)",
                line=dict(color=COLOR_AUX, width=1.8, dash="dash"),
            )
        )
        _add_2d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, width=3.5)
        if unit_u is not None:
            _add_2d_vector(fig, zero, unit_u, f"u_hat {format_vector(unit_u)}", COLOR_UNIT, width=2.8)
    else:
        _add_3d_axes_guides(fig, extent)
        fig.add_trace(
            go.Scatter3d(
                x=[0, u[0], u[0], u[0]],
                y=[0, 0, u[1], u[1]],
                z=[0, 0, 0, u[2]],
                mode="lines",
                name="Components (ux, uy, uz)",
                line=dict(color=COLOR_AUX, width=3, dash="dash"),
            )
        )
        _add_3d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, extent)
        if unit_u is not None:
            _add_3d_vector(fig, zero, unit_u, f"u_hat {format_vector(unit_u)}", COLOR_UNIT, extent, width=4.5)
    return fig


def plot_angle(u: np.ndarray, v: np.ndarray, angle_deg: float) -> go.Figure:
    dim = u.size
    zero = np.zeros(dim)
    extent = _compute_extent([zero, u, v])
    title = f"Angle Between Vectors: theta = {format_number(angle_deg, 2)} deg"
    fig = go.Figure(
        layout=_base_2d_layout(title, extent)
        if dim == 2
        else _base_3d_layout(f"{title} (3D)", extent)
    )

    radius = 0.35 * min(float(np.linalg.norm(u)), float(np.linalg.norm(v)))
    arc = _arc_points(u, v, radius=max(radius, 0.25))

    if dim == 2:
        if arc is not None:
            fig.add_trace(
                go.Scatter(
                    x=arc[:, 0],
                    y=arc[:, 1],
                    mode="lines",
                    name=f"theta = {format_number(angle_deg, 2)} deg",
                    line=dict(color=COLOR_RES, width=2.8),
                )
            )
            mid = arc[len(arc) // 2]
            fig.add_annotation(
                x=float(mid[0]) * 1.25,
                y=float(mid[1]) * 1.25,
                text=f"{format_number(angle_deg, 1)}°",
                showarrow=False,
                font=dict(color=COLOR_RES, size=13),
            )
        _add_2d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, width=3.2)
        _add_2d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, width=3.2)
    else:
        _add_3d_axes_guides(fig, extent)
        if arc is not None:
            fig.add_trace(
                go.Scatter3d(
                    x=arc[:, 0],
                    y=arc[:, 1],
                    z=arc[:, 2],
                    mode="lines",
                    name=f"theta = {format_number(angle_deg, 2)} deg",
                    line=dict(color=COLOR_RES, width=5),
                )
            )
        _add_3d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, extent)
        _add_3d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, extent)
    return fig


def plot_projection(
    u: np.ndarray,
    v: np.ndarray,
    proj: np.ndarray,
    orth: np.ndarray,
) -> go.Figure:
    dim = u.size
    zero = np.zeros(dim)
    extent = _compute_extent([zero, u, v, proj])
    fig = go.Figure(
        layout=_base_2d_layout("Vector Projection: proj_v(u)", extent)
        if dim == 2
        else _base_3d_layout("Vector Projection: proj_v(u) (3D)", extent)
    )

    if dim == 2:
        # Guide line along v direction if proj extends beyond v
        _add_2d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, width=3.0)
        _add_2d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, width=3.2)
        _add_2d_vector(fig, proj, u, f"u_perp {format_vector(orth)}", COLOR_AUX, width=2.0, dash="dash")
        _add_2d_vector(fig, zero, proj, f"proj_v(u) {format_vector(proj)}", COLOR_RES, width=4.2)
    else:
        _add_3d_axes_guides(fig, extent)
        _add_3d_vector(fig, zero, v, f"v {format_vector(v)}", COLOR_V, extent)
        _add_3d_vector(fig, zero, u, f"u {format_vector(u)}", COLOR_U, extent)
        _add_3d_vector(fig, proj, u, f"u_perp {format_vector(orth)}", COLOR_AUX, extent, width=3.0, dash="dash")
        _add_3d_vector(fig, zero, proj, f"proj_v(u) {format_vector(proj)}", COLOR_RES, extent, width=6.5)
    return fig
