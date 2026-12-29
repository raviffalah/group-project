"""Linear Algebra Final Project — Interactive Vector & Geometric Transformation Studio."""

from __future__ import annotations

import base64
import math
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
from streamlit_folium import st_folium

from src.vector_math import (
    angle_between_vectors,
    cross_product,
    dot_product,
    format_number,
    format_vector,
    scalar_multiplication,
    to_vector,
    vector_addition,
    vector_magnitude,
    vector_projection,
    vector_subtraction,
    vector_to_latex,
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
from src.city_vectors import (
    JAVA_CITIES,
    ROAD_CONNECTIONS,
    build_city_route_map,
    fetch_osrm_route_geometry,
    find_shortest_route,
)

st.set_page_config(
    page_title="Linear Algebra Studio",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.15rem !important;
        padding-bottom: 1.25rem !important;
    }
    .page-header {
        margin-bottom: 0.9rem;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
    }
    .page-header h2 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F8FAFC;
    }
    .page-header p {
        margin: 0.2rem 0 0 0;
        font-size: 0.92rem;
        color: #CBD5E1;
    }
    .section-title {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #CBD5E1;
        margin-bottom: 0.5rem;
    }
    .badge-pill {
        display: inline-block;
        background-color: rgba(59, 130, 246, 0.16);
        color: #93C5FD;
        border: 1px solid rgba(96, 165, 250, 0.38);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    div[data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 0.7rem 0.9rem;
    }
    div[data-testid="stMetricLabel"] {
        color: #CBD5E1 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
    }
    button[kind="primary"] {
        border-radius: 999px !important;
        font-weight: 600 !important;
        padding-top: 0.5rem !important;
        padding-bottom: 0.5rem !important;
    }
    .route-connector {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding-top: 1.65rem;
        gap: 3px;
    }
    .dot-start {
        width: 11px;
        height: 11px;
        border-radius: 50%;
        background-color: #16A34A;
        border: 2px solid #DCFCE7;
    }
    .connector-line {
        width: 2px;
        height: 46px;
        border-left: 2px dotted #94A3B8;
    }
    .dot-end {
        width: 11px;
        height: 11px;
        border-radius: 3px;
        background-color: #DC2626;
        border: 2px solid #FEE2E2;
    }
    .compact-stat-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 0.75rem 1rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    }
    .compact-stat-highlight {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        border: 1px solid #3B82F6;
        border-radius: 14px;
        padding: 0.75rem 1rem;
        color: #F8FAFC;
        box-shadow: 0 4px 12px rgba(30, 58, 138, 0.25);
    }
    .compact-stat-label {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #CBD5E1;
        margin-bottom: 0.15rem;
    }
    .compact-stat-highlight .compact-stat-label {
        color: #BFDBFE;
    }
    .compact-stat-value {
        font-size: 1.18rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.25;
    }
    .compact-stat-highlight .compact-stat-value {
        color: #60A5FA;
    }
    .compact-stat-sub {
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 0.12rem;
    }
    .compact-stat-highlight .compact-stat-sub {
        color: #E2E8F0;
    }
    .profile-card {
        background: linear-gradient(180deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 1.5rem 1.25rem;
        text-align: center;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
        margin-bottom: 0.75rem;
    }
    .avatar-circle {
        width: 68px;
        height: 68px;
        border-radius: 50%;
        margin: 0 auto 0.85rem auto;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        font-weight: 700;
        color: #FFFFFF;
        box-shadow: 0 4px 12px rgba(30, 58, 138, 0.35);
    }
    .member-avatar-img {
        width: 96px;
        height: 96px;
        border-radius: 50%;
        object-fit: cover;
        object-position: center 15%;
        margin: 0 auto 0.85rem auto;
        display: block;
        border: 3px solid #3B82F6;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.32);
    }
    .profile-name {
        font-size: 1.15rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.2rem;
    }
    .profile-role {
        font-size: 0.86rem;
        color: #CBD5E1;
        margin-bottom: 0.55rem;
    }
    .profile-tag {
        display: inline-block;
        background-color: rgba(59, 130, 246, 0.18);
        color: #93C5FD;
        border: 1px solid rgba(96, 165, 250, 0.38);
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .module-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-top: 4px solid #3B82F6;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
        margin-bottom: 0.75rem;
        min-height: 145px;
    }
    .module-card h3 {
        margin: 0 0 0.4rem 0;
        font-size: 1.05rem;
        color: #F8FAFC;
    }
    .module-card p {
        margin: 0;
        font-size: 0.9rem;
        color: #CBD5E1;
        line-height: 1.45;
    }
    .city-stat-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    }
    .city-stat-card-highlight {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        border: 1px solid #3B82F6;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        color: #F8FAFC;
        box-shadow: 0 4px 14px rgba(30, 58, 138, 0.25);
    }
    .city-stat-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #CBD5E1;
        margin-bottom: 0.25rem;
    }
    .city-stat-card-highlight .city-stat-label {
        color: #BFDBFE;
    }
    .city-stat-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .city-stat-card-highlight .city-stat-value {
        color: #60A5FA;
    }
    .route-banner {
        background-color: rgba(30, 58, 138, 0.35);
        border: 1px solid rgba(96, 165, 250, 0.4);
        border-radius: 10px;
        padding: 0.85rem 1.15rem;
        color: #F1F5F9;
        font-weight: 600;
        margin: 1rem 0 1.25rem 0;
    }
    .segment-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 0.5rem 1.1rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    }
    .segment-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.65rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        font-size: 0.94rem;
        color: #F1F5F9;
    }
    .segment-row:last-child {
        border-bottom: none;
    }
    .segment-dist {
        font-weight: 700;
        color: #60A5FA;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

VECTOR_OPERATIONS = [
    "Vector Addition (u + v)",
    "Vector Subtraction (u - v)",
    "Scalar Multiplication (c * u)",
    "Dot Product (u · v)",
    "Cross Product (u × v, 3D)",
    "Vector Magnitude (||u||)",
    "Angle Between Two Vectors (θ)",
    "Vector Projection (proj_v u)",
]

TRANSFORMATIONS = [
    "Rotation",
    "Scaling",
    "Reflection",
    "Shearing",
    "Translation",
]


def _render_vector_inputs(prefix: str, label: str, dim: int, defaults: tuple[float, float, float]) -> np.ndarray:
    """Render 2D or 3D numeric component inputs for a vector."""
    st.markdown(f"**{label}**")
    cols = st.columns(dim)
    axes = ("x", "y", "z")[:dim]
    values = []
    for idx, axis in enumerate(axes):
        with cols[idx]:
            val = st.number_input(
                f"{prefix}_{axis}",
                value=float(defaults[idx]),
                step=0.5,
                format="%.2f",
                key=f"vec_{prefix}_{axis}_{dim}",
            )
            values.append(val)
    return to_vector(values, expected_dim=dim)


def _init_vector_presets(dim: int) -> None:
    """Provide quick preset buttons that populate session state for vector inputs."""
    st.markdown("<div class='section-title'>Quick Presets</div>", unsafe_allow_html=True)
    pcols = st.columns(3)
    presets = {
        "Standard": ((3.0, 2.0, 1.0), (1.0, 4.0, 2.0)),
        "Orthogonal": ((3.0, 0.0, 0.0), (0.0, 4.0, 0.0)),
        "Opposite": ((2.0, -3.0, 1.0), (-2.0, 3.0, -1.0)),
    }
    for col, (name, (u_def, v_def)) in zip(pcols, presets.items()):
        with col:
            if st.button(name, use_container_width=True, key=f"preset_{name}_{dim}"):
                for idx, axis in enumerate(("x", "y", "z")[:dim]):
                    st.session_state[f"vec_u_{axis}_{dim}"] = float(u_def[idx])
                    st.session_state[f"vec_v_{axis}_{dim}"] = float(v_def[idx])
                st.rerun()


def render_vector_operations_menu() -> None:
    """Render Menu 1: Vector Operations and Visualization."""
    st.markdown(
        """
        <div class="page-header">
            <h2>📐 Vector Operations &amp; Visualization</h2>
            <p>Explore 2D and 3D vector algebra with exact symbolic formulas, numerical results, and interactive plots.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.05, 1.45], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown("<div class='section-title'>Operation &amp; Space</div>", unsafe_allow_html=True)

            operation = st.selectbox(
                "Select Vector Operation",
                VECTOR_OPERATIONS,
                key="selected_vector_op",
            )

            requires_3d = operation == "Cross Product (u × v, 3D)"
            if requires_3d:
                dim = 3
                st.markdown(
                    "<span class='badge-pill'>3D Mode Active — Cross Product is defined in ℝ³</span>",
                    unsafe_allow_html=True,
                )
            else:
                dim_choice = st.radio(
                    "Vector Space Dimension",
                    ["2D (ℝ²)", "3D (ℝ³)"],
                    horizontal=True,
                    key="vector_dim_choice",
                )
                dim = 2 if dim_choice.startswith("2D") else 3

            _init_vector_presets(dim)
            st.divider()

            u = _render_vector_inputs("u", "Vector u", dim, (3.0, 2.0, 1.0))

            needs_v = operation not in ("Scalar Multiplication (c * u)", "Vector Magnitude (||u||)")
            v = None
            scalar = 2.0

            if needs_v:
                st.write("")
                v = _render_vector_inputs("v", "Vector v", dim, (1.0, 4.0, 2.0))

            if operation == "Scalar Multiplication (c * u)":
                st.write("")
                scalar = st.number_input(
                    "Scalar c",
                    value=2.0,
                    step=0.5,
                    format="%.2f",
                    key="scalar_c_input",
                )

    with right_col:
        try:
            if operation == "Vector Addition (u + v)":
                assert v is not None
                res = vector_addition(u, v)
                m1, m2, m3 = st.columns(3)
                m1.metric("Result (u + v)", format_vector(res, 3))
                m2.metric("||u + v||", format_number(float(np.linalg.norm(res)), 4))
                m3.metric("Dimension", f"ℝ^{dim}")

                st.latex(
                    rf"\vec{{u}} + \vec{{v}} = {vector_to_latex(u)} + {vector_to_latex(v)} = {vector_to_latex(res)}"
                )
                fig = plot_addition(u, v, res)
                st.plotly_chart(fig, use_container_width=True)

            elif operation == "Vector Subtraction (u - v)":
                assert v is not None
                res = vector_subtraction(u, v)
                m1, m2, m3 = st.columns(3)
                m1.metric("Result (u - v)", format_vector(res, 3))
                m2.metric("Distance ||u - v||", format_number(float(np.linalg.norm(res)), 4))
                m3.metric("Dimension", f"ℝ^{dim}")

                st.latex(
                    rf"\vec{{u}} - \vec{{v}} = {vector_to_latex(u)} - {vector_to_latex(v)} = {vector_to_latex(res)}"
                )
                fig = plot_subtraction(u, v, res)
                st.plotly_chart(fig, use_container_width=True)

            elif operation == "Scalar Multiplication (c * u)":
                res = scalar_multiplication(scalar, u)
                orig_norm = float(np.linalg.norm(u))
                new_norm = float(np.linalg.norm(res))
                direction_note = (
                    "Same direction"
                    if scalar > 0
                    else ("Reversed direction" if scalar < 0 else "Zero vector")
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Result (c · u)", format_vector(res, 3))
                m2.metric("||c · u||", format_number(new_norm, 4), delta=f"from {format_number(orig_norm, 3)}")
                m3.metric("Orientation", direction_note)

                st.latex(
                    rf"{format_number(scalar)} \cdot {vector_to_latex(u)} = {vector_to_latex(res)}"
                )
                fig = plot_scalar_multiplication(u, scalar, res)
                st.plotly_chart(fig, use_container_width=True)

            elif operation == "Dot Product (u · v)":
                assert v is not None
                dot_val = dot_product(u, v)
                proj_vec = None
                if float(np.linalg.norm(v)) > 1e-10:
                    proj_vec = vector_projection(u, v).vector_projection

                relation = (
                    "Orthogonal (90°)"
                    if abs(dot_val) < 1e-10
                    else ("Acute (< 90°)" if dot_val > 0 else "Obtuse (> 90°)")
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Dot Product (u · v)", format_number(dot_val, 4))
                m2.metric("||u|| · ||v||", format_number(float(np.linalg.norm(u) * np.linalg.norm(v)), 4))
                m3.metric("Geometric Relation", relation)

                terms = " + ".join(
                    f"({format_number(float(a))})({format_number(float(b))})" for a, b in zip(u, v)
                )
                st.latex(rf"\vec{{u}} \cdot \vec{{v}} = {terms} = {format_number(dot_val, 4)}")
                fig = plot_dot_product(u, v, dot_val, proj_vec)
                st.plotly_chart(fig, use_container_width=True)

            elif operation == "Cross Product (u × v, 3D)":
                assert v is not None
                cp = cross_product(u, v)
                m1, m2, m3 = st.columns(3)
                m1.metric("Result (u × v)", format_vector(cp.result, 3))
                m2.metric("Parallelogram Area ||u × v||", format_number(cp.parallelogram_area, 4))
                m3.metric("Triangle Area", format_number(cp.triangle_area, 4))

                st.latex(
                    rf"\vec{{u}} \times \vec{{v}} = {vector_to_latex(u)} \times {vector_to_latex(v)} = {vector_to_latex(cp.result)}"
                )
                if cp.is_collinear:
                    st.info("Vectors u and v are collinear (parallel or zero), so their cross product is the zero vector.")
                else:
                    st.caption(
                        f"Orthogonality check: (u × v) · u = {format_number(cp.dot_with_u, 6)}, "
                        f"(u × v) · v = {format_number(cp.dot_with_v, 6)}"
                    )
                fig = plot_cross_product(u, v, cp.result)
                st.plotly_chart(fig, use_container_width=True)

            elif operation == "Vector Magnitude (||u||)":
                mag_res = vector_magnitude(u)
                m1, m2, m3 = st.columns(3)
                m1.metric("Magnitude ||u||", format_number(mag_res.magnitude, 4))
                m2.metric("Squared Norm ||u||²", format_number(mag_res.squared_magnitude, 4))
                m3.metric(
                    "Unit Vector û",
                    format_vector(mag_res.unit_vector, 3) if mag_res.unit_vector is not None else "Undefined (0)",
                )

                sq_terms = " + ".join(f"({format_number(float(val))})^2" for val in u)
                st.latex(
                    rf"\|\vec{{u}}\| = \sqrt{{{sq_terms}}} = \sqrt{{{format_number(mag_res.squared_magnitude, 4)}}} = {format_number(mag_res.magnitude, 4)}"
                )
                fig = plot_magnitude(u, mag_res.unit_vector)
                st.plotly_chart(fig, use_container_width=True)

            elif operation == "Angle Between Two Vectors (θ)":
                assert v is not None
                ang = angle_between_vectors(u, v)
                m1, m2, m3 = st.columns(3)
                m1.metric("Angle (Degrees)", f"{format_number(ang.degrees, 3)}°")
                m2.metric("Angle (Radians)", f"{format_number(ang.radians, 4)} rad")
                m3.metric("Classification", ang.classification)

                st.latex(
                    rf"\theta = \arccos\left(\frac{{\vec{{u}} \cdot \vec{{v}}}}{{\|\vec{{u}}\|\|\vec{{v}}\|}}\right) "
                    rf"= \arccos\left(\frac{{{format_number(ang.dot, 4)}}}{{{format_number(ang.norm_u, 4)} \cdot {format_number(ang.norm_v, 4)}}}\right) "
                    rf"= {format_number(ang.degrees, 3)}^\circ"
                )
                fig = plot_angle(u, v, ang.degrees)
                st.plotly_chart(fig, use_container_width=True)

            elif operation == "Vector Projection (proj_v u)":
                assert v is not None
                proj_res = vector_projection(u, v)
                m1, m2, m3 = st.columns(3)
                m1.metric("proj_v(u)", format_vector(proj_res.vector_projection, 3))
                m2.metric("Scalar Projection", format_number(proj_res.scalar_projection, 4))
                m3.metric("Orthogonal u_⊥", format_vector(proj_res.orthogonal_component, 3))

                st.latex(
                    rf"\operatorname{{proj}}_{{\vec{{v}}}}\vec{{u}} = \frac{{\vec{{u}} \cdot \vec{{v}}}}{{\|\vec{{v}}\|^2}}\vec{{v}} "
                    rf"= {format_number(proj_res.scale_factor, 4)}\,{vector_to_latex(v)} "
                    rf"= {vector_to_latex(proj_res.vector_projection)}"
                )
                fig = plot_projection(u, v, proj_res.vector_projection, proj_res.orthogonal_component)
                st.plotly_chart(fig, use_container_width=True)

        except ValueError as exc:
            st.warning(f"Cannot compute operation: {exc}")


def _load_source_image() -> tuple[Image.Image, str]:
    """Allow the user to upload an image or pick a built-in sample image."""
    with st.container(border=True):
        st.markdown("<div class='section-title'>1. Image Input</div>", unsafe_allow_html=True)

        source_mode = st.radio(
            "Image Source",
            ["Upload Image", "Use Built-in Sample Image"],
            horizontal=True,
            key="img_source_mode",
        )

        if source_mode == "Upload Image":
            uploaded = st.file_uploader(
                "Upload PNG, JPG, JPEG, WEBP, or BMP image",
                type=["png", "jpg", "jpeg", "webp", "bmp"],
                key="uploaded_image_file",
            )
            if uploaded is not None:
                try:
                    raw_img = Image.open(uploaded)
                    working = prepare_working_image(raw_img)
                    if working.size != raw_img.size:
                        st.caption(
                            f"Resized from {raw_img.size[0]}×{raw_img.size[1]} to "
                            f"{working.size[0]}×{working.size[1]} px for smooth real-time transformation."
                        )
                    return working, f"Uploaded ({uploaded.name})"
                except (UnidentifiedImageError, OSError) as exc:
                    st.error(f"Could not read uploaded file as an image: {exc}")

            st.info("Upload an image above, or preview right away with the default sample image.")
            sample = create_sample_image("Geometric Grid & Arrow")
            return sample, "Default Sample (Geometric Grid & Arrow)"

        sample_choice = st.selectbox(
            "Choose Sample Image",
            ["Geometric Grid & Arrow", "Isometric Cube"],
            key="sample_image_choice",
        )
        sample = create_sample_image(sample_choice)
        return sample, f"Sample ({sample_choice})"


def render_geometric_transformations_menu() -> None:
    """Render Menu 2: Geometric Transformations on uploaded or sample images."""
    st.markdown(
        """
        <div class="page-header">
            <h2>🖼️ Geometric Transformations</h2>
            <p>Upload any image and apply 2D affine matrix transformations: Rotation, Scaling, Reflection, Shearing, and Translation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ctrl_col, display_col = st.columns([1.0, 1.65], gap="large")

    with ctrl_col:
        source_img, source_label = _load_source_image()

        with st.container(border=True):
            st.markdown("<div class='section-title'>2. Transformation Controls</div>", unsafe_allow_html=True)

            transform_type = st.selectbox(
                "Select Geometric Transformation",
                TRANSFORMATIONS,
                key="selected_transform_type",
            )

            show_frame = st.checkbox(
                "Show Cartesian axes & original image frame",
                value=True,
                help="Displays the reference coordinate axes and dashed original border so translations, scaling, and shears are clearly visible.",
            )

            matrix = np.eye(3, dtype=np.float64)
            params: dict[str, str] = {}
            formula_latex = ""
            description = ""

            if transform_type == "Rotation":
                angle_deg = st.slider(
                    "Rotation Angle θ (degrees, counterclockwise)",
                    min_value=-180.0,
                    max_value=180.0,
                    value=45.0,
                    step=1.0,
                    key="rot_angle_slider",
                )
                matrix = build_rotation_matrix(angle_deg)
                params = {
                    "Transformation": "Rotation",
                    "Angle (θ)": f"{format_number(angle_deg, 2)}° ({format_number(math.radians(angle_deg), 4)} rad)",
                    "Direction": "Counterclockwise" if angle_deg >= 0 else "Clockwise",
                }
                formula_latex = (
                    r"R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ "
                    r"\sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix}"
                )
                description = f"Rotates every point around the image center by θ = {format_number(angle_deg, 2)}°."

            elif transform_type == "Scaling":
                uniform = st.checkbox("Lock uniform scaling (sx = sy)", value=False, key="scale_uniform")
                sx = st.slider(
                    "Horizontal Scale (sx)",
                    min_value=0.25,
                    max_value=2.50,
                    value=1.40,
                    step=0.05,
                    key="scale_sx_slider",
                )
                if uniform:
                    sy = sx
                    st.caption(f"Vertical Scale (sy) locked to {format_number(sy, 2)}")
                else:
                    sy = st.slider(
                        "Vertical Scale (sy)",
                        min_value=0.25,
                        max_value=2.50,
                        value=0.80,
                        step=0.05,
                        key="scale_sy_slider",
                    )
                matrix = build_scaling_matrix(sx, sy)
                params = {
                    "Transformation": "Scaling",
                    "Horizontal Scale (sx)": f"{format_number(sx, 2)}×",
                    "Vertical Scale (sy)": f"{format_number(sy, 2)}×",
                }
                formula_latex = (
                    r"S(s_x, s_y) = \begin{bmatrix} s_x & 0 & 0 \\ "
                    r"0 & s_y & 0 \\ 0 & 0 & 1 \end{bmatrix}"
                )
                description = f"Scales coordinates horizontally by {format_number(sx, 2)} and vertically by {format_number(sy, 2)}."

            elif transform_type == "Reflection":
                refl_mode = st.selectbox(
                    "Reflection Axis / Line",
                    [
                        "X-axis (y -> -y)",
                        "Y-axis (x -> -x)",
                        "Origin (x -> -x, y -> -y)",
                        "Line y = x",
                        "Line y = -x",
                    ],
                    key="refl_mode_select",
                )
                matrix = build_reflection_matrix(refl_mode)
                params = {
                    "Transformation": "Reflection",
                    "Mirror Line": refl_mode,
                }
                formula_latex = (
                    r"M_{\text{refl}} = \begin{bmatrix} r_{11} & r_{12} & 0 \\ "
                    r"r_{21} & r_{22} & 0 \\ 0 & 0 & 1 \end{bmatrix}"
                )
                description = f"Reflects the image across {refl_mode}."

            elif transform_type == "Shearing":
                shx = st.slider(
                    "Horizontal Shear (sh_x)",
                    min_value=-1.20,
                    max_value=1.20,
                    value=0.45,
                    step=0.05,
                    key="shear_x_slider",
                )
                shy = st.slider(
                    "Vertical Shear (sh_y)",
                    min_value=-1.20,
                    max_value=1.20,
                    value=0.00,
                    step=0.05,
                    key="shear_y_slider",
                )
                matrix = build_shearing_matrix(shx, shy)
                params = {
                    "Transformation": "Shearing",
                    "Horizontal Shear (sh_x)": format_number(shx, 2),
                    "Vertical Shear (sh_y)": format_number(shy, 2),
                }
                formula_latex = (
                    r"H(sh_x, sh_y) = \begin{bmatrix} 1 & sh_x & 0 \\ "
                    r"sh_y & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix}"
                )
                description = (
                    f"Applies linear shear with horizontal factor sh_x = {format_number(shx, 2)} "
                    f"and vertical factor sh_y = {format_number(shy, 2)}."
                )

            elif transform_type == "Translation":
                tx = st.slider(
                    "Horizontal Shift tx (px, + right / - left)",
                    min_value=-240,
                    max_value=240,
                    value=80,
                    step=5,
                    key="trans_tx_slider",
                )
                ty = st.slider(
                    "Vertical Shift ty (px, + up / - down)",
                    min_value=-240,
                    max_value=240,
                    value=50,
                    step=5,
                    key="trans_ty_slider",
                )
                matrix = build_translation_matrix(tx, ty)
                params = {
                    "Transformation": "Translation",
                    "Horizontal Shift (tx)": f"{tx} px",
                    "Vertical Shift (ty)": f"{ty} px",
                }
                formula_latex = (
                    r"T(t_x, t_y) = \begin{bmatrix} 1 & 0 & t_x \\ "
                    r"0 & 1 & t_y \\ 0 & 0 & 1 \end{bmatrix}"
                )
                description = f"Translates the image by ({tx}, {ty}) pixels in Cartesian coordinates."

    with display_col:
        try:
            result = apply_homogeneous_transform(
                source_img,
                matrix,
                parameter_summary=params,
                description=description,
                show_reference_frame=show_frame,
            )

            param_card_col, matrix_card_col = st.columns([1.0, 1.2], gap="medium")

            with param_card_col:
                with st.container(border=True):
                    st.markdown("<div class='section-title'>Transformation Parameters</div>", unsafe_allow_html=True)
                    for key, val in result.parameter_summary.items():
                        st.write(f"**{key}:** {val}")
                    st.write(f"**Source:** {source_label}")
                    st.write(
                        f"**Determinant det(M):** {format_number(result.determinant, 4)} "
                        f"*(area scale factor)*"
                    )
                    st.caption(result.description)

            with matrix_card_col:
                with st.container(border=True):
                    st.markdown("<div class='section-title'>Transformation Matrix (Homogeneous 3×3)</div>", unsafe_allow_html=True)
                    st.latex(
                        rf"M = {matrix_to_latex(result.homogeneous_matrix, 3)}"
                    )
                    with st.expander("Symbolic form & 2×2 linear submatrix"):
                        st.latex(formula_latex)
                        st.latex(rf"A_{{2\times 2}} = {matrix_to_latex(result.linear_matrix, 3)}")

            img_col1, img_col2 = st.columns(2, gap="medium")
            with img_col1:
                with st.container(border=True):
                    st.markdown(
                        f"<div class='section-title'>Original Image ({source_img.size[0]}×{source_img.size[1]} px)</div>",
                        unsafe_allow_html=True,
                    )
                    st.image(source_img, use_container_width=True)

            with img_col2:
                with st.container(border=True):
                    st.markdown(
                        f"<div class='section-title'>Transformed Image ({result.output_size[0]}×{result.output_size[1]} px)</div>",
                        unsafe_allow_html=True,
                    )
                    st.image(result.transformed_image, use_container_width=True)
                    st.download_button(
                        label="Download Transformed PNG",
                        data=image_to_png_bytes(result.transformed_image),
                        file_name=f"transformed_{transform_type.lower()}.png",
                        mime="image/png",
                        use_container_width=True,
                    )

        except ValueError as exc:
            st.error(f"Transformation Error: {exc}")


def _navigate_to(page_name: str) -> None:
    """Callback to switch active menu in sidebar navigation."""
    st.session_state["main_menu_nav"] = page_name


def _load_member_photo_data_uri(filename: str) -> str | None:
    """Load a member photo from assets/members as a base64 data URI."""
    photo_path = Path(__file__).resolve().parent / "assets" / "members" / filename
    if not photo_path.is_file():
        return None
    encoded = base64.b64encode(photo_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def render_home_page() -> None:
    """Render the default Home Page introducing the project and group members."""
    st.markdown(
        """
        <div class="page-header">
            <h2>📐 Linear Algebra Final Project</h2>
            <p>Interactive laboratory for 2D/3D Vector Algebra, Affine Image Transformations, and Java Road Network Routing.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("<div class='section-title'>Project Overview</div>", unsafe_allow_html=True)
        st.write(
            "Welcome to **Linear Algebra Studio**. Explore core linear algebra concepts through live symbolic "
            "equations, exact numerical calculations, and interactive 2D/3D visualizations across three modules."
        )

    st.markdown("### Group Members")
    members = [
        {
            "name": "Grasya Tiara Lahutung",
            "initials": "G",
            "gradient": "linear-gradient(135deg, #1E3A8A, #3B82F6)",
            "student_id": "004202500016",
            "photo": "grasya.jpg",
        },
        {
            "name": "Meinissa Husna Salamah",
            "initials": "M",
            "gradient": "linear-gradient(135deg, #0F766E, #14B8A6)",
            "student_id": "004202500072",
            "photo": "meinissa.jpg",
        },
        {
            "name": "Ravif Ahmad Falah",
            "initials": "R",
            "gradient": "linear-gradient(135deg, #6D28D9, #8B5CF6)",
            "student_id": "004202500067",
            "photo": "ravif.jpg",
        },
    ]

    m_cols = st.columns(3, gap="medium")
    for col, member in zip(m_cols, members):
        with col:
            photo_uri = _load_member_photo_data_uri(member["photo"])
            if photo_uri:
                avatar_html = (
                    f'<img src="{photo_uri}" alt="{member["name"]}" class="member-avatar-img" />'
                )
            else:
                avatar_html = (
                    f'<div class="avatar-circle" style="background: {member["gradient"]};">'
                    f'{member["initials"]}</div>'
                )
            st.markdown(
                f"""
                <div class="profile-card">
                    {avatar_html}
                    <div class="profile-name">{member['name']}</div>
                    <span class="profile-tag">Student ID: {member['student_id']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown("### Explore Interactive Modules")
    mod_cols = st.columns(3, gap="medium")

    modules = [
        (
            "Vector Operations & Visualization",
            "Compute addition, subtraction, scalar multiplication, dot product, 3D cross product, magnitude, angle, and projection in 2D and 3D.",
            "Open Vector Operations",
            "nav_btn_vec",
        ),
        (
            "Geometric Transformations",
            "Upload any image or use built-in samples to apply Rotation, Scaling, Reflection, Shearing, and Translation with live 3×3 matrices.",
            "Open Geometric Transformations",
            "nav_btn_geo",
        ),
        (
            "Vector Visualization Between Cities",
            "Find the shortest road route across 39 cities in Java on an interactive Leaflet map with segment distances and displacement vectors.",
            "Open City Vector Map",
            "nav_btn_city",
        ),
    ]

    for col, (title, desc, btn_label, btn_key) in zip(mod_cols, modules):
        with col:
            st.markdown(
                f"""
                <div class="module-card">
                    <h3>{title}</h3>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                btn_label,
                key=btn_key,
                use_container_width=True,
                on_click=_navigate_to,
                args=(title,),
            )


def _swap_cities() -> None:
    """Swap starting and destination city selections in session state."""
    c1 = st.session_state.get("city_origin_select", "Jakarta")
    c2 = st.session_state.get("city_dest_select", "Semarang")
    st.session_state["city_origin_select"] = c2
    st.session_state["city_dest_select"] = c1


def render_city_vectors_menu() -> None:
    """Render Menu 4: Clean navigation-style Vector Visualization Between Cities in Java."""
    st.markdown(
        """
        <div class="page-header">
            <h2>🧭 Route &amp; Vector Navigator — Java</h2>
            <p>Shortest road-network path (OSRM highway geometry) compared against the straight 2D net displacement vector (Δx, Δy).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    city_names = sorted(JAVA_CITIES.keys())
    default_start_idx = city_names.index("Jakarta")
    default_dest_idx = city_names.index("Semarang")

    ctrl_col, map_col = st.columns([0.92, 2.08], gap="medium")

    with ctrl_col:
        with st.container(border=True):
            st.markdown("<div class='section-title'>Route Controls</div>", unsafe_allow_html=True)

            icon_col, inputs_col, swap_col = st.columns([0.22, 1.45, 0.38], gap="small")
            with icon_col:
                st.markdown(
                    """
                    <div class="route-connector">
                        <div class="dot-start"></div>
                        <div class="connector-line"></div>
                        <div class="dot-end"></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with inputs_col:
                city1 = st.selectbox(
                    "Starting City",
                    city_names,
                    index=default_start_idx,
                    key="city_origin_select",
                )
                city2 = st.selectbox(
                    "Destination City",
                    city_names,
                    index=default_dest_idx,
                    key="city_dest_select",
                )
            with swap_col:
                st.write("")
                st.write("")
                st.button(
                    "⇅",
                    key="swap_cities_btn",
                    help="Swap Starting and Destination Cities",
                    use_container_width=True,
                    on_click=_swap_cities,
                )

            show_network = st.checkbox(
                "Show network connections (schematic)",
                value=False,
                key="city_show_network",
            )

            st.button(
                "🔍 Find Shortest Route",
                type="primary",
                key="find_route_btn",
                use_container_width=True,
            )

            st.caption(
                f"{len(JAVA_CITIES)} cities · {len(ROAD_CONNECTIONS)} connections · "
                "Blue = road route, dashed orange = net vector (Δx, Δy)."
            )

    if city1 == city2:
        with map_col:
            st.warning("Please select two different cities to compute the shortest route.")
            city_map = build_city_route_map(route=None, show_network=show_network)
            st_folium(city_map, width=None, height=390, returned_objects=[])
        return

    route = find_shortest_route(city1, city2)
    waypoints = tuple(JAVA_CITIES[c] for c in route.path)
    road_geom, used_osrm = fetch_osrm_route_geometry(waypoints)

    with map_col:
        city_map = build_city_route_map(
            route=route,
            show_network=show_network,
            road_geometry=road_geom,
        )
        st_folium(city_map, width=None, height=390, returned_objects=[])

    # Compact rounded summary metric cards right below the map so everything fits in one viewport
    s1, s2, s3, s4 = st.columns(4, gap="small")
    with s1:
        st.markdown(
            f"""
            <div class="compact-stat-highlight">
                <div class="compact-stat-label">🛣️ Shortest Road</div>
                <div class="compact-stat-value">{route.total_distance_km:.1f} km</div>
                <div class="compact-stat-sub">{route.origin_city} → {route.destination_city}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"""
            <div class="compact-stat-card">
                <div class="compact-stat-label">📐 Net Vector (Δx, Δy)</div>
                <div class="compact-stat-value">({route.net_displacement_km[0]:.1f}, {route.net_displacement_km[1]:.1f}) km</div>
                <div class="compact-stat-sub">Bearing: {route.direction_angle_deg:.1f}°</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f"""
            <div class="compact-stat-card">
                <div class="compact-stat-label">📏 Straight-Line ||d||</div>
                <div class="compact-stat-value">{route.straight_line_km:.1f} km</div>
                <div class="compact-stat-sub">Ratio: {route.total_distance_km / route.straight_line_km:.2f}× road</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s4:
        geom_label = "OSRM Highway" if used_osrm else "Schematic Fallback"
        st.markdown(
            f"""
            <div class="compact-stat-card">
                <div class="compact-stat-label">📍 Route Stops</div>
                <div class="compact-stat-value">{len(route.path)} cities</div>
                <div class="compact-stat-sub">{len(route.segments)} segments · {geom_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    route_chain = " → ".join(route.path)
    st.markdown(
        f"<div class='route-banner'>🛣️ Shortest Route: {route_chain}</div>",
        unsafe_allow_html=True,
    )

    left_res, right_res = st.columns([0.9, 1.3], gap="medium")
    with left_res:
        with st.container(border=True):
            st.markdown("<div class='section-title'>Cities Passed Through</div>", unsafe_allow_html=True)
            for idx, city in enumerate(route.path, start=1):
                suffix = " *(start)*" if idx == 1 else (" *(destination)*" if idx == len(route.path) else "")
                st.write(f"{idx}. {city}{suffix}")

    with right_res:
        with st.container(border=True):
            st.markdown("<div class='section-title'>Distance Per Segment</div>", unsafe_allow_html=True)
            rows_html = "".join(
                f"<div class='segment-row'><span>{seg.from_city} → {seg.to_city}</span>"
                f"<span class='segment-dist'>{seg.distance_km:.1f} km</span></div>"
                for seg in route.segments
            )
            st.markdown(rows_html, unsafe_allow_html=True)

    with st.expander("Linear Algebra Vector Displacement Breakdown"):
        st.latex(
            rf"\vec{{d}}_{{\text{{net}}}} = \sum_{{i=1}}^{{{len(route.segments)}}} \vec{{d}}_i "
            rf"= {vector_to_latex(route.net_displacement_km, 2)}\;\text{{km}}"
        )
        seg_table = [
            {
                "Segment": f"{seg.from_city} → {seg.to_city}",
                "Road Distance (km)": round(seg.distance_km, 1),
                "Δx East (km)": round(float(seg.displacement_km[0]), 2),
                "Δy North (km)": round(float(seg.displacement_km[1]), 2),
            }
            for seg in route.segments
        ]
        st.dataframe(seg_table, hide_index=True, use_container_width=True)


def main() -> None:
    with st.sidebar:
        st.markdown("## 📐 Linear Algebra Studio")
        st.caption("Interactive Final Project Workspace")
        st.divider()
        menu = st.radio(
            "Main Menu",
            [
                "Home",
                "Vector Operations & Visualization",
                "Geometric Transformations",
                "Vector Visualization Between Cities",
            ],
            key="main_menu_nav",
        )
        st.divider()
        if menu == "Home":
            st.markdown(
                """
                **Group Members**
                - Grasya Tiara Lahutung
                - Meinissa Husna Salamah
                - Ravif Ahmad Falah
                """
            )
        elif menu == "Vector Operations & Visualization":
            st.markdown(
                """
                **Included Operations**
                - Vector Addition & Subtraction
                - Scalar Multiplication
                - Dot Product & Angle
                - Cross Product (3D)
                - Vector Magnitude & Projection
                """
            )
        elif menu == "Geometric Transformations":
            st.markdown(
                """
                **Included Transformations**
                - Rotation
                - Scaling
                - Reflection
                - Shearing
                - Translation
                """
            )
        else:
            st.markdown(
                """
                **Java Road Network**
                - 39 cities across Java
                - 55 road connections
                - Shortest-path & segment breakdown
                - Vector displacement analysis
                """
            )
        st.divider()
        st.caption("Coordinate convention: Cartesian (+x right, +y up).")

    if menu == "Home":
        render_home_page()
    elif menu == "Vector Operations & Visualization":
        render_vector_operations_menu()
    elif menu == "Geometric Transformations":
        render_geometric_transformations_menu()
    else:
        render_city_vectors_menu()


if __name__ == "__main__":
    main()
