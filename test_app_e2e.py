"""End-to-end Streamlit AppTest verification across Home and all three modules."""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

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


def test_home_page_is_default_and_shows_members_and_navigation():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert at.sidebar.radio(key="main_menu_nav").value == "Home"

    rendered_markdown = "\n".join(el.value for el in at.markdown)
    for expected in (
        "Grasya Tiara Lahutung",
        "004202500016",
        "Meinissa Husna Salamah",
        "004202500072",
        "Ravif Ahmad Falah",
        "004202500067",
        "data:image/jpeg;base64,",
    ):
        assert expected in rendered_markdown

    # Quick-launch button navigates from Home to City Vector Map
    at.button(key="nav_btn_city").click().run()
    assert not at.exception
    assert at.sidebar.radio(key="main_menu_nav").value == "Vector Visualization Between Cities"


def test_vector_operations_menu_all_ops_2d_and_3d():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.sidebar.radio(key="main_menu_nav").set_value("Vector Operations & Visualization").run()
    assert not at.exception

    for op in VECTOR_OPERATIONS:
        at.selectbox(key="selected_vector_op").select(op).run()
        assert not at.exception, f"Exception on operation {op}"
        assert len(at.metric) >= 3

        if op != "Cross Product (u × v, 3D)":
            at.radio(key="vector_dim_choice").set_value("3D (ℝ³)").run()
            assert not at.exception, f"Exception on 3D operation {op}"
            at.radio(key="vector_dim_choice").set_value("2D (ℝ²)").run()
            assert not at.exception


def test_vector_zero_edge_case_shows_warning_not_crash():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.sidebar.radio(key="main_menu_nav").set_value("Vector Operations & Visualization").run()
    at.selectbox(key="selected_vector_op").select("Angle Between Two Vectors (θ)").run()
    at.number_input(key="vec_u_x_2").set_value(0.0).run()
    at.number_input(key="vec_u_y_2").set_value(0.0).run()
    assert not at.exception
    assert len(at.warning) >= 1


def test_geometric_transformations_menu_all_five_transforms():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.sidebar.radio(key="main_menu_nav").set_value("Geometric Transformations").run()
    assert not at.exception

    at.radio(key="img_source_mode").set_value("Use Built-in Sample Image").run()
    assert not at.exception

    for tr in TRANSFORMATIONS:
        at.selectbox(key="selected_transform_type").select(tr).run()
        assert not at.exception, f"Exception on transformation {tr}"
        assert len(at.error) == 0, f"Unexpected error on {tr}"
        assert len(at.latex) >= 1, f"Missing LaTeX matrix display for {tr}"


def test_city_vectors_menu_displacement_and_same_city_warning():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.sidebar.radio(key="main_menu_nav").set_value("Vector Visualization Between Cities").run()
    assert not at.exception

    # Default Jakarta -> Semarang
    assert at.selectbox(key="city_origin_select").value == "Jakarta"
    assert at.selectbox(key="city_dest_select").value == "Semarang"
    rendered = "\n".join(el.value for el in at.markdown)
    assert "460.6 km" in rendered
    assert "Jakarta → Bekasi → Karawang → Cirebon → Tegal → Pekalongan → Semarang" in rendered

    # Swap button reverses route cleanly
    at.button(key="swap_cities_btn").click().run()
    assert not at.exception
    assert at.selectbox(key="city_origin_select").value == "Semarang"
    assert at.selectbox(key="city_dest_select").value == "Jakarta"

    # Selecting identical cities displays warning without error
    at.selectbox(key="city_dest_select").select("Semarang").run()
    assert not at.exception
    assert len(at.warning) >= 1
