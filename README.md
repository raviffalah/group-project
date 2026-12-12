# Linear Algebra Studio

An interactive **Linear Algebra Final Project** web application built with **Python**, **Streamlit**, **NumPy**, **Plotly**, and **Pillow**.

## Features

### 0. Home Page
- Introduces the **Linear Algebra Final Project** and showcases the group members (**Grasya**, **Meinisa**, and **Ravif**) in profile cards, with quick-launch navigation to all interactive modules.

### 1. Vector Operations & Visualization
Interactive 2D ($\mathbb{R}^2$) and 3D ($\mathbb{R}^3$) calculations with exact LaTeX formulas, numerical metrics, and interactive Plotly graphics:
- **Vector Addition** ($\vec{u} + \vec{v}$) with parallelogram tip-to-tail guide lines
- **Vector Subtraction** ($\vec{u} - \vec{v}$) with difference vector guide
- **Scalar Multiplication** ($c\vec{u}$) with magnitude and orientation readout
- **Dot Product** ($\vec{u} \cdot \vec{v}$) with geometric angle and orthogonal/acute/obtuse classification
- **Cross Product** ($\vec{u} \times \vec{v}$) in **3D**, displaying the orthogonal normal vector, spanned parallelogram mesh, parallelogram area, and triangle area
- **Vector Magnitude** ($\|\vec{u}\|$) with component breakdown and normalized unit vector $\hat{u}$
- **Angle Between Two Vectors** ($\theta$) in degrees and radians
- **Vector Projection** ($\operatorname{proj}_{\vec{v}}\vec{u}$) with scalar projection and orthogonal component $\vec{u}_\perp$

### 2. Geometric Transformations
Upload your own image (PNG, JPG, JPEG, WEBP, BMP) or test immediately with built-in sample images and apply 2D affine matrix transformations in centered Cartesian coordinates:
- **Rotation** (angle $\theta$)
- **Scaling** ($s_x, s_y$, with optional uniform scaling lock)
- **Reflection** (X-axis, Y-axis, Origin, $y = x$, $y = -x$)
- **Shearing** (horizontal $sh_x$, vertical $sh_y$)
- **Translation** (horizontal $t_x$, vertical $t_y$)

Each transformation displays:
- **Original Image**
- **Transformation Parameters** & determinant
- **Transformation Matrix** ($3 \times 3$ homogeneous affine matrix and $2 \times 2$ linear submatrix in LaTeX)
- **Transformed Image** (plus PNG download)

### 3. Vector Visualization Between Cities
Interactive 2D spatial displacement visualizer for major cities in Java (**Jakarta**, **Bandung**, **Semarang**, **Yogyakarta**, and **Surabaya**):
- Select origin and destination cities (with one-click swap and same-city validation)
- Computes displacement vector $\vec{d} = \vec{v}_2 - \vec{v}_1$, Euclidean magnitude $\|\vec{d}\|$, unit direction vector $\hat{d}$, and direction angle
- Interactive 2D Plotly coordinate map with optional position vectors from the origin $(0, 0)$

## Project Structure

```text
Linear Algebra/
├── .streamlit/
│   └── config.toml           # Theme & Streamlit server settings
├── .vscode/
│   └── settings.json         # VS Code Python & pytest settings
├── src/
│   ├── __init__.py
│   ├── city_vectors.py       # Java city displacement math & 2D Plotly map
│   ├── vector_math.py        # Pure NumPy/math vector operations
│   ├── vector_plots.py       # Interactive 2D/3D Plotly figures
│   └── image_transforms.py   # Homogeneous 3x3 affine image transforms
├── tests/
│   ├── test_city_vectors.py
│   ├── test_vector_math.py
│   ├── test_image_transforms.py
│   └── test_app_e2e.py       # End-to-end Streamlit AppTest suite
├── app.py                    # Main Streamlit entry point
├── requirements.txt          # Runtime dependencies
├── .gitignore
└── README.md
```

## Running Locally in Visual Studio Code

1. Open the `Linear Algebra` folder in **Visual Studio Code**.
2. Create and activate a virtual environment in the VS Code terminal:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Select the `.venv` Python interpreter in VS Code (`Ctrl+Shift+P` -> `Python: Select Interpreter`).
4. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
5. Run automated tests (requires `pytest`):
   ```bash
   pip install pytest
   pytest -v
   ```

## Uploading to GitHub

1. Initialize a Git repository inside the project folder (if not already initialized):
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Linear Algebra Studio"
   ```
2. Create a new repository on GitHub and push:
   ```bash
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```

## Deploying to Streamlit Community Cloud

1. Sign in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
2. Click **New app** and select your GitHub repository and branch (`main`).
3. Set **Main file path** to `app.py`.
4. Click **Deploy** — Streamlit Cloud will automatically install packages from `requirements.txt` and apply `.streamlit/config.toml`.
