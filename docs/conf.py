"""
Sphinx configuration for the polyequil documentation.

Pages are Markdown (MyST); the API reference is generated from the NumPy-style
docstrings by autodoc and napoleon, and the tutorial notebook is executed by
myst-nb at build time. Build with
``uv run --group docs sphinx-build -W docs docs/_build/html``.

Hong-Ye Wang
11/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import shutil
from importlib.metadata import version as _version
from pathlib import Path

# ============================================================
# PROJECT
# ============================================================

project = "polyequil"
author = "Andrea Aude, Sam Dawley, Hong-Ye Wang"
copyright = f"2026, {author}"
release = _version("polyequil")

DOCS = Path(__file__).resolve().parent
REPOSITORY = "https://github.com/sdawley1/polyequil"

# ============================================================
# EXTENSIONS
# ============================================================

extensions = [
    "myst_nb",  # MyST Markdown pages and executed notebooks
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.mermaid",
]

myst_enable_extensions = ["amsmath", "colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints = "description"
autosummary_generate = False  # tables only; the pages hold the automodules
napoleon_google_docstring = False
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "h5py": ("https://docs.h5py.org/en/stable", None),
}

# The prompt and output of a shell or Python session are not copied.
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

mermaid_light_theme = "neutral"
mermaid_dark_theme = "dark"
mermaid_height = "auto"

exclude_patterns = ["_build"]

# ============================================================
# TUTORIAL NOTEBOOK
# ============================================================

# The notebook lives in examples/ (committed without outputs, see
# tests/test_tutorial.py); a copy under docs/notebooks/ (git-ignored) is what
# myst-nb executes and renders, so the site shows every output and figure.
NOTEBOOK = DOCS.parent / "examples" / "tutorial.ipynb"
NOTEBOOK_COPY = DOCS / "notebooks" / "tutorial.ipynb"
NOTEBOOK_COPY.parent.mkdir(exist_ok=True)
if not NOTEBOOK_COPY.exists() or NOTEBOOK_COPY.read_bytes() != NOTEBOOK.read_bytes():
    shutil.copyfile(NOTEBOOK, NOTEBOOK_COPY)  # copy only on change: stable rebuilds

nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_timeout = 300
nb_merge_streams = True

# ============================================================
# OUTPUT
# ============================================================

html_theme = "furo"
html_title = f"polyequil {release}"
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]

# House colors: blue #1f4e9c and red #c0392b, lightened for the dark theme.
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": "#1f4e9c",
        "color-brand-content": "#1f4e9c",
        "color-brand-visited": "#1f4e9c",
        "color-admonition-title--note": "#1f4e9c",
        "color-admonition-title-background--note": "#e8eef8",
        "color-highlight-on-target": "#f9ebe9",
    },
    "dark_css_variables": {
        "color-brand-primary": "#8fb1ea",
        "color-brand-content": "#8fb1ea",
        "color-brand-visited": "#8fb1ea",
        "color-highlight-on-target": "#4a2420",
    },
    "source_repository": f"{REPOSITORY}/",
    "source_branch": "main",
    "source_directory": "docs/",
    "footer_icons": [
        {
            "name": "GitHub",
            "url": REPOSITORY,
            "html": (
                '<svg stroke="currentColor" fill="currentColor" stroke-width="0" '
                'viewBox="0 0 16 16"><path fill-rule="evenodd" d="M8 0C3.58 0 0 '
                "3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 "
                "0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94"
                "-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 "
                "1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 "
                "0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82"
                ".64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 "
                "2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 "
                "3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 "
                '.21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path>'
                "</svg>"
            ),
            "class": "",
        },
    ],
}
