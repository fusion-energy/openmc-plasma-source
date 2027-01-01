"""Sphinx configuration for the openmc-plasma-source documentation."""

import openmc_plasma_source

project = "openmc-plasma-source"
copyright = "openmc-plasma-source contributors"
author = "openmc-plasma-source contributors"
# without the commit of a development version
version = release = openmc_plasma_source.__version__.split("+")[0]

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
]
exclude_patterns = ["_build"]

myst_enable_extensions = ["colon_fence", "dollarmath"]
myst_heading_anchors = 3

# The code of the pages runs when they are built, and an error stops the build
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_timeout = 120
nb_merge_streams = True

html_theme = "sphinx_book_theme"
html_title = "openmc-plasma-source"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sphinx = False
html_theme_options = {
    "repository_url": "https://github.com/fusion-energy/openmc-plasma-source",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "show_navbar_depth": 2,
    "navbar_persistent": [],  # the sidebar has the search already
}

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "openmc": ("https://docs.openmc.org/en/stable/", None),
}
