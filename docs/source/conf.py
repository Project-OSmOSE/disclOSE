# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from importlib import metadata

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "disclose"
copyright = "OSmOSE"
author = "OSmOSE"
release = metadata.version("disclose")

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ["sphinx.ext.autodoc", "myst_nb", "sphinx_copybutton"]

templates_path = ["_templates"]
exclude_patterns = []
nb_execution_raise_on_error = True  # fail the build if a notebook fails
autoclass_content = "both"


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_book_theme"
html_logo = "../logo/osmose_small.png"
html_title = "disclose"

html_theme_options = {
    "repository_url": "https://github.com/Project-OSmOSE/disclOSE",
    "use_repository_button": True,
}
