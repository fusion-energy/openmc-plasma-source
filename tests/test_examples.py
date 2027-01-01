"""Runs the example scripts and the Python code of the README"""

import os
import re
import subprocess
import sys
from pathlib import Path

import openmc
import pytest

ROOT = Path(__file__).parents[1]
ENVIRONMENT = {**os.environ, "MPLBACKEND": "Agg"}
# runs a script with plotly figures made but not opened in a browser
RUNNER = """
import runpy, sys
import plotly.io
plotly.io.show = lambda figure, *args, **kwargs: figure.to_json()
sys.argv = sys.argv[1:]  # as if the script was started on its own
runpy.run_path(sys.argv[0], run_name="__main__")
"""
HAS_STELLARATOR = hasattr(openmc, "StellaratorSource")


def run(script, folder):
    result = subprocess.run(
        [sys.executable, "-c", RUNNER, str(script)],
        cwd=folder,
        env=ENVIRONMENT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "script", sorted((ROOT / "examples").glob("*.py")), ids=lambda path: path.stem
)
def test_example(script, tmp_path):
    if "stellarator" in script.stem and not HAS_STELLARATOR:
        pytest.skip("needs openmc.StellaratorSource")
    run(script, tmp_path)


def test_readme(tmp_path):
    """The blocks follow each other, so they run as one script"""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
    assert blocks
    # the files of an equilibrium are the user's own
    blocks = [block for block in blocks if "wout_plasma.nc" not in block]
    if not HAS_STELLARATOR:
        blocks = [block for block in blocks if "stellarator_source" not in block]
    script = tmp_path / "readme.py"
    script.write_text("\n".join(blocks), encoding="utf-8")
    run(script, tmp_path)
