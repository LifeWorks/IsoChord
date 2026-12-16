"""Public search assets are linked, readable, and valid JavaScript."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest


STATIC = Path(__file__).resolve().parents[1] / "webapp" / "static"


def test_public_search_assets():
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    references = re.findall(r'''\b(?:href|src)=["']([^"']+)["']''', index)
    assert {"app.js", "style.css"}.issubset(references)
    for name in ("index.html", "app.js", "style.css"):
        content = (STATIC / name).read_text(encoding="utf-8")
        assert content.strip(), name
        assert "gpu" not in content.lower(), name


def test_public_search_javascript_syntax():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for JavaScript syntax checking")
    subprocess.run([node, "--check", str(STATIC / "app.js")], check=True)


def _score_mode_source() -> str:
    src = (STATIC / "app.js").read_text(encoding="utf-8")
    m = re.search(r"^const scoreModeFor = \(info\) => \{\n.*?^\};\n", src, re.M | re.S)
    assert m, "scoreModeFor() not found in app.js"
    return m.group(0)


@pytest.mark.parametrize("info, expected", [
    ({"has_tmalign": False, "has_rescore3d": True}, "3d"),    # default MIT build
    ({"has_tmalign": False, "has_rescore3d": False}, "1d"),   # no 3D rescoring at all
    ({"has_tmalign": True, "has_rescore3d": True}, "3d"),     # TM-align build
    ({"has_tmalign": False}, "1d"),                           # older server, no has_rescore3d
    ({"has_tmalign": True}, "3d"),                            # older server with TM-align
    (None, "3d"),                                             # capabilities not loaded yet
])
def test_score_mode_follows_has_rescore3d(info, expected):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to evaluate scoreModeFor()")
    import json
    script = _score_mode_source() + f"process.stdout.write(scoreModeFor({json.dumps(info)}));\n"
    out = subprocess.run([node, "-e", script], check=True, capture_output=True, text=True).stdout
    assert out == expected
