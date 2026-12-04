"""The cache warm-up script must cover exactly the UI's example slides."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _ids(text):
    return re.findall(
        r'\["(TCGA-[0-9A-Z]{2}-[0-9A-Z]{4}-[0-9A-Z]{3}-[0-9A-Z]{2}-DX\d)"\]', text
    )


def test_warm_script_lists_the_ui_examples():
    app = (ROOT / "src/mosaic/ui/app.py").read_text()
    examples = _ids(app[app.index("gr.Examples(") :])[:6]
    script = (ROOT / "scripts/warm_tcga_examples.py").read_text()
    listed = re.findall(r'"(TCGA-[^"]+)",  #', script)
    assert examples and listed == examples
