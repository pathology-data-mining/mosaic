"""Golden-value regression tests: pin Aeon and Paladin outputs numerically.

Every other e2e check only asks whether results are *plausible* (e.g. HGSOC in
the top 3). These tests compare the actual numbers against values recorded in
tests/e2e/golden/<case>.json, so a change to torch, timm, Mussel, the model
weights or the pipeline that shifts results fails loudly.

Public TCGA slides are downloaded from GDC on first use (cached under
~/.cache/mosaic-e2e). Cases marked "local" use internal slides and are skipped
where those files are not available.

Run on a GPU node (same CLI path and data/ setup as test_cli_e2e.py):
    pytest tests/e2e/test_golden.py --e2e -v
After an intended change, re-record and review the diff:
    pytest tests/e2e/test_golden.py --e2e --update-golden
"""

import json
import math
import subprocess
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

GOLDEN_DIR = Path(__file__).parent / "golden"
CACHE = Path.home() / ".cache" / "mosaic-e2e"
GDC_DATA = "https://api.gdc.cancer.gov/data"
CLI_TIMEOUT = 1800

# Aeon confidences and Paladin probabilities must match to this tolerance.
# Runs are deterministic on one machine; the slack covers GPU-model/driver
# float differences.
ATOL = 2e-3

CASES = {
    # TCGA-57-1582 (ovarian): Aeon + full HGSOC panel, both weight settings
    "tcga_ov_ats": {
        "gdc_uuid": "ac4a38b8-d5af-4ec0-9a68-80f325ac3b7a",
        "args": [
            "--sex",
            "Female",
            "--site-type",
            "Primary",
            "--tissue-site",
            "Ovary",
            "--paladin-weights",
            "ats",
        ],
    },
    "tcga_ov_subtype": {
        "gdc_uuid": "ac4a38b8-d5af-4ec0-9a68-80f325ac3b7a",
        "args": [
            "--sex",
            "Female",
            "--site-type",
            "Primary",
            "--tissue-site",
            "Ovary",
            "--paladin-weights",
            "subtype",
        ],
    },
    # TCGA-AZ-4313 (colon), subtype given: Aeon skipped, MSI_TYPE gating
    "tcga_coad_known_subtype": {
        "gdc_uuid": "d65c5d21-6333-4a9e-9a2a-139a122a3c8a",
        "args": [
            "--cancer-subtype",
            "COAD",
            "--site-type",
            "Primary",
            "--tissue-site",
            "Colon",
            "--segmentation-config",
            "TCGA",
        ],
    },
    # Internal slide with >20,000 tiles: exercises seeded tile subsampling
    "internal_881837_large": {
        "local_path": "/gpfs/cdsi_ess/home/limr/repos/mosaic/test_slides/881837.svs",
        "args": ["--sex", "Male", "--site-type", "Primary", "--tissue-site", "Bladder"],
    },
}


def _slide_for(case: dict) -> Path:
    if "local_path" in case:
        path = Path(case["local_path"])
        if not path.exists():
            pytest.skip(f"internal slide not available: {path}")
        return path
    path = CACHE / f"{case['gdc_uuid']}.svs"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(f"{GDC_DATA}/{case['gdc_uuid']}", timeout=600) as r:
            tmp.write_bytes(r.read())
        tmp.rename(path)
    return path


def _run(slide: Path, args: list, out: Path) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "mosaic.gradio_app",
        "--slide-path",
        str(slide),
        "--output-dir",
        str(out),
        "--skip-model-download",
        *args,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=CLI_TIMEOUT)
    assert proc.returncode == 0, f"CLI failed:\n{proc.stderr[-4000:]}"
    stem = slide.stem
    result = {"aeon_top5": None, "paladin": {}}
    aeon_csv = out / f"{stem}_aeon_results.csv"
    if aeon_csv.exists():
        aeon = pd.read_csv(aeon_csv).sort_values("Confidence", ascending=False)
        result["aeon_top5"] = [
            [row["Cancer Subtype"], round(float(row["Confidence"]), 6)]
            for _, row in aeon.head(5).iterrows()
        ]
    paladin = pd.read_csv(out / f"{stem}_paladin_results.csv")
    result["paladin"] = {
        f"{r['Cancer Subtype']}|{r['Biomarker']}": (
            None if pd.isna(r["Prob. Present"]) else round(float(r["Prob. Present"]), 6)
        )
        for _, r in paladin.iterrows()
    }
    result["paladin_weights"] = sorted(set(paladin["Weights"]))
    return result


@pytest.mark.e2e
@pytest.mark.parametrize("name", list(CASES))
def test_golden(name, request, tmp_path):
    case = CASES[name]
    slide = _slide_for(case)
    got = _run(slide, case["args"], tmp_path)
    golden_path = GOLDEN_DIR / f"{name}.json"

    if request.config.getoption("--update-golden"):
        GOLDEN_DIR.mkdir(exist_ok=True)
        golden_path.write_text(json.dumps(got, indent=2, sort_keys=True) + "\n")
        pytest.skip(f"golden values written to {golden_path}")
    assert (
        golden_path.exists()
    ), f"no golden values for {name}; record them with --update-golden"
    want = json.loads(golden_path.read_text())

    # Aeon: same ranking of the top 5 and confidences within tolerance
    if want["aeon_top5"] is None:
        assert got["aeon_top5"] is None, "Aeon ran but golden says it is skipped"
    else:
        assert [c for c, _ in got["aeon_top5"]] == [c for c, _ in want["aeon_top5"]]
        for (c, g), (_, w) in zip(got["aeon_top5"], want["aeon_top5"]):
            assert math.isclose(g, w, abs_tol=ATOL), f"Aeon {c}: {g} vs golden {w}"

    # Paladin: same biomarkers, same weights, probabilities within tolerance
    assert set(got["paladin"]) == set(want["paladin"])
    assert got["paladin_weights"] == want["paladin_weights"]
    for key, w in want["paladin"].items():
        g = got["paladin"][key]
        assert (g is None) == (w is None), f"Paladin {key}: {g} vs golden {w}"
        if w is not None:
            assert math.isclose(g, w, abs_tol=ATOL), f"Paladin {key}: {g} vs golden {w}"
