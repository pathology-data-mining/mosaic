"""Fakes and page helpers for the browser tests (see conftest.py)."""

import csv
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# --------------------------------------------------------------------------
# Fake TCGA catalogue: the app's example IDs, plus what GDC would report.
# --------------------------------------------------------------------------
TCGA_SLIDES = {
    "TCGA-86-8074-01Z-00-DX1": ("Female", "Lung", "LUAD"),
    "TCGA-AZ-4313-01Z-00-DX1": ("Male", "Colon", "COAD"),  # not in the subtype map
    "TCGA-EJ-7123-01Z-00-DX1": ("Male", "Prostate", "PRAD"),
    "TCGA-G2-A2ES-01Z-00-DX1": ("Male", "Bladder", "BLCA"),
    "TCGA-HU-A4GJ-01Z-00-DX1": ("Male", "Stomach", "STAD"),
    "TCGA-EY-A1GK-01Z-00-DX1": ("Female", "Uterus", "UCEC"),
}
TCGA_UUIDS = {
    barcode: str(uuid.uuid5(uuid.NAMESPACE_URL, barcode)) for barcode in TCGA_SLIDES
}


class FakeAnalysis:
    """Stands in for ``analysis.analyze_slide``."""

    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self._hold = threading.Event()

    @contextmanager
    def hold(self):
        """Keep runs going until the block exits."""
        self._hold.set()
        try:
            yield
        finally:
            self._hold.clear()

    def __call__(self, slide_path, progress=None, **kwargs):
        name = Path(str(getattr(slide_path, "name", slide_path))).name
        self.calls.append({"slide": name, **kwargs})
        self.started.set()
        deadline = time.monotonic() + 120
        while self._hold.is_set() and time.monotonic() < deadline:
            if progress is not None:
                progress(0.5, desc="Fake analysis")  # raises on Cancel
            time.sleep(0.1)
        if progress is not None:
            progress(1.0, desc="Fake analysis done")
        name_map = kwargs.get("cancer_subtype_name_map") or {}
        subtype = kwargs.get("cancer_subtype") or "Unknown"
        return fake_results(name_map.get(subtype, subtype))


def fake_results(code):
    """Mask, Aeon and Paladin results shaped like the real ones."""
    if code in ("Unknown", "UNK", ""):
        aeon = pd.DataFrame(
            {"Confidence": [0.7, 0.2, 0.1]},
            index=pd.Index(["LUAD", "BLCA", "UNK"], name="Cancer Subtype"),
        )
        code = "LUAD"
    else:
        aeon = pd.DataFrame(
            {"Confidence": [1.0]}, index=pd.Index([code], name="Cancer Subtype")
        )
    paladin = pd.DataFrame(
        {
            "Cancer Subtype": [code, code],
            "Biomarker": ["EGFR", "KRAS"],
            "Prob. Present": [0.81, 0.12],
            "Weights": ["Pan-cancer (ATS)"] * 2,
        }
    )
    return Image.new("RGB", (64, 48), (200, 80, 120)), aeon, paladin


class Fakes:
    def __init__(self, root: Path):
        self.root = root
        self.analysis = FakeAnalysis()
        self.tcga_dir = root / "tcga"
        self.tcga_dir.mkdir()
        self.storage = root / "user_storage"
        self.storage.mkdir()
        self.fetches = []
        self.aggregated = []
        self._held = set()  # barcodes (or "*") whose fetch is held
        self.gdc_down = False  # fetches fail as when GDC resets connections

    @contextmanager
    def hold_fetches(self, *barcodes):
        """Keep the given slides' GDC fetches (all, if none given) downloading
        until released or the block exits. Yields ``release(barcode)``."""
        held = set(barcodes) or {"*"}
        self._held |= held

        def release(barcode):
            self._held.discard(barcode)

        try:
            yield release
        finally:
            self._held -= held

    def wait_for_fetch(self, barcode, timeout=20):
        """Wait until a fetch of ``barcode`` has started."""
        deadline = time.monotonic() + timeout
        while barcode not in self.fetches:
            assert time.monotonic() < deadline, f"no fetch of {barcode} started"
            time.sleep(0.05)

    def slide(self, name: str, content: bytes = b"fake slide") -> str:
        """A local slide file to upload."""
        path = self.root / "uploads" / uuid.uuid4().hex[:8] / name
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
        return str(path)

    # ---- TCGA ------------------------------------------------------------
    def _barcode(self, tcga_id: str) -> str:
        from mosaic.tcga import GDCNotFoundError

        for barcode, file_uuid in TCGA_UUIDS.items():
            if tcga_id.upper().startswith(barcode) or tcga_id.lower() == file_uuid:
                return barcode
        raise GDCNotFoundError(f"No slide found for '{tcga_id}'")

    def query_slide_uuid(self, barcode, token=None):
        return TCGA_UUIDS[self._barcode(barcode)]

    def fetch_slide(self, tcga_id, progress_callback=None, **_):
        barcode = self._barcode(tcga_id)
        file_uuid = TCGA_UUIDS[barcode]
        if self.gdc_down:
            from mosaic.tcga import GDCNetworkError

            raise GDCNetworkError(
                "Connection error after 5 attempts: Remote end closed connection"
            )
        self.fetches.append(barcode)
        deadline = time.monotonic() + 60
        while (
            "*" in self._held or barcode in self._held
        ) and time.monotonic() < deadline:
            time.sleep(0.05)
        path = self.tcga_dir / file_uuid / f"{barcode}.{file_uuid}.svs"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"fake tcga slide")
        if progress_callback is not None:
            progress_callback(1, 1)
        return path, file_uuid

    def get_case_metadata(self, file_uuid, supported_tissue_sites, **_):
        from mosaic.tcga import TCGAMetadata

        barcode = next(b for b, u in TCGA_UUIDS.items() if u == file_uuid)
        sex, site, subtype = TCGA_SLIDES[barcode]
        return TCGAMetadata(
            sex=sex,
            tissue_site=site if site in supported_tissue_sites else "Unknown",
            cancer_subtype=subtype,
            site_type="Primary",
            filename=f"{barcode}.{file_uuid}.svs",
        )

    # ---- multi-slide samples -----------------------------------------------
    def extract_slide_features(self, slide_path, progress=None, **_):
        if progress is not None:
            progress(1.0, desc="Fake extraction")
        mask = Image.new("RGB", (64, 48), (90, 160, 90))
        return mask, np.ones((4, 3)), np.zeros((4, 2))

    def aggregate_sample_features(self, features, coords, sample_ids):
        self.aggregated.append((sample_ids[0], len(features)))
        return {sample_ids[0]: (np.concatenate(features), None)}

    def run_inference_from_features(self, cancer_subtype=None, **kwargs):
        name_map = kwargs.get("cancer_subtype_name_map") or {}
        _, aeon, paladin = fake_results(name_map.get(cancer_subtype, cancer_subtype))
        return aeon, paladin


# --------------------------------------------------------------------------
# Page helpers
# --------------------------------------------------------------------------
_READ_TABLE_JS = """(elemId) => {
    const block = document.getElementById(elemId);
    if (!block) return null;
    // Gradio renders a hidden one-row sizing table next to the real one.
    const tables = [...block.querySelectorAll('table')];
    const best = tables.reduce((a, t) =>
        t.querySelectorAll('tbody tr').length >
        (a ? a.querySelectorAll('tbody tr').length : -1) ? t : a, null);
    return best ? [...best.querySelectorAll('tbody tr')]
        .map(tr => [...tr.querySelectorAll('td')].map(td => td.innerText.trim()))
        .filter(r => r.some(c => c)) : [];
}"""

# The form's settings before anything is chosen.
DEFAULT_SETTINGS = {
    "Site Type": "Primary",
    "Sex": "",
    "Tissue Site": "Unknown",
    "Cancer Subtype": "Unknown",
    "Segmentation Config": "Biopsy",
}


SETTINGS = ("Site Type", "Sex", "Tissue Site", "Cancer Subtype", "Segmentation Config")


class UI:
    """What a user does and sees, in Playwright terms."""

    def __init__(self, page, url, fakes):
        self.page = page
        self.url = url
        self.fakes = fakes

    def open(self, errors=None):
        """Open the app. A cold load on a busy machine can be slow, and the
        browser occasionally fails to fetch one of Gradio's lazily loaded
        component scripts ("Failed to fetch dynamically imported module");
        both are load problems, not app bugs, so the page is reloaded (up to
        twice) instead of failing the test. Errors after a clean load count."""
        errors = errors if errors is not None else []
        for attempt in range(3):
            errors.clear()
            self.page.goto(self.url)
            try:
                self.button("Analyze").wait_for(state="visible", timeout=60_000)
            except Exception:  # pylint: disable=broad-except
                if attempt == 2:
                    raise
                continue
            # Let the load events (session id, examples) settle.
            self.page.wait_for_timeout(1_000)
            if not any("dynamically imported module" in e for e in errors):
                return
        raise AssertionError(f"The app did not load cleanly: {errors}")

    # ---- locators ----------------------------------------------------------
    def button(self, name):
        # Gradio keeps hidden duplicates of some buttons; the last is the live one.
        return self.page.locator(f"button:text-is('{name}')").last

    def field(self, label):
        return self.page.get_by_label(label, exact=True)

    def id_box(self):
        # its accessible name also carries the info text, so no exact match
        return self.page.get_by_label("TCGA Slide ID").first

    # ---- actions -----------------------------------------------------------
    def upload(self, *paths):
        with self.page.expect_response(
            lambda r: "/gradio_api/upload" in r.url and r.request.method == "POST"
        ):
            self.page.locator('#slide-upload input[type="file"]').set_input_files(
                list(paths)
            )
        self.settle()

    def upload_settings_csv(self, path):
        self.page.locator('#settings-csv input[type="file"]').set_input_files(path)
        self.settle()

    def select(self, label, value):
        self.field(label).click()
        self.page.get_by_role("option", name=value, exact=True).click()
        self.settle(500)

    def tcga_mode(self):
        self.page.get_by_role("radio", name="Fetch from TCGA").check()
        self.settle(500)

    def upload_mode(self):
        self.page.get_by_role("radio", name="Upload Files").check()
        self.settle(500)

    def click_example(self, barcode):
        self.page.get_by_role("button", name=barcode).first.click()
        self.wait_fetched(barcode)

    def fetch(self, tcga_id):
        self.id_box().fill(tcga_id)
        self.button("Fetch Slide").click()

    def wait_fetched(self, barcode):
        self.page.wait_for_function(
            """(b) => [...document.querySelectorAll('textarea')].some(
                   t => t.value.includes('Slide fetched') && t.value.includes(b))""",
            arg=barcode,
        )
        self.settle()

    def analyze(self, wait=True):
        self.button("Analyze").click()
        if wait:
            self.wait_idle()

    def wait_running(self):
        self.button("Cancel").wait_for(state="visible")

    def wait_idle(self, timeout_ms=30_000):
        self.page.wait_for_timeout(500)
        self.button("Cancel").wait_for(state="hidden", timeout=timeout_ms)
        self.page.wait_for_function(
            "() => ![...document.querySelectorAll('button')].some("
            "b => b.innerText.trim() === 'Analyze' && b.disabled)",
            timeout=timeout_ms,
        )
        self.settle()

    def settle(self, ms=1_500):
        self.page.wait_for_timeout(ms)

    # ---- what the user sees ------------------------------------------------
    def table(self, elem_id):
        return self.page.evaluate(_READ_TABLE_JS, elem_id) or []

    def paladin_rows(self):
        return self.table("paladin-results-table")

    def settings(self):
        return {label: self.field(label).input_value() for label in SETTINGS}

    def toasts(self):
        return [
            t.replace("\n", " ")
            for t in self.page.locator(".toast-body").all_inner_texts()
        ]

    def wait_toast(self, text, timeout_ms=10_000):
        self.page.locator(".toast-body", has_text=text).first.wait_for(
            timeout=timeout_ms
        )

    def masks(self):
        return self.page.locator(
            "[data-testid='gallery'] img, .thumbnail-item img"
        ).count()


SETTINGS_CSV_HEADER = [
    "Slide",
    "Site Type",
    "Sex",
    "Tissue Site",
    "Cancer Subtype",
    "Segmentation Config",
    "Sample ID",
]


def write_settings_csv(directory: Path, rows) -> str:
    """A settings CSV (with Sample IDs) for the given rows."""
    path = Path(directory) / "settings.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SETTINGS_CSV_HEADER)
        writer.writerows(rows)
    return str(path)
