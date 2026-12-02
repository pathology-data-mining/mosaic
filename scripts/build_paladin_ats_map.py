#!/usr/bin/env python3
"""Build the expanded Paladin model map with Paladin-ATS rows.

Paladin-ATS models are trained jointly on many OncoTree codes, so one set of
weights per target applies to every code it was trained on. This script keeps
each subtype's existing target panel and adds, for every (subtype, target) the
ATS model covers, an ``ats`` row next to the subtype-specific one:

    cancer_subtype,target_name,model_path,weights
    HGSOC,TP53_ONCOGENIC,data/paladin_redo/....model.pkl,subtype
    HGSOC,TP53_ONCOGENIC,data/paladin_ats/TP53_ONCOGENIC__q8zglbw3....pkl,ats

Subtypes that are not ATS training codes keep only subtype-specific rows, so
``--paladin-weights ats`` falls back to them (see load_model_map).

The legacy map (paladin_model_map.csv) is left untouched; the output is
written under a new name (paladin_model_map_v2.csv) so deployments that still
read the legacy map from the shared HF repo are unaffected.

Usage:
    # Build data/paladin_model_map_v2.csv
    python scripts/build_paladin_ats_map.py \\
        --ats-csv /gpfs/cdsi_ess/boehmk/paladin-ats/results/paladin_ats_models.csv

    # Also upload the referenced ATS weights + the v2 map to the HF model repo
    # (idempotent: files already in the repo are skipped)
    python scripts/build_paladin_ats_map.py --ats-csv ... --upload
"""

import argparse
import csv
import os
from pathlib import Path

MOSAIC_ROOT = Path(__file__).resolve().parent.parent
LEGACY_MAP = MOSAIC_ROOT / "data" / "paladin_model_map.csv"
OUTPUT_MAP = MOSAIC_ROOT / "data" / "paladin_model_map_v2.csv"
HF_REPO_ID = "PDM-Group/paladin-aeon-models"
ATS_REPO_DIR = "paladin_ats"
FIELDS = ["cancer_subtype", "target_name", "model_path", "weights"]


def load_ats_models(ats_csv: Path) -> dict[str, dict]:
    """Return {target: row} from the Paladin-ATS model table."""
    models = {}
    with ats_csv.open() as fp:
        for row in csv.DictReader(fp):
            if row.get("note", "ok") not in ("", "ok"):
                continue
            row["codes"] = set(row["oncotree_code"].split(";"))
            models[row["target"]] = row
    return models


def build_rows(legacy_map: Path, ats_models: dict[str, dict]) -> list[dict]:
    """Subtype-specific rows from the legacy map plus ATS rows for its panels."""
    rows = []
    with legacy_map.open() as fp:
        for row in csv.DictReader(fp):
            rows.append({**{k: row[k] for k in FIELDS[:3]}, "weights": "subtype"})

    ats_rows = []
    for row in rows:
        ats = ats_models.get(row["target_name"])
        if ats is None or row["cancer_subtype"] not in ats["codes"]:
            continue
        ats_rows.append(
            {
                "cancer_subtype": row["cancer_subtype"],
                "target_name": row["target_name"],
                "model_path": (f"data/{ATS_REPO_DIR}/{Path(ats['weights_path']).name}"),
                "weights": "ats",
            }
        )
    return rows + ats_rows


def write_map(rows: list[dict], output: Path) -> None:
    with output.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def upload(rows: list[dict], ats_models: dict[str, dict], output: Path) -> None:
    """Upload referenced ATS weights and the v2 map to the HF model repo."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    existing = set(api.list_repo_files(HF_REPO_ID, repo_type="model"))
    by_name = {Path(m["weights_path"]).name: m for m in ats_models.values()}
    needed = sorted(
        {r["model_path"].removeprefix("data/") for r in rows if r["weights"] == "ats"}
    )
    missing = [p for p in needed if p not in existing]
    print(
        f"ATS weights referenced: {len(needed)}; already in repo: "
        f"{len(needed) - len(missing)}; to upload: {len(missing)}"
    )

    # Commit in batches so a failure doesn't lose all progress.
    batch_size = 25
    for i in range(0, len(missing), batch_size):
        batch = missing[i : i + batch_size]
        ops = [
            CommitOperationAdd(
                path_in_repo=path,
                path_or_fileobj=by_name[Path(path).name]["weights_path"],
            )
            for path in batch
        ]
        api.create_commit(
            repo_id=HF_REPO_ID,
            repo_type="model",
            operations=ops,
            commit_message=f"Add Paladin-ATS weights ({i + len(batch)}/{len(missing)})",
        )
        print(f"  uploaded {i + len(batch)}/{len(missing)}")

    api.upload_file(
        path_or_fileobj=str(output),
        path_in_repo=output.name,
        repo_id=HF_REPO_ID,
        repo_type="model",
        commit_message=f"Add {output.name} (subtype-specific + Paladin-ATS rows)",
    )
    print(f"Uploaded {output.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ats-csv", type=Path, required=True)
    parser.add_argument("--legacy-map", type=Path, default=LEGACY_MAP)
    parser.add_argument("--output", type=Path, default=OUTPUT_MAP)
    parser.add_argument("--upload", action="store_true", help=f"Upload to {HF_REPO_ID}")
    args = parser.parse_args()

    ats_models = load_ats_models(args.ats_csv)
    rows = build_rows(args.legacy_map, ats_models)
    write_map(rows, args.output)

    n_ats = sum(r["weights"] == "ats" for r in rows)
    subtypes = {r["cancer_subtype"] for r in rows}
    ats_subtypes = {r["cancer_subtype"] for r in rows if r["weights"] == "ats"}
    print(f"Wrote {args.output}: {len(rows) - n_ats} subtype rows, {n_ats} ats rows")
    print(
        f"Subtypes with ATS weights: {len(ats_subtypes)}/{len(subtypes)}; "
        f"subtype-only: {sorted(subtypes - ats_subtypes)}"
    )

    if args.upload:
        upload(rows, ats_models, args.output)


if __name__ == "__main__":
    main()
