"""Build the MAST operator-log silver-label manifest and conservative normal cohort."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from parco_mast.data import TokaMarkPaths
from parco_mast.labels import build_conservative_normal_cohort, build_silver_label_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tokamark-dir",
        default=os.environ.get("TOKAMARK_ROOT", ""),
        required="TOKAMARK_ROOT" not in os.environ,
        help="Root directory of the TokaMark v1 release.",
    )
    ap.add_argument("--exp-dir", default="outputs/mast_parco", help="Output experiment directory.")
    ap.add_argument(
        "--silver-rules",
        default=str(REPO_ROOT / "configs" / "mast_silver_label_rules.yaml"),
    )
    ap.add_argument(
        "--normal-rules",
        default=str(REPO_ROOT / "configs" / "mast_normal_cohort_rules.yaml"),
    )
    args = ap.parse_args()

    os.makedirs(args.exp_dir, exist_ok=True)
    paths = TokaMarkPaths.from_root(args.tokamark_dir)
    with open(args.silver_rules, "r", encoding="utf-8") as f:
        silver_rules = yaml.safe_load(f)
    with open(args.normal_rules, "r", encoding="utf-8") as f:
        normal_rules = yaml.safe_load(f)

    silver_df = build_silver_label_manifest(paths, silver_rules)
    normal_df = build_conservative_normal_cohort(paths, silver_rules, normal_rules)

    silver_path = os.path.join(args.exp_dir, "mast_silver_label_manifest.csv")
    normal_path = os.path.join(args.exp_dir, "mast_conservative_normal_cohort.csv")
    silver_df.to_csv(silver_path, index=False)
    normal_df.to_csv(normal_path, index=False)

    summary = {"silver_labels": {}, "conservative_normal_cohort": {}}
    for sp in ["train", "val", "test"]:
        sub_s = silver_df[silver_df["original_split"] == sp]
        summary["silver_labels"][sp] = {
            "n_total": int(len(sub_s)),
            "normal": int((sub_s["silver_label"] == "normal").sum()),
            "disruptive": int((sub_s["silver_label"] == "disruptive").sum()),
            "ambiguous": int((sub_s["silver_label"] == "ambiguous").sum()),
            "unlabeled": int((sub_s["silver_label"] == "unlabeled").sum()),
        }
        sub_n = normal_df[normal_df["original_split"] == sp]
        summary["conservative_normal_cohort"][sp] = {"n_normal_eligible": int(len(sub_n))}

    with open(os.path.join(args.exp_dir, "cohort_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
