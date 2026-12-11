"""Operator-log silver label manifest and conservative normal cohort builders for MAST.

Operator-log labels are derived exclusively from ``postshot_description`` and are
treated as silver cohorts rather than official disruption ground truth. Unlabeled
or ambiguous shots are never treated as normal.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .channels import REQUIRED_SIGNAL_KEYS
from .data import TokaMarkPaths

IP_DT_MS = 0.25
KEEP_NORMAL_RULES = {
    "good_shot",
    "exact_ok",
    "good_plasma",
    "good_discharge",
    "ran_fine",
    "plasma_ok",
}
TIGHT_FULL_LENGTH_PATTERN = r"full[- ]length (plasma|shot|discharge)"


def _match_patterns(patterns: List[Dict], text: str) -> List[str]:
    return [p["id"] for p in patterns if re.search(p["pattern"], text, re.IGNORECASE)]


def apply_silver_label_rules(
    desc: Optional[str], rules: Dict
) -> Tuple[str, Optional[str], Optional[str], bool]:
    """Classify one post-shot description into (label, confidence, rule_id, conflict)."""
    text = desc if isinstance(desc, str) else ""
    tl = text.lower()
    has_disrupt = "disrupt" in tl

    neg = _match_patterns(rules["negative"], tl)
    pos = [
        p["id"]
        for p in rules["positive"]
        if re.search(p["pattern"], tl)
        and (not p.get("requires_disrupt_word") or has_disrupt)
    ]
    unc = _match_patterns(rules["uncertain"], tl)
    ctx = _match_patterns(rules["contextual"], tl)

    if neg and pos:
        return ("ambiguous", "conflict", "conflict", True)
    if neg:
        return ("normal", "high", neg[0], False)
    if pos:
        return ("disruptive", "high", pos[0], False)
    if unc:
        return ("ambiguous", "uncertain", unc[0], False)
    if ctx:
        return ("ambiguous", "contextual", ctx[0], False)
    if has_disrupt:
        return ("unlabeled", None, None, False)
    if re.search(r"\bran[s]? fine\b", tl) or re.search(r"full[- ]length plasma", tl):
        return ("normal", "high", "ran_fine_or_full_length", False)
    return ("unlabeled", None, None, False)


def extract_disruption_time_ms(
    desc: Optional[str], rules: Dict
) -> Tuple[Optional[float], Optional[str], Optional[str], Optional[bool]]:
    """Extract exploratory silver disruption time (ms) from a disruptive log string."""
    text = desc if isinstance(desc, str) else ""
    m = re.search(r"disrupt", text, re.IGNORECASE)
    if m is None:
        return None, None, None, None
    te = rules["time_extraction"]
    lo = max(0, m.start() - te["window_chars"])
    hi = min(len(text), m.start() + te["window_chars"])
    window = text[lo:hi]

    candidates = []
    for p in te["patterns"]:
        for mm in re.finditer(p["regex"], window, re.IGNORECASE):
            val = float(mm.group(1))
            if p["name"] == "bare_decimal_seconds" and not (
                te["min_bare_seconds"] <= val <= te["max_bare_seconds"]
            ):
                continue
            candidates.append((mm.start(), val * p["scale_ms"], mm.group(0), p["name"]))

    unique = {pos: (ms, txt, name) for pos, ms, txt, name in sorted(candidates)}
    if len(unique) == 0:
        return None, None, None, None
    if len(unique) > 1:
        return None, "multiple_times", "low", None

    pos, (ms, txt, name) = next(iter(unique.items()))
    before = window[max(0, pos - 15) : pos]
    approx = bool(re.search(r"(about|around|~|approx)", before, re.IGNORECASE))
    conf = "high" if name != "bare_decimal_seconds" else "medium"
    return float(ms), txt, conf, approx


def _assign_split(df: pd.DataFrame) -> np.ndarray:
    ip_neg = df["train_ip_negative"] | df["val_ip_negative"] | df["test_ip_negative"]
    return np.where(
        df["train"],
        "train",
        np.where(
            df["val"],
            "val",
            np.where(df["test"], "test", np.where(ip_neg, "ip_negative", "unassigned")),
        ),
    )


def build_silver_label_manifest(paths: TokaMarkPaths, silver_rules: Dict) -> pd.DataFrame:
    """Build the three-state conservative silver-label manifest over all MAST shots."""
    summary = pd.read_csv(paths.shot_summary_csv)
    splits = pd.read_csv(paths.splits_csv)
    df = summary.merge(
        splits[
            [
                "shot_id",
                "train",
                "val",
                "test",
                "train_ip_negative",
                "val_ip_negative",
                "test_ip_negative",
            ]
        ],
        on="shot_id",
        how="left",
    )
    df["original_split"] = _assign_split(df)

    parsed = []
    for desc in df["postshot_description"]:
        lab, conf, rule_id, conflict = apply_silver_label_rules(desc, silver_rules)
        if lab == "disruptive":
            t_ms, _, t_conf, t_approx = extract_disruption_time_ms(desc, silver_rules)
        else:
            t_ms, t_conf, t_approx = None, None, None
        parsed.append((lab, conf, rule_id, conflict, t_ms, t_conf, t_approx))

    (
        df["silver_label"],
        df["label_confidence"],
        df["matched_rule_id"],
        df["conflict_flag"],
        df["silver_disruption_time_ms"],
        df["time_confidence"],
        df["time_is_approximate"],
    ) = zip(*parsed)

    df["postshot_description_available"] = df["postshot_description"].notna()
    df["zarr_exists"] = df["shot_id"].map(
        lambda s: os.path.exists(os.path.join(paths.zarr_dir, f"{s}.zarr"))
    )
    df["excluded_reason"] = np.where(df["original_split"] == "ip_negative", "ip_negative_mvp", "")

    cols = [
        "shot_id",
        "original_split",
        "ip_negative",
        "postshot_description_available",
        "silver_label",
        "label_confidence",
        "matched_rule_id",
        "conflict_flag",
        "silver_disruption_time_ms",
        "time_confidence",
        "time_is_approximate",
        "zarr_exists",
        "excluded_reason",
    ]
    manifest = df[cols].copy()
    verify_three_way_disjointness(manifest)
    return manifest


def verify_three_way_disjointness(manifest: pd.DataFrame) -> None:
    """Assert that normal, disruptive, and unlabeled/ambiguous sets are strictly disjoint."""
    normal = set(manifest[manifest["silver_label"] == "normal"]["shot_id"])
    disrupt = set(manifest[manifest["silver_label"] == "disruptive"]["shot_id"])
    other = set(manifest[manifest["silver_label"].isin(["unlabeled", "ambiguous"])]["shot_id"])
    if normal & disrupt:
        raise ValueError(f"Normal/disruptive silver-label conflict: {sorted(normal & disrupt)}")
    if other & (normal | disrupt):
        raise ValueError("Unlabeled/ambiguous shots leaked into normal or disruptive sets")


def _is_negated(text: str, match_start: int, tokens: str, lookback: int, boundary: str) -> bool:
    window = text[max(0, match_start - lookback) : match_start].lower()
    negs = list(re.finditer(tokens, window))
    if not negs:
        return False
    return not re.search(boundary, window[negs[-1].end() :])


def build_conservative_normal_cohort(
    paths: TokaMarkPaths, silver_rules: Dict, normal_rules: Dict
) -> pd.DataFrame:
    """Derive the conservative normal cohort used for MAST evaluator fitting."""
    summary = pd.read_csv(paths.shot_summary_csv)
    splits = pd.read_csv(paths.splits_csv)
    df = summary.merge(
        splits[
            [
                "shot_id",
                "train",
                "val",
                "test",
                "train_ip_negative",
                "val_ip_negative",
                "test_ip_negative",
            ]
        ],
        on="shot_id",
        how="left",
    )
    df["original_split"] = _assign_split(df)

    avail = pd.read_csv(paths.availability_csv, dtype={"shot_id": str})
    req_cols = [c for c in REQUIRED_SIGNAL_KEYS if c in avail.columns]
    avail["_task2_full"] = avail[req_cols].all(axis=1)
    full_map = avail.set_index("shot_id")["_task2_full"].to_dict()

    ss = pd.read_csv(paths.shots_stats_csv, usecols=["shot_id", "variable", "n_dim_shot"])
    ip = ss[ss["variable"] == "summary-ip"].copy()
    ip["duration_ms"] = ip["n_dim_shot"] * IP_DT_MS
    dur_map = ip.set_index(ip["shot_id"].astype(str))["duration_ms"].to_dict()

    elig_cfg = normal_rules["eligibility"]
    hist_ms = float(elig_cfg["config_B_history_ms"])
    fore_ms = float(elig_cfg["config_B_forecast_ms"])
    stride_ms = float(elig_cfg["config_B_stride_ms"])
    min_dur_ms = float(elig_cfg["min_duration_ms"])

    priority = normal_rules["primary_rule_priority"]
    all_excl = [re.compile(e["pattern"], re.IGNORECASE) for e in normal_rules["hard_exclusions"]]
    non_disrupt_excl = [
        re.compile(e["pattern"], re.IGNORECASE)
        for e in normal_rules["hard_exclusions"]
        if e["id"] != "disrupt"
    ]
    full_len_re = re.compile(TIGHT_FULL_LENGTH_PATTERN, re.IGNORECASE)
    exact_ok_enabled = bool(normal_rules.get("exact_ok_rule", False))

    keep_rows = []
    for _, r in df.iterrows():
        sid_str = str(r["shot_id"])
        raw_desc = r["postshot_description"]
        text = raw_desc.strip() if isinstance(raw_desc, str) else ""
        tl = text.lower()

        neg_hits = _match_patterns(silver_rules["negative"], tl)
        pos_hits = _match_patterns(silver_rules["positive"], tl)
        is_explicit_neg = bool(neg_hits) and not bool(pos_hits)

        phrase_ids = []
        for p in normal_rules["success_phrases"]:
            for m in re.finditer(p["pattern"], tl, re.IGNORECASE):
                if not _is_negated(
                    tl,
                    m.start(),
                    normal_rules["negation_tokens"],
                    normal_rules["negation_lookback_chars"],
                    normal_rules["clause_boundary"],
                ):
                    phrase_ids.append(p["id"])
        if exact_ok_enabled and tl in {"ok", "ok."}:
            phrase_ids.append("exact_ok")

        if is_explicit_neg:
            if any(p.search(tl) for p in non_disrupt_excl):
                continue
            source = "explicit_negative"
            final_rule = "explicit_negative"
        elif phrase_ids:
            if any(p.search(tl) for p in all_excl):
                continue
            matched = next((rid for rid in priority if rid in phrase_ids), None)
            if matched is None or matched == "flat_top":
                continue
            if matched == "full_length":
                if not full_len_re.search(text):
                    continue
            elif matched not in KEEP_NORMAL_RULES:
                continue
            source = "success_phrase"
            final_rule = matched
        else:
            continue

        cov_ok = bool(full_map.get(sid_str, False))
        dur_ms = dur_map.get(sid_str, np.nan)
        if pd.isna(dur_ms):
            continue
        legal_origins = float(np.clip(np.floor((dur_ms - hist_ms - fore_ms) / stride_ms) + 1, 0, None))
        if not (cov_ok and (not bool(r["ip_negative"])) and dur_ms >= min_dur_ms and legal_origins >= 1):
            continue

        keep_rows.append(
            {
                "shot_id": int(r["shot_id"]),
                "original_split": r["original_split"],
                "normal_label_source": source,
                "matched_positive_rule": final_rule,
                "duration_ms": float(dur_ms),
                "task2_full_coverage": cov_ok,
                "legal_origin_count_B": legal_origins,
            }
        )

    return pd.DataFrame(keep_rows)
