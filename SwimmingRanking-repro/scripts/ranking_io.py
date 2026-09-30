#!/usr/bin/env python3
"""Loader for the reranking CSVs.

The CSVs store primitives — the four slot swims, their per-event indices, and
the resulting rank. Three columns that are pure functions of those primitives
are derived here instead of being stored:

    record_equivalent_scy_pi      the weighted composite of the four slot indices
    reconstructed_cohort_pi    the same composite on the published Power Index own scale
    published_rank_within_cohort  the rank of published_power_index in this frame

The weights and the pad used for unavailable slots come from the sidecar
summary JSON written alongside each CSV, so a file always derives with the
options it was actually generated under.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

WEIGHTS = np.array([1.0, 1.0, 0.25, 0.02])
DIVISOR = WEIGHTS.sum()
SLOTS = [1, 2, 3, 4]

def sidecar_path(csv_path):
    p = Path(csv_path)
    return p.with_name(p.name.replace("_reranking", "_reranking_summary")).with_suffix(".json")

def load_options(csv_path):
    """Weights, divisor and pad for a reranking CSV, from its summary JSON."""
    s = sidecar_path(csv_path)
    if not s.exists():
        return {"weights": WEIGHTS, "divisor": DIVISOR, "pad": 100.0}
    meta = json.loads(s.read_text())
    w = np.array(meta.get("weights", WEIGHTS))
    return {"weights": w, "divisor": meta.get("divisor", float(w.sum())),
            "pad": meta.get("pad", 100.0)}

def composite(frame, prefix, weights, divisor, pad):
    """Weighted mean of the four slot columns, padding unavailable slots."""
    cols = [frame[f"{prefix}_{i}"].astype(float).fillna(pad) for i in SLOTS]
    return sum(w * c for w, c in zip(weights, cols)) / divisor

def load_reranking(csv_path, **read_csv_kwargs):
    """Read a reranking CSV and restore its derived columns."""
    d = pd.read_csv(csv_path, low_memory=False, **read_csv_kwargs)
    o = load_options(csv_path)
    # An athlete with no scored swim has no composite; padding all four slots
    # would otherwise invent one out of the pad value alone.
    has_swim = pd.concat([d[f"slot_record_equivalent_pi_{i}"].notna() for i in SLOTS],
                         axis=1).any(axis=1)
    d["record_equivalent_scy_pi"] = composite(
        d, "slot_record_equivalent_pi", o["weights"], o["divisor"], o["pad"]).where(has_swim)
    # the published Power Index own composite always pads at its platform cap of 100.
    d["reconstructed_cohort_pi"] = composite(
        d, "slot_cohort_pi", o["weights"], o["divisor"], 100.0).where(has_swim)
    d["published_rank_within_cohort"] = d.groupby("gender")["published_power_index"].rank(
        method="average", ascending=True)
    return d
