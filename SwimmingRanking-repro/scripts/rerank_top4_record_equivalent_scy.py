#!/usr/bin/env python3
"""Rerank the PI-cutoff cohort after record-point meter-to-SCY conversion.

The four events are selected exactly as the platform PI reconstruction: one
best Power Index Power-Points swim per canonical event, then the four lowest PI
values. Meter swims are converted to an equal-record-points SCY time using
World Aquatics baselines and the U.S. Open SCY record for the same event.

Two knobs control how the converted times are scored, because the default
combination saturates the index for roughly 44% of the cohort:

--scale     Which SCY baseline the converted time is scored against.
            "us_open" (default) uses the U.S. Open SCY record, which is ~7%
            faster than the published Power Index own base time. Cubed, that shifts the whole
            index up by ~1.23x and pushes the bottom half onto the cap.
            "published" uses the published Power Index SCY base time, so the index is on the
            identical scale as the published PI and the only thing that changes
            is the cross-course conversion.
--pi-cap    Where the per-event index is clipped. Power Index caps at 100; that
            cap is cosmetic and destroys the ranking once a large share of the
            field reaches it, since every capped swimmer collapses onto one
            tied rank. Raise it (or pass a very large number) to keep the
            ranking monotone.

Unavailable event slots are padded with --pad, which defaults to --pi-cap so a
missing swim is always scored as the worst possible result.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/rankings"
WEIGHTS = np.array([1.0, 1.0, 0.25, 0.02])
DIVISOR = WEIGHTS.sum()
COMMON = {
    (50, "freestyle"), (100, "freestyle"), (200, "freestyle"),
    (400, "freestyle"), (800, "freestyle"), (1500, "freestyle"),
    (100, "backstroke"), (200, "backstroke"),
    (100, "breaststroke"), (200, "breaststroke"),
    (100, "butterfly"), (200, "butterfly"),
    (200, "individual_medley"), (400, "individual_medley"),
}

def canonical(distance, stroke):
    d = int(distance)
    if stroke == "freestyle":
        d = {500: 400, 1000: 800, 1650: 1500}.get(d, d)
    return d, str(stroke)

def sec(value):
    p = [float(x) for x in str(value).split(":")]
    return sum(x * 60 ** (len(p)-i-1) for i, x in enumerate(p))

def read_cohort():
    source = ROOT / "data/cohort_2027"
    paths = [source / "class_2027_men_power_index_cutoff_99_swims_through_2026-08-17.csv.gz",
             source / "class_2027_women_power_index_cutoff_99_swims_through_2026-08-17.csv.gz"]
    return pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scale", choices=["us_open", "published"], default="us_open",
                   help="SCY baseline the converted time is scored against (default: us_open)")
    p.add_argument("--pi-cap", type=float, default=100.0,
                   help="upper clip on the per-event index (default: 100.0, the published Power Index cap)")
    p.add_argument("--pad", type=float, default=None,
                   help="value used for unavailable event slots (default: --pi-cap)")
    p.add_argument("--min-events", type=int, default=1,
                   help="athletes with fewer than this many scored events are flagged "
                        "insufficient_events and left out of the ranking, but keep their row "
                        "(default: 1)")
    p.add_argument("--suffix", default=None,
                   help="suffix for the output filenames; default is derived from the options, "
                        "and the stock options write the unsuffixed canonical files")
    a = p.parse_args(argv)
    if a.pad is None:
        a.pad = a.pi_cap
    if a.suffix is None:
        a.suffix = default_suffix(a)
    return a

def default_suffix(a):
    parts = []
    if a.scale != "us_open":
        parts.append(f"scale_{a.scale}")
    if a.pi_cap != 100.0:
        parts.append(f"cap_{a.pi_cap:g}")
    if a.pad != a.pi_cap:
        parts.append(f"pad_{a.pad:g}")
    if a.min_events != 1:
        parts.append(f"min{a.min_events}ev")
    return ("_" + "_".join(parts)) if parts else ""

def slot_columns(group):
    """One block of columns per PI slot: the swim behind it and both its scores."""
    out = {}
    for i in range(4):
        r = group.iloc[i] if i < len(group) else None
        out[f"slot_event_{i+1}"] = str(r.event_key) if r is not None else ""
        out[f"slot_course_{i+1}"] = r.course if r is not None else ""
        out[f"slot_time_display_{i+1}"] = r.time_display if r is not None else ""
        out[f"slot_time_seconds_{i+1}"] = float(r.time_seconds) if r is not None else np.nan
        out[f"slot_scy_equivalent_seconds_{i+1}"] = float(r.scy_equivalent_seconds) if r is not None else np.nan
        out[f"slot_record_equivalent_pi_{i+1}"] = float(r.record_equivalent_scy_pi) if r is not None else np.nan
        out[f"slot_cohort_pi_{i+1}"] = float(r.sc_event_pi) if r is not None else np.nan
        out[f"slot_swim_date_{i+1}"] = str(r.swim_date.date()) if r is not None and pd.notna(r.swim_date) else ""
    return out

def main(argv=None):
    a = parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    swims = read_cohort()
    swims["swim_date"] = pd.to_datetime(swims["swim_date"], errors="coerce")
    # Identity for every athlete in the cohort, taken before any filter, so that
    # athletes who lose all their swims still get a row and an exclusion reason.
    all_meta = (swims[["gender", "swimmer_id", "rank", "power_index", "name",
                       "location", "commitment"]]
                .drop_duplicates(["gender", "swimmer_id"])
                .rename(columns={"rank": "published_rank", "power_index": "published_power_index"}))
    swims = swims[swims.swim_date <= pd.Timestamp("2026-08-17")].copy()
    for c in ["legal", "is_user_inputted", "is_extracted_split", "is_relay_leadoff", "exhibition"]:
        swims[c] = swims[c].astype(str).str.lower().isin(["true", "1"])
    swims = swims[swims.legal & ~swims.is_user_inputted & ~swims.is_extracted_split]
    swims["event_key"] = [canonical(d, s) for d, s in zip(swims.distance, swims.stroke)]
    swims = swims[swims.event_key.isin(COMMON) & swims.course.isin(["SCY", "SCM", "LCM"])].copy()

    pi = pd.read_csv(ROOT / "data/reference/power_index_2026_27_base_times.csv")
    pi["base_seconds"] = pi.time.map(sec)
    pi["event_key"] = [canonical(d, s) for d, s in zip(pi.distance, pi.stroke)]
    pi["gender"] = pi.sex_category.map({"boys": "M", "girls": "F"})
    pi = pi.rename(columns={"pool_course": "course"})
    pimap = {(r.gender, r.course, r.event_key): r.base_seconds for r in pi.itertuples()}

    wa = pd.read_csv(ROOT / "data/reference/world_aquatics_2026_base_times.csv")
    wa["base_seconds"] = wa.time.map(sec)
    wa["event_key"] = [canonical(d, s) for d, s in zip(wa.distance, wa.stroke)]
    wa["gender"] = wa.sex_category.map({"men": "M", "women": "F"})
    wamap = {(r.gender, r.pool_course, r.event_key): r.base_seconds for r in wa.itertuples()}
    us = pd.read_csv(ROOT / "data/reference/us_open_scy_records_2026-07-30.csv")
    us["base_seconds"] = us.time.map(sec)
    us["event_key"] = [canonical(d, s) for d, s in zip(us.distance, us.stroke)]
    us["gender"] = us.sex_category.map({"men": "M", "women": "F"})
    scymap = {(r.gender, r.event_key): r.base_seconds for r in us.itertuples()}
    # The scoring baseline for converted times; the conversion itself always
    # goes through the U.S. Open record, only the denominator changes.
    scoremap = scymap if a.scale == "us_open" else {
        (g, e): b for (g, c, e), b in pimap.items() if c == "SCY"
    }

    def event_pi(r):
        base = pimap.get((r.gender, r.course, r.event_key))
        return np.nan if base is None else np.clip(100 * (r.time_seconds / base) ** 3 - 99, 1, 100)
    swims["sc_event_pi"] = swims.apply(event_pi, axis=1)
    swims = swims.dropna(subset=["sc_event_pi"])
    # One best course per event, then the four events used by PI.
    idx = swims.groupby(["gender", "swimmer_id", "event_key"]).sc_event_pi.idxmin()
    selected = swims.loc[idx].copy()
    selected = selected.sort_values(["gender", "swimmer_id", "sc_event_pi", "swim_id"])
    selected["slot"] = selected.groupby(["gender", "swimmer_id"]).cumcount() + 1
    def scy_equivalent(r):
        """The swim as an equal-record-points SCY time; SCY swims pass through."""
        if r.course == "SCY":
            return r.time_seconds
        wm = wamap.get((r.gender, r.course, r.event_key)); wy = scymap.get((r.gender, r.event_key))
        return np.nan if (wm is None or wy is None) else r.time_seconds * wy / wm
    selected["scy_equivalent_seconds"] = selected.apply(scy_equivalent, axis=1)
    def converted_pi(r):
        base = scoremap.get((r.gender, r.event_key))
        if base is None or np.isnan(r.scy_equivalent_seconds):
            return np.nan
        return np.clip(100 * (r.scy_equivalent_seconds / base) ** 3 - 99, 1, a.pi_cap)
    selected["record_equivalent_scy_pi"] = selected.apply(converted_pi, axis=1)

    # Fill unavailable slots — and slots whose meter event has no conversion
    # baseline — with the pad value, as Power Index does with its own cap.
    rows = []
    unconverted_slots = 0
    for (g, sid), group in selected.groupby(["gender", "swimmer_id"]):
        group = group.head(4)
        sc = (group.sc_event_pi.tolist()[:4] + [100.0] * 4)[:4]
        eq_raw = group.record_equivalent_scy_pi.tolist()[:4]
        unconverted_slots += int(np.isnan(eq_raw).sum())
        eq = ([a.pad if np.isnan(v) else v for v in eq_raw] + [a.pad] * 4)[:4]
        rows.append({"gender": g, "swimmer_id": sid,
                     "reconstructed_cohort_pi": float(np.dot(WEIGHTS, sc) / DIVISOR),
                     "record_equivalent_scy_pi": float(np.dot(WEIGHTS, eq) / DIVISOR),
                     "events_used": len(group), "converted_events": int(group.record_equivalent_scy_pi.notna().sum()),
                     **slot_columns(group)})
    result = pd.DataFrame(rows)
    # Left join on the full cohort: athletes whose every swim was filtered out
    # survive as rows with empty slots rather than vanishing.
    result = all_meta.merge(result, on=["gender", "swimmer_id"], how="left")
    result["events_used"] = result["events_used"].fillna(0).astype(int)
    result["converted_events"] = result["converted_events"].fillna(0).astype(int)

    result["exclusion_reason"] = np.where(
        result.events_used.eq(0), "no_scored_swims",
        np.where(result.events_used.lt(a.min_events), "insufficient_events", ""))
    result["in_analysis_sample"] = result.exclusion_reason.eq("")

    # Rank within the analysis sample only, so that padding an athlete with one
    # or two swims never moves anybody else's position.
    ranked = result[result.in_analysis_sample]
    result["reranked_rank"] = ranked.groupby("gender")["record_equivalent_scy_pi"].rank(
        method="average", ascending=True)
    result["published_rank_within_cohort"] = ranked.groupby("gender")["published_power_index"].rank(
        method="average", ascending=True)
    # How much of the cohort sits on the cap; every such swimmer shares one
    # tied reranked rank, so this is the ceiling artifact in one number.
    at_cap = result.record_equivalent_scy_pi.ge(a.pi_cap) & result.in_analysis_sample

    # These three are pure functions of the slot columns and published_power_index;
    # scripts/ranking_io.py derives them on load rather than storing them.
    result = result.drop(columns=["reconstructed_cohort_pi", "record_equivalent_scy_pi",
                                  "published_rank_within_cohort"])

    out_csv = OUT / f"class_2027_top4_record_equivalent_scy_reranking{a.suffix}.csv"
    out_json = OUT / f"class_2027_top4_record_equivalent_scy_reranking_summary{a.suffix}.json"
    result.to_csv(out_csv, index=False)
    summary = {"rows": len(result), "men": int((result.gender=="M").sum()), "women": int((result.gender=="F").sum()),
               "weights": WEIGHTS.tolist(), "divisor": DIVISOR, "date_cutoff": "2026-08-17", "common_event_families": len(COMMON),
               "scale": a.scale, "pi_cap": a.pi_cap, "pad": a.pad, "min_events": a.min_events,
               "in_analysis_sample": int(result.in_analysis_sample.sum()),
               "excluded": {k: int(v) for k, v in
                            result.loc[~result.in_analysis_sample, "exclusion_reason"].value_counts().items()},
               "at_cap": int(at_cap.sum()),
               "at_cap_share": round(float(at_cap.sum() / max(result.in_analysis_sample.sum(), 1)), 4),
               "unconverted_slots_padded": unconverted_slots,
               "note": "Meter swims converted with WA 2026 baselines and 2026-07-30 US Open SCY records; "
                       f"converted times scored against the {a.scale} SCY baseline and clipped at {a.pi_cap:g}."}
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_json}")

if __name__ == "__main__": main()
