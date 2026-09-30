"""Scoring baseline and event calibration helpers."""

import argparse


import json


import sys


import numpy as np


import pandas as pd


from swimlib import DATA_DIR, PROCESSED_DIR, SEX_MAP, load_wa_base_times, wa_base_for, wa_base_lookup


EVENT_KEY = ["gender", "distance", "stroke"]


PI_BASE_TIMES_CSV = DATA_DIR / "power_index_base_times_2026_27.csv"


SCY_EQUIVALENT_DISTANCE = {(400, "freestyle"): 500, (800, "freestyle"): 1000, (1500, "freestyle"): 1650}


COURSE_PAIRS = [("LCM", "SCY"), ("SCM", "SCY"), ("LCM", "SCM")]


SEGMENT_REL_GAP = 0.0015  # split implied-base clusters on gaps beyond points-rounding noise


BOOTSTRAP_RESAMPLES = 2000


def load_us_open_asof(snapshot_date: str) -> tuple[dict, str | None]:
    """SCY U.S. Open records frozen at the year-end preceding the snapshot.

    Mirrors the World Aquatics convention: the LCM table valid in calendar year
    Y encodes records as of Dec 31 of Y-1, so the yard-side record baseline is
    frozen at the same reference date (the note's Remark on baseline vintages).
    """
    asof = f"{int(snapshot_date[:4]) - 1}-12-31"
    path = DATA_DIR / f"us_open_records_scy_asof_{asof}.csv"
    if not path.exists():
        print(f"WARNING: {path.name} not found — falling back to implied yard baselines", file=sys.stderr)
        return {}, None
    df = pd.read_csv(path)
    gender = {"men": "M", "women": "F"}
    stroke = {"individual medley": "individual_medley"}
    return {
        (gender[r.gender], int(r.distance), stroke.get(r.stroke, r.stroke)): float(r.time_seconds)
        for r in df.itertuples()
    }, asof


def load_pi_base_times() -> dict:
    """the published Power Index published PI base times: {(gender, course, distance, stroke): seconds}."""
    if not PI_BASE_TIMES_CSV.exists():
        print(f"WARNING: {PI_BASE_TIMES_CSV.name} not found — skipping calibration table", file=sys.stderr)
        return {}
    df = pd.read_csv(PI_BASE_TIMES_CSV)
    return {
        (r.gender, r.course, int(r.distance), r.stroke): float(r.time_seconds)
        for r in df.itertuples()
    }


def load_processed(classes: list[int]) -> pd.DataFrame:
    frames = []
    for path in sorted(PROCESSED_DIR / f"cohort_{c}" / "swims_clean.csv" for c in classes):
        if not path.exists():
            raise SystemExit(f"{path} missing — run scripts/process_data.py first")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        for col in ["time_seconds", "world_aquatics_points", "implied_wa_base", "implied_sc_base", "quality_factor"]:
            df[col] = pd.to_numeric(df[col].replace("", None), errors="coerce")
        df["distance"] = pd.to_numeric(df["distance"].replace("", None), errors="coerce").astype("Int64")
        df["is_clean"] = df["is_clean"] == "true"
        frames.append(df)
    if not frames:
        raise SystemExit("no processed classes found — run scripts/process_data.py first")
    return pd.concat(frames, ignore_index=True)


def segment_yard_baselines(swims: pd.DataFrame, us_open: dict) -> pd.DataFrame:
    scy = swims[
        (swims["course"] == "SCY") & swims["is_clean"] & swims["implied_wa_base"].notna()
    ]
    records = []
    for (gender, distance, stroke), grp in scy.groupby(EVENT_KEY):
        vals = grp[["implied_wa_base", "swim_date"]].sort_values("implied_wa_base")
        # cluster on sorted implied values: a real record change moves the base by
        # more than the integer-points rounding noise
        bases = vals["implied_wa_base"].to_numpy()
        splits = np.where(np.diff(bases) / bases[:-1] > SEGMENT_REL_GAP)[0] + 1
        clusters = np.split(np.arange(len(bases)), splits)
        segments = []
        for idx in clusters:
            seg = vals.iloc[idx]
            segments.append(
                {
                    "gender": gender,
                    "distance": int(distance),
                    "stroke": stroke,
                    "n": len(seg),
                    "base_median": round(float(seg["implied_wa_base"].median()), 4),
                    "base_min": round(float(seg["implied_wa_base"].min()), 4),
                    "base_max": round(float(seg["implied_wa_base"].max()), 4),
                    "date_min": seg["swim_date"].min(),
                    "date_max": seg["swim_date"].max(),
                }
            )
        segments.sort(key=lambda s: (s["date_max"], s["base_median"]))
        for i, seg in enumerate(segments):
            seg["segment"] = i
            seg["is_latest"] = i == len(segments) - 1
            seg["overlaps_other_segment"] = any(
                o is not seg and seg["date_min"] <= o["date_max"] and o["date_min"] <= seg["date_max"]
                for o in segments
            )
        records.extend(segments)
    for seg in records:
        record = us_open.get((seg["gender"], seg["distance"], seg["stroke"]))
        seg["us_open_asof_time"] = record
        seg["us_open_diff_pct"] = (
            None if record is None else round((seg["base_median"] - record) / record * 100, 3)
        )
    cols = [
        "gender", "distance", "stroke", "segment", "is_latest", "n",
        "base_median", "base_min", "base_max", "date_min", "date_max", "overlaps_other_segment",
        "us_open_asof_time", "us_open_diff_pct",
    ]
    return pd.DataFrame.from_records(records)[cols].sort_values(
        ["gender", "stroke", "distance", "segment"]
    ).reset_index(drop=True)


def snapshot_record_bases(
    swims: pd.DataFrame, yard: pd.DataFrame, us_open: dict, snapshot_date: str
) -> tuple[dict, dict]:
    """{(gender, distance, stroke, course): base} in force on the snapshot date.

    SCY bases come from the year-end U.S. Open records file when the event is
    covered there, else fall back to the implied (inverted) latest segment;
    the second return value records which source each SCY event used.
    """
    lookup = wa_base_lookup(load_wa_base_times())
    bases: dict = {}
    scy_sources: dict = {}
    for gender, distance, stroke in swims[swims["is_clean"]].groupby(EVENT_KEY).groups:
        for course in ("LCM", "SCM"):
            base = wa_base_for(lookup, SEX_MAP[gender], course, int(distance), stroke, snapshot_date)
            if base is not None:
                bases[(gender, int(distance), stroke, course)] = base
    for r in yard[yard["is_latest"]].itertuples():
        key = (r.gender, r.distance, r.stroke)
        if key in us_open:
            bases[(*key, "SCY")] = us_open[key]
            scy_sources[key] = "us_open_asof"
        else:
            bases[(*key, "SCY")] = r.base_median
            scy_sources[key] = "implied_latest"
    return bases, scy_sources


