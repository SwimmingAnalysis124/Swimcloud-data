#!/usr/bin/env python3
"""Plot mean reranked-vs-published rank shift in five-percentile bins.

Two things in the naive version produce artifacts rather than signal:

* The percentile denominator has to match the rank it divides. `published_rank`
  is the published Power Index rank over its whole published frame, which runs past the size
  of the analyzed cohort (to 8625 for men, against 8575 rows), so
  `(n - published_rank) / (n - 1)` goes negative for the tail and `.clip(0, 95)`
  piles those swimmers into bin 0. `published_rank_within_cohort` is the rank of
  the same swimmers within this frame, so it is the one to bin on.
* Every swimmer whose reranked index sits on the clip ceiling shares a single
  tied rank. When a large share of the cohort is capped, the curve is just
  `|tie_rank - published_rank|` — a V centred on wherever the tie lands — and it
  says nothing about the reranking. `--exclude-saturated` drops those swimmers
  and recomputes the percentile within the survivors, so the denominator again
  matches the population being plotted.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ranking_io import load_reranking

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rankings"
STEM = "{stat}_absolute_rank_shift_full_available_by_5_percentile_bins"

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path,
                   default=DATA / "class_2027_top4_record_equivalent_scy_reranking.csv",
                   help="reranking CSV produced by rerank_top4_record_equivalent_scy.py")
    p.add_argument("--stat", choices=["mean", "median"], default="mean",
                   help="statistic aggregated per bin (default: mean). The median is the more "
                        "honest summary here: the shift distribution is right-skewed, so a "
                        "handful of large movers drag the mean above the typical swimmer.")
    p.add_argument("--stem", default=None,
                   help="output filename stem (default: derived from the input suffix and flags)")
    p.add_argument("--rank-column", choices=["published_rank_within_cohort", "published_rank"],
                   default="published_rank_within_cohort",
                   help="published rank to bin on (default: the within-cohort rank, whose "
                        "denominator matches this frame)")
    p.add_argument("--exclude-saturated", action="store_true",
                   help="drop swimmers whose reranked index is on the clip ceiling, then "
                        "recompute percentiles within the survivors")
    p.add_argument("--title", default=None, help="optional figure title")
    return p.parse_args(argv)

def main(argv=None):
    a = parse_args(argv)
    d = load_reranking(a.input)
    d = d.dropna(subset=[a.rank_column, "reranked_rank", "gender", "record_equivalent_scy_pi"]).copy()

    ceiling = d["record_equivalent_scy_pi"].max()
    saturated = d["record_equivalent_scy_pi"].ge(ceiling)
    if a.exclude_saturated:
        d = d[~saturated].copy()

    # Rank both sides within the frame actually being plotted, so the reranked
    # rank, the published rank and the percentile denominator all agree.
    d["reranked_rank_frame"] = d.groupby("gender")["record_equivalent_scy_pi"].rank(
        method="average", ascending=True
    )
    d["published_rank_frame"] = d.groupby("gender")[a.rank_column].rank(
        method="average", ascending=True
    )
    n = d.groupby("gender")["swimmer_id"].transform("size")
    d["published_percentile"] = 100 * (n - d["published_rank_frame"]) / (n - 1)
    d["rank_shift"] = d["reranked_rank_frame"] - d["published_rank_frame"]
    d["absolute_rank_shift"] = d["rank_shift"].abs()
    d["bin_lower"] = (np.floor(d["published_percentile"] / 5) * 5).clip(0, 95)
    d["bin_label"] = d["bin_lower"].map(lambda x: f"{int(x)}–{int(x+5)}")

    col = f"{a.stat}_absolute_rank_shift"
    grouped = d.groupby(["gender", "bin_lower", "bin_label"], observed=True).agg(
        **{col: ("absolute_rank_shift", a.stat), "n": ("absolute_rank_shift", "size")}
    ).reset_index()
    overall = d.groupby(["bin_lower", "bin_label"], observed=True).agg(
        **{"gender": ("gender", lambda x: "All"), col: ("absolute_rank_shift", a.stat),
           "n": ("absolute_rank_shift", "size")}
    ).reset_index()
    table = pd.concat([overall, grouped], ignore_index=True).sort_values(["gender", "bin_lower"])

    stem = a.stem or default_stem(a)
    out_png, out_csv = DATA / f"{stem}.png", DATA / f"{stem}.csv"
    table.to_csv(out_csv, index=False)

    colors = {"All": "#172033", "M": "#2563EB", "F": "#C2410C"}
    labels = {"All": "All athletes", "M": "Men", "F": "Women"}
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    for gender in ["All", "M", "F"]:
        x = table[table.gender.eq(gender)].sort_values("bin_lower")
        ax.plot(x.bin_lower + 2.5, x[col], marker="o", linewidth=2.2,
                color=colors[gender], label=labels[gender])
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.set_xticks(np.arange(2.5, 100, 5), [f"{i}–{i+5}" for i in range(0, 100, 5)], rotation=45, ha="right")
    ax.set_xlabel("Published Power Index percentile bin")
    ax.set_ylabel(f"{a.stat.capitalize()} absolute rank change (positions)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    if a.title:
        ax.set_title(a.title, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    dropped = int(saturated.sum()) if a.exclude_saturated else 0
    print(f"Wrote {out_png}")
    print(f"Wrote {out_csv}")
    print(f"rows plotted: {len(d)}  saturated at {ceiling:g}: {int(saturated.sum())}  dropped: {dropped}")

def default_stem(a):
    tail = a.input.stem.replace("class_2027_top4_record_equivalent_scy_reranking", "")
    parts = [STEM.format(stat=a.stat) + tail]
    if a.exclude_saturated:
        parts.append("unsaturated")
    if a.rank_column != "published_rank_within_cohort":
        parts.append("raw_published_rank")
    return "_".join(parts)

if __name__ == "__main__":
    main()
