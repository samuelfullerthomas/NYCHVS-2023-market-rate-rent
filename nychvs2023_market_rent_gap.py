"""
NYCHVS 2023 — Market-Rate Rent Gap: Incumbents vs New Leases
============================================================

Computes the gap between contract rent paid by long-term ("incumbent")
market-rate renters and contract rent paid by recent movers — the latter
being NYC HPD's recommended proxy for "what someone signing a new lease
on the market today has to pay."

The PUF's `ASKINGRENT` for vacant units has been collapsed for disclosure
avoidance into just two bins ($1–$2,400 and $2,400+) over only ~110 sample
units, so it cannot give a useable distribution. Recent movers in the
occupied file are the right substitute.

Inputs (to override location, pass --data-dir):
  - allunits_puf_23.csv
  - occupied_puf_23.csv

Validation: weighted citywide and by-housing-type medians match the
published 2023 NYCHVS Selected Initial Findings to the dollar.

Usage:
  python3 nychvs2023_market_rent_gap.py
  python3 nychvs2023_market_rent_gap.py --data-dir /path/to/csvs --out results.txt
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Variable code maps from the 2023 NYCHVS PUF codebook
# ---------------------------------------------------------------------------
CSR_LABEL = {
    32: "Rent stabilized",
    80: "Market rental",
    90: "Rent controlled",
    5:  "Public housing",
    97: "Other regulated rental",
}

BORO_LABEL = {1: "Bronx", 2: "Brooklyn", 3: "Manhattan",
              4: "Queens", 5: "Staten Island"}

YEARBUILT_BAND = {  # collapse 11 codes into the 4 bands HPD uses in its tables
    1: "Pre-1947", 2: "Pre-1947", 3: "Pre-1947", 4: "Pre-1947",
    5: "1947-1973", 6: "1947-1973",
    7: "1974-1999", 8: "1974-1999", 9: "1974-1999",
    10: "2000 or later", 11: "2000 or later",
}
YEARBUILT_BAND_ORDER = ["Pre-1947", "1947-1973", "1974-1999", "2000 or later"]

UNITS_BAND = {  # collapse 10 codes into HPD's published building-size bands
    1: "1 unit (single-family)",
    2: "2 units",
    3: "3-5 units", 4: "3-5 units",
    5: "6-19 units", 6: "6-19 units", 7: "6-19 units",
    8: "20-49 units",
    9: "50-99 units",
    10: "100+ units",
}
UNITS_BAND_ORDER = ["1 unit (single-family)", "2 units", "3-5 units",
                    "6-19 units", "20-49 units", "50-99 units", "100+ units"]


# ---------------------------------------------------------------------------
# Weighted statistics + replicate-weight standard errors
# ---------------------------------------------------------------------------
def weighted_quantile(values, weights, q):
    """Single weighted quantile via cumulative weights."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        return np.nan
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, q * cw[-1])])


def weighted_stats(values, weights):
    """Mean, P25, median, P75 with totals."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(v) == 0 or w.sum() <= 0:
        return None
    return dict(
        n=len(v),
        wtot=float(w.sum()),
        mean=float(np.average(v, weights=w)),
        p25=weighted_quantile(v, w, 0.25),
        p50=weighted_quantile(v, w, 0.50),
        p75=weighted_quantile(v, w, 0.75),
    )


def median_with_se(df, value_col="RENT_AMOUNT", main_w="FW", n_reps=80):
    """Weighted median + SE using NYCHVS successive-difference replication.
    Variance = (4/R) * sum_r (theta_r - theta_main)^2  where R = 80.
    """
    if len(df) == 0:
        return None
    main = weighted_quantile(df[value_col].values, df[main_w].values, 0.50)
    reps = []
    for i in range(1, n_reps + 1):
        col = f"FW{i}"
        if col not in df.columns:
            continue
        reps.append(weighted_quantile(df[value_col].values, df[col].values, 0.50))
    reps = np.asarray(reps, dtype=float)
    var = (4.0 / n_reps) * np.sum((reps - main) ** 2)
    return main, float(np.sqrt(var))


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------
def load(data_dir):
    allunits = pd.read_csv(os.path.join(data_dir, "allunits_puf_23.csv"))
    occupied = pd.read_csv(os.path.join(data_dir, "occupied_puf_23.csv"))
    keep = ["CONTROL", "CSR", "BORO", "YEARBUILT", "BEDROOMS", "UNITS"]
    df = occupied.merge(allunits[keep], on="CONTROL", how="left")
    # TENURE=1 is renter (TENURE=2 is owner — opposite of typical Census coding).
    # RENT_AMOUNT >= 0 drops the -2 "not applicable (owner)" code.
    renters = df[(df["TENURE"] == 1) & (df["RENT_AMOUNT"] >= 0)].copy()
    return renters


def market_subset(renters):
    return renters[renters["CSR"] == 80].copy()


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def section(title, char="="):
    return "\n" + char * 92 + "\n" + title + "\n" + char * 92


def stats_row(label, sub, value_col="RENT_AMOUNT"):
    s = weighted_stats(sub[value_col], sub["FW"])
    if s is None:
        return f"{label:<40} {'(no data)':>50}"
    return (f"{label:<40} {s['n']:>5} {s['wtot']:>10,.0f} "
            f"${s['mean']:>6,.0f} ${s['p25']:>5,.0f} "
            f"${s['p50']:>6,.0f} ${s['p75']:>5,.0f}")


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------
def validate(renters, lines):
    """Show that we reproduce HPD's published medians exactly."""
    lines.append(section("VALIDATION — citywide & by-type medians vs published"))
    lines.append(f"{'Housing type':<25} {'N':>5} {'Weighted':>10}  Median   Published")
    published = {32: 1500, 80: 2000, 90: 988, 5: 560, 97: 1367}
    for csr, lbl in CSR_LABEL.items():
        sub = renters[renters["CSR"] == csr]
        if len(sub) == 0:
            continue
        med = weighted_quantile(sub["RENT_AMOUNT"], sub["FW"], 0.5)
        wt = sub["FW"].sum()
        lines.append(f"{lbl:<25} {len(sub):>5} {wt:>10,.0f}  ${med:>6,.0f}    "
                     f"${published[csr]:,}")
    overall = weighted_quantile(renters["RENT_AMOUNT"], renters["FW"], 0.5)
    lines.append(f"{'Citywide':<25} {len(renters):>5} {renters['FW'].sum():>10,.0f}  "
                 f"${overall:>6,.0f}    $1,641 (published)")


def headline_gap(market, lines):
    lines.append(section(
        "HEADLINE — Citywide market-rate contract rent (RENT_AMOUNT, $/mo)"))
    header = (f"{'Cohort':<40} {'N':>5} {'Wtd':>10} "
              f"{'Mean':>8} {'P25':>7} {'Median':>8} {'P75':>7}")
    lines.append(header)
    lines.append("-" * len(header))
    cohorts = [
        ("New leases (moved 2023)",         market["HHFIRSTMOVEIN"] == 2023),
        ("New leases (moved 2022)",         market["HHFIRSTMOVEIN"] == 2022),
        ("Recent movers (2022-2023)",       market["HHFIRSTMOVEIN"] >= 2022),
        ("Recent movers (2021-2023)",       market["HHFIRSTMOVEIN"] >= 2021),
        ("Incumbents (moved before 2022)",  market["HHFIRSTMOVEIN"] < 2022),
        ("Long-term (moved before 2018)",   market["HHFIRSTMOVEIN"] < 2018),
        ("All market-rate renters",         pd.Series(True, index=market.index)),
    ]
    for label, mask in cohorts:
        lines.append(stats_row(label, market[mask]))

    # Headline gap with replicate-weight SEs
    lines.append("")
    lines.append("Median + SE (90% CI):")
    inc = market[market["HHFIRSTMOVEIN"] < 2022]
    rec = market[market["HHFIRSTMOVEIN"] >= 2022]
    inc_m, inc_se = median_with_se(inc)
    rec_m, rec_se = median_with_se(rec)
    lines.append(f"  Incumbents:  ${inc_m:,.0f}  (SE ${inc_se:,.0f}, "
                 f"90% CI [${inc_m-1.645*inc_se:,.0f}, "
                 f"${inc_m+1.645*inc_se:,.0f}])")
    lines.append(f"  New leases:  ${rec_m:,.0f}  (SE ${rec_se:,.0f}, "
                 f"90% CI [${rec_m-1.645*rec_se:,.0f}, "
                 f"${rec_m+1.645*rec_se:,.0f}])")
    diff = rec_m - inc_m
    se_diff = np.sqrt(inc_se**2 + rec_se**2)
    lines.append(f"  GAP:         +${diff:,.0f}  ({100*diff/inc_m:+.1f}%)  "
                 f"SE ${se_diff:,.0f}")


def slice_table(market, by, label_map=None, order=None, name="Slice", lines=None,
                min_n_per_cell=20):
    """Generic slicer: print median rent for incumbents and recent movers
    by the categorical variable `by`, plus the gap. Skip cells with N too low."""
    lines.append(section(f"GAP BY {name.upper()}"))
    lines.append(f"{name:<25} {'N inc':>6} {'Inc med':>9} "
                 f"{'N new':>6} {'New med':>9} {'Gap $':>7} {'Gap %':>7}")
    lines.append("-" * 72)
    cats = sorted(market[by].dropna().unique()) if order is None else order
    for c in cats:
        if label_map and order is not None:
            mask_cat = market[by].map(label_map) == c
        else:
            mask_cat = market[by] == c
            display = label_map.get(c, str(c)) if label_map else str(c)
        display = c if order is not None else display
        inc = market[mask_cat & (market["HHFIRSTMOVEIN"] < 2022)]
        new = market[mask_cat & (market["HHFIRSTMOVEIN"] >= 2022)]
        if len(inc) < min_n_per_cell or len(new) < min_n_per_cell:
            lines.append(f"{str(display):<25} {len(inc):>6} {'-':>9} "
                         f"{len(new):>6} {'-':>9}   small N (<{min_n_per_cell})")
            continue
        im = weighted_quantile(inc["RENT_AMOUNT"], inc["FW"], 0.5)
        nm = weighted_quantile(new["RENT_AMOUNT"], new["FW"], 0.5)
        gd = nm - im
        gp = 100 * gd / im if im else np.nan
        lines.append(f"{str(display):<25} {len(inc):>6} ${im:>7,.0f} "
                     f"{len(new):>6} ${nm:>7,.0f} ${gd:>5,.0f} {gp:>6.1f}%")


def tenure_length_curve(market, lines):
    """Median rent by year of move-in — the curve shows how rents have risen
    over time among occupied tenancies (incumbents pay close to what the
    market was when they signed)."""
    lines.append(section(
        "TENURE-LENGTH CURVE — median market-rate rent by move-in year"))
    lines.append(f"{'Move-in year':<15} {'N':>5} {'Weighted':>10} "
                 f"{'Median':>9} {'Years held':>11}")
    lines.append("-" * 56)
    cohorts = [
        ("2023",            market["HHFIRSTMOVEIN"] == 2023, 0),
        ("2022",            market["HHFIRSTMOVEIN"] == 2022, 1),
        ("2021",            market["HHFIRSTMOVEIN"] == 2021, 2),
        ("2020",            market["HHFIRSTMOVEIN"] == 2020, 3),
        ("2019",            market["HHFIRSTMOVEIN"] == 2019, 4),
        ("2017-2018",       market["HHFIRSTMOVEIN"].between(2017, 2018), 5.5),
        ("2014-2016",       market["HHFIRSTMOVEIN"].between(2014, 2016), 8),
        ("2010-2013",       market["HHFIRSTMOVEIN"].between(2010, 2013), 11.5),
        ("2000-2009",       market["HHFIRSTMOVEIN"].between(2000, 2009), 18.5),
        ("Before 2000",     market["HHFIRSTMOVEIN"] < 2000, 25),
    ]
    for label, mask, yrs in cohorts:
        sub = market[mask]
        if len(sub) < 15:
            lines.append(f"{label:<15} {len(sub):>5}  small N")
            continue
        med = weighted_quantile(sub["RENT_AMOUNT"], sub["FW"], 0.5)
        lines.append(f"{label:<15} {len(sub):>5} {sub['FW'].sum():>10,.0f} "
                     f"${med:>7,.0f} {yrs:>10.1f}")


def boro_x_yearbuilt(market, lines):
    """Two-way slice: borough x year-built band, recent movers only.
    Tells you what 'going market rate' looks like for each unit type/era."""
    lines.append(section(
        "BOROUGH x YEAR-BUILT — median rent for new market-rate leases (recent movers, 2022-23)"))
    new = market[market["HHFIRSTMOVEIN"] >= 2022].copy()
    new["yb_band"] = new["YEARBUILT"].map(YEARBUILT_BAND)
    header = f"{'Borough':<14}" + "".join(f"{b:>17}" for b in YEARBUILT_BAND_ORDER)
    lines.append(header)
    lines.append("-" * len(header))
    for b, blbl in BORO_LABEL.items():
        row = f"{blbl:<14}"
        for band in YEARBUILT_BAND_ORDER:
            sub = new[(new["BORO"] == b) & (new["yb_band"] == band)]
            if len(sub) < 15:
                row += f"{f'(n={len(sub)})':>17}"
            else:
                med = weighted_quantile(sub["RENT_AMOUNT"], sub["FW"], 0.5)
                row += f"{f'${med:,.0f} (n={len(sub)})':>17}"
        lines.append(row)


def boro_x_bedrooms(market, lines):
    lines.append(section(
        "BOROUGH x BEDROOMS — median rent for new market-rate leases (recent movers)"))
    new = market[market["HHFIRSTMOVEIN"] >= 2022].copy()
    new["br_band"] = new["BEDROOMS"].apply(
        lambda x: "0BR (studio)" if x == 0 else
                  "1BR" if x == 1 else
                  "2BR" if x == 2 else "3+BR")
    br_order = ["0BR (studio)", "1BR", "2BR", "3+BR"]
    header = f"{'Borough':<14}" + "".join(f"{b:>18}" for b in br_order)
    lines.append(header)
    lines.append("-" * len(header))
    for b, blbl in BORO_LABEL.items():
        row = f"{blbl:<14}"
        for br in br_order:
            sub = new[(new["BORO"] == b) & (new["br_band"] == br)]
            if len(sub) < 15:
                row += f"{f'(n={len(sub)})':>18}"
            else:
                med = weighted_quantile(sub["RENT_AMOUNT"], sub["FW"], 0.5)
                row += f"{f'${med:,.0f} (n={len(sub)})':>18}"
        lines.append(row)


def gap_by_bedrooms_with_se(market, lines):
    lines.append(section(
        "GAP BY BEDROOMS — citywide, with replicate-weight SEs"))
    lines.append(f"{'Bedrooms':<14} {'N inc':>6} {'Inc med':>10} "
                 f"{'N new':>6} {'New med':>10} {'Gap $':>9} {'Gap %':>7} {'SE gap':>8}")
    lines.append("-" * 78)
    band_def = [(0, "0BR (studio)"), (1, "1BR"), (2, "2BR"), ("3+", "3+BR")]
    for code, lbl in band_def:
        if code == "3+":
            mask = market["BEDROOMS"] >= 3
        else:
            mask = market["BEDROOMS"] == code
        inc = market[mask & (market["HHFIRSTMOVEIN"] < 2022)]
        new = market[mask & (market["HHFIRSTMOVEIN"] >= 2022)]
        if len(inc) < 30 or len(new) < 30:
            lines.append(f"{lbl:<14} {len(inc):>6} {'-':>10} {len(new):>6} {'-':>10}  small N")
            continue
        im, ise = median_with_se(inc)
        nm, nse = median_with_se(new)
        gd = nm - im
        gp = 100 * gd / im
        sed = np.sqrt(ise**2 + nse**2)
        lines.append(f"{lbl:<14} {len(inc):>6} ${im:>8,.0f} {len(new):>6} "
                     f"${nm:>8,.0f} ${gd:>7,.0f} {gp:>6.1f}% ${sed:>6,.0f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(data_dir):
    renters = load(data_dir)
    market = market_subset(renters)
    lines = []
    lines.append("NYCHVS 2023 — Market-Rate Rent Gap Analysis")
    lines.append(f"Sample: {len(market):,} market-rate renter-occupied units, "
                 f"weighted to {market['FW'].sum():,.0f}")
    lines.append("Source: NYC HVS 2023 Public Use File (HPD/Census Bureau)")

    validate(renters, lines)
    headline_gap(market, lines)

    # The slicers
    market_b = market.copy()
    market_b["yb_band"] = market_b["YEARBUILT"].map(YEARBUILT_BAND)
    market_b["units_band"] = market_b["UNITS"].map(UNITS_BAND)
    market_b["br_band"] = market_b["BEDROOMS"].apply(
        lambda x: "0BR (studio)" if x == 0 else
                  "1BR" if x == 1 else
                  "2BR" if x == 2 else "3+BR")

    slice_table(market_b, "yb_band", order=YEARBUILT_BAND_ORDER,
                name="Year-built band", lines=lines)
    slice_table(market_b, "units_band", order=UNITS_BAND_ORDER,
                name="Building size", lines=lines)
    slice_table(market_b, "br_band",
                order=["0BR (studio)", "1BR", "2BR", "3+BR"],
                name="Bedrooms", lines=lines)

    # Median by borough
    slice_table(market_b, "BORO", label_map=BORO_LABEL,
                order=list(BORO_LABEL.values()), name="Borough", lines=lines)

    gap_by_bedrooms_with_se(market, lines)
    tenure_length_curve(market, lines)
    boro_x_yearbuilt(market, lines)
    boro_x_bedrooms(market, lines)

    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./nychvs-data",
                   help="Directory containing allunits_puf_23.csv "
                        "and occupied_puf_23.csv")
    p.add_argument("--out", default=None,
                   help="Optional path to write report (also prints to stdout)")
    args = p.parse_args()

    report = run(args.data_dir)
    print(report)
    if args.out:
        with open(args.out, "w") as f:
            f.write(report)
        print(f"\nReport written to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
