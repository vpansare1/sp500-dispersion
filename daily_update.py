"""
Daily update -- run by GitHub Actions after the close. Updates BOTH datasets
and rebuilds every chart:

Cap-weighted (built forward, since free historical market caps don't exist):
    1. Fetch current constituents + market caps.
    2. Compute today's cap-weighted dispersion row, append idempotently to
       data/capweighted_dispersion.csv.
    3. Archive today's market caps to data/market_caps/YYYY-MM-DD.csv.gz.

Equal-weighted (extends the local backfill incrementally):
    4. Using the same trailing ~13 months of prices, compute equal-weighted
       metrics for every date after the last row of
       data/equal_weighted_dispersion.csv and append them. Because prices are
       recoverable, this self-heals: if the action skips a few days, the next
       run fills the gap (unlike cap weights, which can't be backfilled).

Charts:
    5. Rebuild all output/*.html from the accumulated CSVs.

Run:  python daily_update.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import dispersion_lib as dl

DATA_DIR = Path("data")
CAPS_DIR = DATA_DIR / "market_caps"
OUT_DIR = Path("output")
CW_CSV = DATA_DIR / "capweighted_dispersion.csv"
EW_CSV = DATA_DIR / "equal_weighted_dispersion.csv"
SPX_CSV = DATA_DIR / "spx.csv"
FLAGS_CSV = DATA_DIR / "price_flags.csv"
LOOKBACK = "400d"  # ~13 months of trading data covers the 12M horizon
SPX_START = "1994-01-01"


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, index_col="date", parse_dates=True)


def update_cap_weighted(prices: pd.DataFrame, caps: pd.Series,
                        members: pd.DataFrame,
                        archive_caps: bool = True) -> pd.DataFrame:
    """Compute the cap-weighted row for the LAST date in `prices` (idempotent
    overwrite) and, unless disabled, archive the market-cap snapshot.

    For a recompute of a historical date, pass a `prices` window ending on that
    date. Note: market caps are current (historical caps aren't freely
    available), so a recomputed cap-weighted row uses today's weights as an
    approximation -- the equal-weighted columns in the same row are exact.
    """
    asof = prices.index[-1]
    # even with good overall coverage, the final-date cross-section can be thin
    # if many stocks lack that day's price; refuse to write a row from too few
    n_asof = int(prices.iloc[-1].notna().sum())
    if n_asof < 400:
        raise dl.InsufficientDataError(
            f"only {n_asof} stocks have a price on {asof.date()}; "
            "cross-section too thin to compute reliable dispersion")
    row: dict[str, float] = {}
    for label, window in dl.HORIZONS.items():
        if len(prices) <= window:
            print(f"not enough history for {label}", file=sys.stderr)
            continue
        rets = prices.iloc[-1] / prices.iloc[-1 - window] - 1.0
        rets = dl.clean_extreme_returns(rets)  # inf/nan cleaning only (no cap)
        row[f"cw_spread_{label}"] = dl.decile_spread(rets, weights=caps)
        row[f"cw_xs_std_{label}"] = dl.cross_sectional_std(rets, weights=caps)
        row[f"ew_spread_{label}"] = dl.decile_spread(rets)
        row[f"ew_xs_std_{label}"] = dl.cross_sectional_std(rets)
        row[f"mad_{label}"] = dl.cross_sectional_mad(rets)
        row[f"idr_{label}"] = dl.interdecile_range(rets)
    row["n_stocks"] = int(prices.iloc[-1].notna().sum())
    row["total_mcap"] = float(caps.sum())

    new = pd.DataFrame(row, index=pd.Index([asof.normalize()], name="date"))
    hist = _read_csv(CW_CSV)
    if hist is not None:
        hist = pd.concat([hist[~hist.index.isin(new.index)], new]).sort_index()
    else:
        hist = new
    hist.to_csv(CW_CSV, float_format="%.6f")
    print(f"cap-weighted dataset: {len(hist)} rows"
          f" (row for {asof.date()} written)")

    if archive_caps:
        snap = members.set_index("ticker").join(caps).dropna(subset=["market_cap"])
        snap.to_csv(CAPS_DIR / f"{asof.date()}.csv.gz", compression="gzip")
    return hist


def update_equal_weighted(prices: pd.DataFrame,
                          overwrite_dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Compute equal-weighted metrics over the trailing window and merge into
    the stored CSV.

    Normal mode: append all rows newer than the existing CSV max
    (self-healing across missed runs). If `overwrite_dates` is given, rows for
    those dates are recomputed from current prices and overwrite the stored
    values (used by --recompute-date to fix stale rows)."""
    combined = dl.compute_equal_weighted_metrics(prices, corr_step=1)
    combined = combined.dropna(subset=["spread_1M"])

    hist = _read_csv(EW_CSV)
    if hist is None:
        print("WARNING: no equal-weighted backfill found; starting a short "
              "series from the trailing window. Run equal_weighted_history.py "
              "locally for the full ~30y history.", file=sys.stderr)
        merged = combined
    else:
        cols = hist.columns.intersection(combined.columns)
        if overwrite_dates is not None:
            repl = combined.loc[combined.index.isin(overwrite_dates), cols]
            merged = pd.concat([hist, repl])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            print(f"equal-weighted dataset: recomputed {len(repl)} row(s)")
        else:
            new = combined.loc[combined.index > hist.index.max()]
            merged = pd.concat([hist, new[cols]])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            print(f"equal-weighted dataset: +{len(new)} rows -> {len(merged)} total")
    merged.to_csv(EW_CSV, index_label="date", float_format="%.6f")
    return merged


def refresh_spx() -> pd.Series:
    """Full S&P 500 index history for chart overlays (single ticker, cheap)."""
    spx = dl.download_prices(["^GSPC"], start=SPX_START).iloc[:, 0]
    spx = spx.rename("S&P 500").dropna()
    spx.to_csv(SPX_CSV, index_label="date")
    return spx


def update_price_flags(prices: pd.DataFrame) -> pd.DataFrame:
    """Re-check every date in this fetch for suspicious prices and merge the
    result into data/price_flags.csv. Flags only: no price or row changes.

    Dates covered by the fetch are judged afresh each run, so a 'latest day'
    flag becomes 'reversed' if the move unwinds the next day, or disappears
    if it holds (a real move). Flags older than the fetch are kept as a log.
    """
    new = dl.find_bad_prints(prices)
    new["date"] = pd.to_datetime(new["date"])
    lo, hi = prices.index.min(), prices.index.max()
    if FLAGS_CSV.exists():
        old = pd.read_csv(FLAGS_CSV, parse_dates=["date"])
        old = old[(old["date"] < lo) | (old["date"] > hi)]
        merged = pd.concat([old, new], ignore_index=True)
    else:
        merged = new
    merged = merged.sort_values(["date", "ticker"], ascending=[False, True])
    merged.to_csv(FLAGS_CSV, index=False, date_format="%Y-%m-%d")
    if len(new):
        print(f"price check: {len(new)} suspicious price(s) in this fetch "
              f"({', '.join(new['status'].value_counts().index)}); "
              f"see {FLAGS_CSV}")
    else:
        print("price check: no suspicious prices in this fetch")
    return merged


def drop_thin_dates(prices: pd.DataFrame, frac: float = 0.9) -> pd.DataFrame:
    """Remove intermediate trading days where Yahoo returned prices for only a
    fraction of the universe.

    The as-of guard in update_cap_weighted only checks the LATEST date. But the
    equal-weighted step back-fills every date since the last stored row, so a
    thin day in the middle of the window (e.g. a day whose own run aborted)
    would otherwise be written from a handful of stocks -- this is how
    2026-09-22 got stored from 60 of 503 names, which also distorted the next
    day's vol/correlation columns. Dropping the thin row means that date is
    simply skipped (fix it later with --recompute-date) instead of stored wrong.

    The final row is left alone so the existing as-of check still aborts the
    run when today's data is thin.
    """
    counts = prices.notna().sum(axis=1)
    threshold = frac * counts.median()
    thin = counts < threshold
    thin.iloc[-1] = False
    if thin.any():
        bad = ", ".join(f"{d.date()} ({int(counts[d])} stocks)" for d in counts[thin].index)
        print(f"WARNING: skipping thin price rows: {bad}. These dates will be "
              "missing from the dataset; once Yahoo has the data, fill them "
              "with --recompute-date.", file=sys.stderr)
    return prices.loc[~thin]


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Daily dispersion update / recompute")
    ap.add_argument("--recompute-date", metavar="YYYY-MM-DD", default=None,
                    help="Recompute and overwrite the stored row for this date "
                         "(fixes a stale row from when data was temporarily bad). "
                         "Re-fetches current prices; cap-weighted columns use "
                         "current market caps as an approximation, equal-weighted "
                         "columns are exact.")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    CAPS_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    members = dl.get_sp500_constituents()
    tickers = members["ticker"].tolist()
    print(f"{len(tickers)} constituents")

    print("Fetching market caps...")
    caps = dl.get_market_caps(tickers)
    if len(caps) < 450:
        print(f"only {len(caps)} market caps retrieved -- aborting to avoid "
              "writing a bad row", file=sys.stderr)
        return 1

    try:
        if args.recompute_date:
            target = pd.Timestamp(args.recompute_date).normalize()
            # need history ending AT the target date, with enough lead for 12M
            start = (target - pd.Timedelta("500d")).strftime("%Y-%m-%d")
            end = (target + pd.Timedelta("1d")).strftime("%Y-%m-%d")
            print(f"Recompute mode: fetching prices through {target.date()}...")
            prices = dl.download_prices(tickers, start=start, end=end,
                                        require_coverage=True).dropna(axis=1, how="all")
            prices = drop_thin_dates(prices.loc[:target])
            update_price_flags(prices)
            if len(prices) == 0 or prices.index[-1].normalize() != target:
                print(f"target date {target.date()} not a trading day / not in data "
                      f"(last available: {prices.index[-1].date() if len(prices) else 'none'})",
                      file=sys.stderr)
                return 1
            cw_hist = update_cap_weighted(prices, caps, members, archive_caps=False)
            ew_hist = update_equal_weighted(prices,
                                            overwrite_dates=pd.DatetimeIndex([target]))
            print(f"Recomputed {target.date()}. Rebuilding charts...")
        else:
            print("Downloading trailing prices...")
            start = (pd.Timestamp.now("UTC") - pd.Timedelta(LOOKBACK)).strftime("%Y-%m-%d")
            prices = dl.download_prices(tickers, start=start,
                                        require_coverage=True).dropna(axis=1, how="all")
            prices = drop_thin_dates(prices)
            update_price_flags(prices)
            print(f"as of {prices.index[-1].date()}: {prices.shape[1]} stocks")
            cw_hist = update_cap_weighted(prices, caps, members)
            ew_hist = update_equal_weighted(prices)
    except dl.InsufficientDataError as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        print("No row written and no charts changed; re-run later "
              "(the daily job is idempotent).", file=sys.stderr)
        return 1

    print("Rebuilding charts...")
    try:
        spx = refresh_spx()
    except Exception as exc:  # noqa: BLE001 - fall back to cached levels
        print(f"SPX refresh failed ({exc}); using cached data/spx.csv",
              file=sys.stderr)
        cached = _read_csv(SPX_CSV)
        if cached is None:
            print("no cached SPX either -- aborting", file=sys.stderr)
            return 1
        spx = cached.iloc[:, 0].rename("S&P 500")
    dl.build_cap_weighted_charts(cw_hist, OUT_DIR)
    dl.build_equal_weighted_charts(ew_hist, spx, OUT_DIR)
    flags = (pd.read_csv(FLAGS_CSV, parse_dates=["date"])
             if FLAGS_CSV.exists() else None)
    dl.build_index_dashboard(ew_hist, cw_hist, spx, OUT_DIR, flags=flags)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
