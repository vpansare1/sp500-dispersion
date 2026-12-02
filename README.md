# S&P 500 Dispersion Monitor

Tracks cross-sectional return dispersion across S&P 500 constituents to help
identify regime changes (bubbles, rotations, macro-driven vs stock-specific
markets).

## Layout

```
dispersion_lib.py             shared metric + chart functions
equal_weighted_history.py     one-shot ~30y equal-weighted backfill (run locally once)
daily_update.py               daily GH Action: appends the cap-weighted row,
                              incrementally extends the equal-weighted series,
                              and rebuilds ALL charts
.github/workflows/            daily cron (07:00 UTC = 2am EST / 3am EDT)
data/                         CSV datasets (committed by the action)
data/market_caps/             daily market-cap snapshots (gzip CSV)
output/                       standalone plotly HTML charts + index.html
                              (single-page dashboard: summary stats table
                              with 3y percentile/z-score regime context,
                              all charts, CSV links)
```

## Quick start

```bash
pip install -r requirements.txt
python equal_weighted_history.py   # ~5-10 min: builds the 30y history locally
git add data output && git commit && git push
```

From then on the daily action does everything: it appends one cap-weighted
row, extends the equal-weighted history with any missing recent dates (the
trailing 13 months of prices it downloads is enough to compute every metric,
so this is incremental -- no 30y re-download), refreshes the S&P 500 overlay
series, and rebuilds every chart in `output/`. The equal-weighted update is
self-healing: if the cron skips a day, the next run fills the gap from
prices. Cap-weighted gaps stay gaps (same-day market caps aren't
recoverable). The raw market-cap snapshot is archived daily so you can
recompute anything later under different definitions.

If you skip the local backfill, the action still works -- the equal-weighted
series just starts from ~today instead of 1995.

`output/index.html` is the everything-in-one-page view (regenerated on every
run). To publish it, enable GitHub Pages (Settings -> Pages -> deploy from
branch -> main, root folder) and browse to
`https://<you>.github.io/<repo>/output/`. Serving from the repo root keeps
the dashboard's relative CSV download links working.

## Dispersion definitions

| Metric | Function | Notes |
|---|---|---|
| Decile spread | `decile_spread` | mean(top 10%) − mean(bottom 10%) by horizon return. Intuitive; tail-driven. |
| Cross-sectional std | `cross_sectional_std` | Std of all constituent returns. The standard academic/industry definition; the cap-weighted version is the realized analogue of CBOE's DSPX. **Recommended primary series.** |
| MAD | `cross_sectional_mad` | Median absolute deviation — robust to a few extreme movers. |
| Interdecile range | `interdecile_range` | P90 − P10 — robust cousin of the decile spread. |

**What "robust" means here:** a robust dispersion measure is one that's
insensitive to outliers — a handful of stocks making extreme moves barely
shifts it, whereas the decile spread (built entirely from the tails) and the
cross-sectional std (which squares deviations) can both be dominated by a few
names. MAD is the median absolute deviation of constituent returns from the
cross-sectional median; the interdecile range is the 90th-minus-10th
percentile return. The comparison is the point: when the decile spread rises
but the robust measures don't, the "dispersion" is really a few extreme
movers; when all rise together, the entire cross-section is genuinely
differentiating.

Horizons: 1, 3, 6, 12 months (21/63/126/252 trading days).

## Companion regime metrics (also computed)

- **Average pairwise correlation** (126d rolling, exact average via the
  standardized-row-sum identity, evaluated every 5 days). Correlation and
  dispersion are near-mirror images; divergences are informative. Low
  correlation + high dispersion = stock-picker's / late-bubble market; high
  correlation + high dispersion = macro panic.
- **Vol dispersion**: cross-sectional std (and P90−P10) of 21d realized vols.
  Spikes when a subset of names decouples (dot-com 1999, meme stocks 2021,
  AI names 2024-25) even while index vol stays calm.
- **Average single-stock vol** vs index vol (implicit in the dashboard).
- **Regime flags**: rolling 3-year percentile / z-score of any series;
  the dashboard highlights top-decile dispersion regimes in red.

## Bad-fetch guard

yfinance intermittently returns near-empty responses (rate limiting, transient
server errors). A dispersion row computed from a thin response is garbage -- a
real incident wrote a 12-month cap-weighted spread of 1400% from a day where
only 67 of ~500 stocks came back. Three layers now prevent this:

1. **Per-batch retry** -- each batch of ~100 tickers is retried up to 3 times
   with backoff before being given up on, so one flaky request doesn't
   silently drop 100 stocks (`download_prices(retries=...)`).
2. **Coverage check** -- the daily job calls `download_prices(require_coverage=
   True)`, which raises `InsufficientDataError` if fewer than 90% of requested
   tickers return any data. The backfill leaves this off (some current tickers
   legitimately lack 30y of history).
3. **Cross-section check** -- before writing a row, the as-of date must have
   >=400 stocks with a price; otherwise it aborts.

On any of these the daily job exits non-zero, writes no row, and changes no
charts (it's idempotent -- the next run fixes it). If a bad row was already
stored before these guards existed, fix it with `--recompute-date` (below).

## Recomputing a stale/bad row

If a corrupt row was persisted (e.g. from a thin fetch before the guards, or a
price Yahoo later revised), recompute it from current data:

```bash
python daily_update.py --recompute-date 2026-07-14
```

This re-fetches (with coverage enforced), overwrites just that date's row, and
rebuilds the charts. Equal-weighted columns are exact; cap-weighted columns use
current market caps as an approximation (historical caps aren't freely
available).

## No return cap (rely on fetch guards)

An earlier version dropped single-stock returns above +/-400% as presumed
split/adjustment glitches. That was removed: it discarded *genuine* extreme
moves (semiconductor names up 500-750% in the 2026 memory supercycle were real,
not glitches) and pulled dispersion artificially low on exactly the days that
mattered. Bad-data protection now lives entirely in the download layer (retry +
coverage + cross-section guards, above), which targets the true failure mode --
thin/failed Yahoo pulls -- without touching legitimate returns. `dispersion_lib.
clean_extreme_returns` remains only as an inf/NaN cleaner.

## Data checks (suspicious prices)

Every daily run scans the downloaded prices for shapes that bad Yahoo data
leaves, and logs them to `data/price_flags.csv` and the dashboard's **Data
checks** section. Nothing is changed or removed; these are for review.

- **reversed**: a one-day move of 20%+ that gives back at least 75% of it
  within two trading days (a bad print).
- **split-like**: a one-day move matching a split ratio (-50%, +100%, -66.7%,
  ...) to within 3% that doesn't reverse (an unadjusted split).
- **latest day**: a 20%+ move on the newest date; the next run either
  confirms it (the flag disappears) or marks it reversed.

A bad price on a date can affect that day's row and the rows 1, 3, 6 and 12
months later. If one looks off, recompute it with `--recompute-date` once
Yahoo has corrected the price.

## Spike attribution

`spike_attribution.py` finds every dispersion spike and ranks the industries,
factors and themes that led and lagged around it: going **into** the peak
(the 12 months ending at it, the window the 12M spread measures) and coming
**out** of it (the 12 months after).

- **Spikes**: stretches where the equal-weighted 12M decile spread ran above
  its full-history 90th percentile, merged when less than 3 months apart,
  dated at the peak.
- **Industries**: Fama-French 49 industry portfolios (whole US market,
  value-weighted, survivorship-free).
- **Factors**: Fama-French market, size, value, profitability, investment
  and momentum (long-short).
- **Themes**: a fixed list of ETFs and indices (semis, Nasdaq-100, small caps,
  biotech, miners, banks, bitcoin, oil, gold, Treasuries...), each where its
  history covers the window.

The report opens on **beta-hedged** returns, with a toggle to raw ones.
Hedged return = group return - beta x market return over the same window (a
hedge set at the window start and held), so high-beta groups don't "lead"
just because the market rallied. Beta comes from weekly returns over the two
years before each window (at least one year required); the market is the
Fama-French total market for industries and the S&P 500 for themes. Factors are long-short already and are
shown unhedged. The CSV carries both returns, the beta and the market return.

Each spike also gets a reversal check: how the three best and three worst
groups going in did afterwards, and the rank correlation between into and
out returns (negative = leadership flipped).

It needs Yahoo, Wikipedia and the Ken French data library, so it runs in the
**Spike attribution** GitHub Action (monthly, on demand, and whenever the
script changes) and writes `output/spike_attribution.html` and
`data/spike_attribution.csv`. Options: `--pctile`, `--window`, `--merge-gap`,
`--top`.

## Caveats

- **Survivorship bias** (equal-weighted backfill): using today's members over
  30 years overstates past returns of the cross-section and slightly
  understates dispersion in crises (the worst tail — delisted names like
  Enron, Lehman, SVB — is missing). Levels are still useful for *relative*
  regime comparison; just don't treat 1990s readings as precise.
- **Yahoo Finance** is unofficial: throttling and schema changes happen.
  The snapshot aborts (exit 1) rather than write a row if <450 market caps
  come back.
- **GitHub cron is best-effort**: runs can be delayed or skipped on busy
  days. Missed days are simply gaps in the cap-weighted set (prices can be
  backfilled, same-day market caps cannot). `workflow_dispatch` lets you run
  manually.
- The 1M decile spread is noisy; the 6M/12M series are usually the cleaner
  regime indicators.

## Ideas for extension

- **Sector vs idiosyncratic decomposition**: dispersion of sector-average
  returns vs within-sector dispersion (the Wikipedia table already includes
  GICS sector). Tells you whether a regime is a sector rotation or
  single-name driven.
- **Implied dispersion**: CBOE DSPX and the implied-correlation indices
  (COR1M/COR3M) as forward-looking overlays vs these realized series.
- **Forward-return conditioning**: bucket dates by dispersion percentile and
  tabulate subsequent 6-12M index returns / drawdowns — the actual test of
  whether high dispersion flags bubbles.
- **Breadth**: % of members above their 200dma; divergence between breadth
  and index level is a classic late-cycle signal that pairs naturally with
  rising dispersion.
- **Winner concentration**: share of index return explained by the top 10
  contributors (needs the cap snapshots this repo is already archiving).
