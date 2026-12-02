"""
Spike attribution: which industries, factors and themes led and
lagged going INTO and coming OUT OF each dispersion spike.

A spike is an episode where the equal-weighted 12M decile spread runs above
the 90th percentile of its full history. Episodes less than ~3 months apart
are merged, and each spike is dated at its peak. For every spike the script
compares returns over the 12 months ending at the peak ("into" -- the same
window the 12M dispersion measures) with the 12 months after it ("out of";
partial for a spike less than a year old).

Groups
  Industries  Fama-French 49 industry portfolios: value-weighted, whole US
              market, survivorship-free (Ken French data library).
  Factors     Fama-French 5 factors + momentum, long-short.
  Themes      A fixed list of ETFs / indices, each where its history allows.

GICS sectors were dropped (2026-12): 11 sectors were too coarse (tech lumped
semis with software) and leaned on Yahoo's patchy early-1990s stock prices.
Today's S&P 500 members still supply the "average member" benchmark.

Outputs data/spike_attribution.csv (long format) and
output/spike_attribution.html. Needs network access (Yahoo, Wikipedia, Ken
French library), so it runs in the "Spike attribution" GitHub Action.

    python spike_attribution.py
    python spike_attribution.py --pctile 0.95 --window 126
"""

from __future__ import annotations

import argparse
import html
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import dispersion_lib as dl

DATA_DIR = Path("data")
OUT_DIR = Path("output")
EW_CSV = DATA_DIR / "equal_weighted_dispersion.csv"
SPX_CSV = DATA_DIR / "spx.csv"
OUT_CSV = DATA_DIR / "spike_attribution.csv"
OUT_HTML = OUT_DIR / "spike_attribution.html"

SPIKE_METRIC = "spread_12M"
PRICE_START = "1992-01-01"   # two years of beta history before the first window
BETA_WEEKS = 104             # beta estimated from 2 years of weekly returns...
BETA_MIN_WEEKS = 52          # ...and at least 1 year of them
THEME_MARKET = "^GSPC"       # benchmark for hedging themes
BETA_RANGE = (-1.0, 3.0)     # betas outside this are flagged in the report
FRENCH_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
              "{}_CSV.zip")

FAMILIES = ["Industry", "Factor", "Theme"]
PLURAL = {"Industry": "Industries", "Factor": "Factors",
          "Theme": "Themes"}
FAMILY_NOTES = {
    "Industry": "Fama-French 49 industries, value-weighted, whole US market",
    "Factor": "Fama-French long-short factors",
    "Theme": "ETFs and indices, where their history covers the window",
}

FACTORS = {
    "Mkt-RF": "Market minus T-bills",
    "SMB": "Size: small minus big",
    "HML": "Value minus growth",
    "RMW": "Profitability: robust minus weak",
    "CMA": "Investment: conservative minus aggressive",
    "Mom": "Momentum: winners minus losers",
}

FF49_NAMES = {
    "Agric": "Agriculture", "Food": "Food products", "Soda": "Candy & soda",
    "Beer": "Beer & liquor", "Smoke": "Tobacco", "Toys": "Recreation",
    "Fun": "Entertainment", "Books": "Printing & publishing",
    "Hshld": "Consumer goods", "Clths": "Apparel",
    "Hlth": "Healthcare services", "MedEq": "Medical equipment",
    "Drugs": "Pharmaceuticals", "Chems": "Chemicals",
    "Rubbr": "Rubber & plastics", "Txtls": "Textiles",
    "BldMt": "Construction materials", "Cnstr": "Construction",
    "Steel": "Steel", "FabPr": "Fabricated products", "Mach": "Machinery",
    "ElcEq": "Electrical equipment", "Autos": "Autos & trucks",
    "Aero": "Aircraft", "Ships": "Ships & railroad equipment",
    "Guns": "Defense", "Gold": "Precious metals",
    "Mines": "Industrial metal mining", "Coal": "Coal",
    "Oil": "Oil & gas", "Util": "Utilities", "Telcm": "Communication",
    "PerSv": "Personal services", "BusSv": "Business services",
    "Hardw": "Computer hardware", "Softw": "Software",
    "Chips": "Electronic equipment & chips",
    "LabEq": "Measuring & control equipment", "Paper": "Business supplies",
    "Boxes": "Shipping containers", "Trans": "Transportation",
    "Whlsl": "Wholesale", "Rtail": "Retail",
    "Meals": "Restaurants & hotels", "Banks": "Banking",
    "Insur": "Insurance", "RlEst": "Real estate",
    "Fin": "Trading & asset management", "Other": "Other",
}

THEMES = [
    ("Semiconductors (PHLX SOX)", "^SOX"),
    ("Nasdaq-100", "^NDX"),
    ("Small caps (Russell 2000)", "^RUT"),
    ("Biotech (Nasdaq Biotech)", "^NBI"),
    ("Gold & silver miners (XAU)", "^XAU"),
    ("Banks (KBW Bank)", "^BKX"),
    ("Transports (Dow Transports)", "^DJT"),
    ("Utilities (Dow Utilities)", "^DJU"),
    ("Software (IGV)", "IGV"),
    ("Homebuilders (XHB)", "XHB"),
    ("Regional banks (KRE)", "KRE"),
    ("Clean energy (ICLN)", "ICLN"),
    ("Speculative growth (ARKK)", "ARKK"),
    ("Bitcoin", "BTC-USD"),
    ("Emerging markets (EEM)", "EEM"),
    ("Long Treasuries (TLT)", "TLT"),
    ("REITs (VNQ)", "VNQ"),
    ("Gold", "GC=F"),
    ("Crude oil", "CL=F"),
    ("US dollar index", "DX-Y.NYB"),
]


# --------------------------------------------------------------------------
# Spikes and windows
# --------------------------------------------------------------------------
def find_spikes(s: pd.Series, pctile: float = 0.90,
                merge_gap: int = 63) -> tuple[list[dict], float]:
    """Episodes where `s` exceeds its full-history `pctile`, merged when the
    gap between them is <= `merge_gap` trading days. Each is dated at its
    peak; `peak_i` is the peak's position in `s.dropna()`."""
    s = s.dropna()
    thr = float(s.quantile(pctile))
    pos = np.flatnonzero(s.values > thr)
    if not len(pos):
        return [], thr
    groups = [[pos[0], pos[0]]]
    for p in pos[1:]:
        if p - groups[-1][1] <= merge_gap:
            groups[-1][1] = p
        else:
            groups.append([p, p])
    spikes = []
    for a, b in groups:
        peak_i = a + int(np.argmax(s.values[a:b + 1]))
        spikes.append({"start": s.index[a], "end": s.index[b],
                       "peak": s.index[peak_i], "peak_i": peak_i,
                       "peak_value": float(s.iloc[peak_i])})
    return spikes, thr


def spike_windows(cal: pd.DatetimeIndex, peak: pd.Timestamp, n: int) -> dict:
    """'into' = n trading days ending at the peak; 'out' = n trading days
    after it. Positions are counted on `cal` (the S&P 500 trading calendar,
    which starts a year before the dispersion series), and a window that runs
    off either end of it is cut short and flagged partial."""
    i = int(cal.get_indexer([peak], method="pad")[0])
    j = min(i + n, len(cal) - 1)
    return {"into": (cal[max(i - n, 0)], cal[i], i - n < 0),
            "out": (cal[i], cal[j], i + n > len(cal) - 1)}


# --------------------------------------------------------------------------
# Returns over a window
# --------------------------------------------------------------------------
def price_return(px: pd.DataFrame, a: pd.Timestamp,
                 b: pd.Timestamp) -> pd.Series:
    """Per-column return from the last price on/before `a` to the last price
    on/before `b`. NaN where a column has no price yet at `a`."""
    ff = px.sort_index().ffill(limit=5)
    before_a, before_b = ff.loc[:a], ff.loc[:b]
    if before_a.empty or before_b.empty:
        return pd.Series(np.nan, index=px.columns)
    pa, pb = before_a.iloc[-1], before_b.iloc[-1]
    # a series whose history starts after `a` has no starting price -- skip
    # it rather than measure from some later date
    first = px.apply(lambda c: c.first_valid_index())
    started = first.notna() & (first <= a)
    return (pb / pa - 1.0).where(started)


def compound(r: pd.DataFrame, a: pd.Timestamp,
             b: pd.Timestamp) -> tuple[pd.Series, pd.Timestamp | None]:
    """Compound daily returns over (a, b]. Also returns the last date
    actually covered, which is earlier than b when the source lags."""
    seg = r.loc[(r.index > a) & (r.index <= b)]
    if seg.empty:
        return pd.Series(np.nan, index=r.columns), None
    return (1.0 + seg).prod(min_count=1) - 1.0, seg.index.max()


# --------------------------------------------------------------------------
# Data loading (network)
# --------------------------------------------------------------------------
def load_french(name: str) -> pd.DataFrame:
    """First table of a Ken French daily CSV zip, as decimal returns."""
    import requests

    resp = requests.get(FRENCH_URL.format(name),
                        headers={"User-Agent": dl.USER_AGENT}, timeout=120)
    resp.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    text = zf.read(zf.namelist()[0]).decode("latin-1")

    blocks, cols, rows = [], None, []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(","):                       # column header line
            if cols and rows:
                blocks.append((cols, rows))
            cols, rows = [c.strip() for c in s.split(",")[1:]], []
        elif cols is not None and re.match(r"^\d{8}\s*,", s):
            rows.append(s)
        elif cols is not None and rows and not s:   # blank line ends a block
            blocks.append((cols, rows))
            cols, rows = None, []
    if cols and rows:
        blocks.append((cols, rows))
    if not blocks:
        raise ValueError(f"no data table found in {name}")

    cols, rows = blocks[0]
    df = pd.read_csv(io.StringIO("\n".join(rows)), header=None)
    df.index = pd.to_datetime(df.pop(0).astype(str), format="%Y%m%d")
    df.index.name = "date"
    df.columns = cols[:df.shape[1]]
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.where(df > -99) / 100.0               # -99.99 / -999 = missing


def _retry_missing(px: pd.DataFrame, tickers: list[str], warnings: list[str],
                   what: str) -> pd.DataFrame:
    """yfinance sometimes drops a ticker from a batch without an error, which
    would silently shift an average (one missing stock once moved a 1998
    sector return by 30 points between two runs). Retry those tickers in
    small batches, and report any that still have no data."""
    px = px.dropna(axis=1, how="all")
    missing = [t for t in tickers if t not in px.columns]
    if missing:
        print(f"retrying {len(missing)} ticker(s) with no data: {missing}")
        try:
            extra = dl.download_prices(missing, start=PRICE_START,
                                       batch_size=5).dropna(axis=1, how="all")
            extra = extra[[c for c in extra.columns if c in missing]]
            px = px.join(extra, how="outer")
        except Exception as exc:  # noqa: BLE001
            print(f"retry failed: {exc}", file=sys.stderr)
        missing = [t for t in tickers if t not in px.columns]
    if missing:
        warnings.append(f"No price data for {len(missing)} {what} ticker(s), "
                        f"left out of the averages: {', '.join(missing)}")
    return px


def load_inputs() -> dict:
    """Everything except the dispersion history. A source that fails is
    reported and skipped, so one dead feed doesn't sink the whole report."""
    data: dict = {"warnings": []}

    members = dl.get_sp500_constituents()
    print(f"{len(members)} constituents; downloading prices since {PRICE_START}...")
    tickers = members["ticker"].tolist()
    prices = dl.download_prices(tickers, start=PRICE_START)
    prices = _retry_missing(prices, tickers, data["warnings"], "S&P 500 member")
    data["prices"] = prices

    try:
        ff49 = load_french("49_Industry_Portfolios_daily")
        data["ff49"] = ff49.rename(columns=lambda c: FF49_NAMES.get(c, c))
    except Exception as exc:  # noqa: BLE001
        data["warnings"].append(f"Fama-French industries unavailable: {exc}")
    try:
        f5 = load_french("F-F_Research_Data_5_Factors_2x3_daily")
        mom = load_french("F-F_Momentum_Factor_daily")
        mom.columns = ["Mom"]
        # total US market return, the benchmark for hedging industries
        data["ff_mkt"] = (f5["Mkt-RF"] + f5["RF"]).to_frame("Market")
        fac = f5.drop(columns=["RF"], errors="ignore").join(mom, how="outer")
        data["factors"] = fac.rename(columns=FACTORS)
    except Exception as exc:  # noqa: BLE001
        data["warnings"].append(f"Fama-French factors unavailable: {exc}")
    try:
        tick = [t for _, t in THEMES] + [THEME_MARKET]
        px = dl.download_prices(tick, start=PRICE_START)
        px = _retry_missing(px, tick, data["warnings"], "theme")
        if THEME_MARKET in px.columns:
            data["theme_mkt"] = px.pop(THEME_MARKET)
        data["themes"] = px.rename(columns={t: n for n, t in THEMES})
    except Exception as exc:  # noqa: BLE001
        data["warnings"].append(f"Theme prices unavailable: {exc}")
    return data


# --------------------------------------------------------------------------
# Beta hedging
# --------------------------------------------------------------------------
def weekly_from_prices(px: pd.DataFrame) -> pd.DataFrame:
    return px.resample("W-FRI").last().pct_change(fill_method=None)


def weekly_from_daily(r: pd.DataFrame) -> pd.DataFrame:
    return (1.0 + r).resample("W-FRI").prod(min_count=1) - 1.0


def estimate_betas(gw: pd.DataFrame, mw: pd.Series,
                   before: pd.Timestamp) -> pd.Series:
    """Beta of each column of weekly returns `gw` on market `mw`, from the
    BETA_WEEKS weeks ending before `before` (so no hindsight). NaN where
    fewer than BETA_MIN_WEEKS weeks are available."""
    g = gw.loc[gw.index < before].tail(BETA_WEEKS)
    m = mw.reindex(g.index)
    out = {}
    for col in g.columns:
        ok = g[col].notna() & m.notna()
        if ok.sum() < BETA_MIN_WEEKS:
            out[col] = np.nan
            continue
        x, y = m[ok] - m[ok].mean(), g[col][ok] - g[col][ok].mean()
        var = float((x * x).sum())
        out[col] = float((x * y).sum()) / var if var > 0 else np.nan
    return pd.Series(out, dtype=float)


def weekly_inputs(data: dict, spx: pd.Series) -> dict:
    """Weekly (group returns, market returns) for each hedged family.
    Industries are hedged against the Fama-French total market (both
    value-weighted), themes against the S&P 500."""
    w = {}
    if "ff49" in data and "ff_mkt" in data:
        w["Industry"] = (weekly_from_daily(data["ff49"]),
                         weekly_from_daily(data["ff_mkt"]).iloc[:, 0])
    if "themes" in data:
        mkt = data.get("theme_mkt", spx)
        w["Theme"] = (weekly_from_prices(data["themes"]),
                      weekly_from_prices(mkt.to_frame()).iloc[:, 0])
    return w


# --------------------------------------------------------------------------
# Attribution
# --------------------------------------------------------------------------
def attribute(spikes: list[dict], n: int, data: dict,
              spx: pd.Series) -> pd.DataFrame:
    """One row per (spike, family, group, window): the raw return, and for
    industries and themes the beta, the market's return over the
    same window, and the hedged return = return - beta * market return
    (a static hedge set at the window start and held to its end)."""
    rows = []
    weekly = weekly_inputs(data, spx)

    def add(spike, family, group, window, a, b, ret, partial, nn=None,
            beta=np.nan, mkt=np.nan):
        if pd.isna(ret):
            return
        hedged = ret - beta * mkt if not (pd.isna(beta) or pd.isna(mkt)) else np.nan
        rows.append({"spike_peak": spike["peak"].date(), "family": family,
                     "group": group, "window": window, "start": a.date(),
                     "end": b.date(), "return": round(float(ret), 6),
                     "n": nn, "partial": bool(partial),
                     "beta": None if pd.isna(beta) else round(float(beta), 4),
                     "market_return": None if pd.isna(mkt) else round(float(mkt), 6),
                     "hedged": None if pd.isna(hedged) else round(float(hedged), 6)})

    def betas(family, a):
        if family not in weekly:
            return pd.Series(dtype=float)
        return estimate_betas(*weekly[family], a)

    for sp in spikes:
        for window, (a, b, partial) in spike_windows(spx.index, sp["peak"], n).items():
            # benchmarks
            spx_r = price_return(spx.to_frame(), a, b).iloc[0]
            add(sp, "Benchmark", "S&P 500 index", window, a, b, spx_r, partial)

            # equal-weighted average of today's members, as context
            stock_r = price_return(data["prices"], a, b).dropna()
            add(sp, "Benchmark", "Average S&P 500 member", window, a, b,
                stock_r.mean(), partial, len(stock_r))

            # Fama-French industries & factors: compound daily returns
            for key, family in (("ff49", "Industry"), ("factors", "Factor")):
                if key not in data:
                    continue
                r, last = compound(data[key], a, b)
                if last is None:
                    continue
                cut = partial or last < b - pd.Timedelta(days=5)
                bs, mkt = pd.Series(dtype=float), np.nan
                if family == "Industry" and "ff_mkt" in data:
                    bs = betas("Industry", a)
                    mkt = compound(data["ff_mkt"], a, b)[0].iloc[0]
                for name, ret in r.items():
                    add(sp, family, name, window, a, min(last, b), ret, cut,
                        beta=bs.get(name, np.nan), mkt=mkt)

            if "themes" in data:
                bs = betas("Theme", a)
                for name, ret in price_return(data["themes"], a, b).items():
                    add(sp, "Theme", name, window, a, b, ret, partial,
                        beta=bs.get(name, np.nan), mkt=spx_r)
    return pd.DataFrame(rows)


def rank_corr(x: pd.Series, y: pd.Series) -> float:
    """Spearman correlation without scipy."""
    both = pd.concat([x, y], axis=1).dropna()
    if len(both) < 4:
        return float("nan")
    rk = both.rank()
    return float(rk.iloc[:, 0].corr(rk.iloc[:, 1]))


def reversal_stats(res: pd.DataFrame, peak, family: str, k: int = 3,
                   col: str = "return") -> dict:
    """How did the into-window leaders and laggards do afterwards?
    `col` is "return" (raw) or "hedged"."""
    sub = res[(res["spike_peak"] == peak) & (res["family"] == family)]
    into = sub[sub["window"] == "into"].set_index("group")[col].dropna()
    out = sub[sub["window"] == "out"].set_index("group")[col].dropna()
    if into.empty or out.empty:
        return {}
    top = into.nlargest(k).index
    bot = into.nsmallest(k).index
    return {"corr": rank_corr(into, out),
            "leaders_out": float(out.reindex(top).mean()),
            "laggards_out": float(out.reindex(bot).mean())}


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
INTO_COLOR = "#257de0"   # categorical slot 1: into the peak
OUT_COLOR = "#f47230"    # categorical slot 2: after the peak
WINDOW_LABEL = {"into": "Into the peak", "out": "After the peak"}
RETURN_HEAD = (f'Return: <span class="sw" style="background:{INTO_COLOR}"></span>'
               f'into the peak <span class="sw" style="background:{OUT_COLOR}">'
               f'</span>after the peak')

CSS = dl._INDEX_CSS + """
.spike h2{font-size:17px}
.sub{color:#666;font-size:13px;margin:0 4px 10px}
.rev{font-size:13px;color:#444;margin:4px 4px 8px;line-height:1.5}
.tag{display:inline-block;font-size:11px;color:#8a5a00;background:#fff4d6;
     border-radius:4px;padding:1px 6px;margin-left:6px}
.legend{font-size:13px;color:#333;margin:6px 4px 10px;line-height:1.7}
.legend .sw{display:inline-block;width:12px;height:12px;border-radius:3px;
            vertical-align:-1px;margin-right:6px}
.legend .item{margin-right:22px}
.legend .bench{color:#666}
@media (max-width:860px){main{padding:12px 12px 40px}}
.scroll{overflow-x:auto}
/* ranked tables with inline bars */
table.rk{width:100%;border-collapse:collapse;font-size:13px}
table.rk th,table.rk td{padding:4px 8px;border-bottom:1px solid #f0f0f0;
  text-align:left;vertical-align:middle}
table.rk thead th{font-size:12px;color:#555;font-weight:600;
  border-bottom:2px solid #ddd;white-space:nowrap}
table.rk thead th.on{color:#111}
table.rk td.num{color:#888;width:34px;text-align:right;white-space:nowrap}
table.rk td.name{min-width:150px}
table.rk tr.grp td{background:#f3f5f8;font-weight:600;font-size:12px;
  color:#333;padding:5px 8px;border-bottom:1px solid #e2e6eb}
table.rk tr.grp .sw{display:inline-block;width:10px;height:10px;
  border-radius:2px;margin-right:6px;vertical-align:0}
table.rk tr.pairstart td{border-top:10px solid #fff}
.rnk b{color:#111;font-weight:600}
table.rk tr.pairgap td{border-top:6px solid #fff}
table.rk td.role{color:#555;white-space:nowrap;width:120px}
.bar{display:flex;align-items:center;gap:6px;white-space:nowrap}
.bars{display:flex;flex-direction:column;gap:3px}
.wl{width:34px;color:#888;font-size:11px;flex:none}
.track{position:relative;width:220px;height:12px;flex:none}
.track .zero{position:absolute;top:-2px;bottom:-2px;width:1px;background:#9a9a9a}
.track .fill{position:absolute;top:1px;height:10px;border-radius:2px}
.val{font-variant-numeric:tabular-nums;min-width:52px;color:#222}
.rnk{color:#888;font-size:11px;font-variant-numeric:tabular-nums}
.fam{margin:14px 0 6px}
.fam h3{font-size:15px;margin:4px 4px 2px}
.fam .note{margin:0 4px 6px}
table.rk th .sw{display:inline-block;width:10px;height:10px;
  border-radius:2px;margin:0 5px 0 8px;vertical-align:0}
table.rk{min-width:560px;max-width:820px}
.cards>div{min-width:0}  /* let grid cells shrink; tables scroll */
.cards{display:grid;grid-template-columns:1fr;gap:4px}
.card{border-top:1px solid #e6e6e6;padding:10px 0 4px}
.card h3{font-size:15px;margin:4px 4px 2px}
.card h3 a{color:#1f77b4;text-decoration:none}
.card .sub{margin-bottom:6px}
p.dl{font-size:13px;margin:8px 4px}
.toggle{display:inline-flex;margin-top:10px;border:1px solid #cfd6de;
        border-radius:7px;overflow:hidden}
.toggle button{font:inherit;font-size:13px;padding:6px 14px;border:0;
               background:#fff;color:#333;cursor:pointer;min-height:32px}
.toggle button+button{border-left:1px solid #cfd6de}
.toggle button[aria-pressed="true"]{background:#257de0;color:#fff}
.toggle button:focus-visible{outline:2px solid #257de0;outline-offset:2px}
.view[hidden]{display:none}
"""

VIEWS = {
    "hedged": {"col": "hedged", "label": "Beta-hedged"},
    "raw": {"col": "return", "label": "Raw returns"},
}


def _pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:+.0%}" if abs(x) >= 0.995 else f"{x:+.1%}"


def _col(family: str, col: str) -> str:
    """Factors are long-short and benchmarks are the markets themselves, so
    both always show their raw return."""
    return "return" if family in ("Factor", "Benchmark") else col


def _rows(res: pd.DataFrame, peak, family: str, window: str) -> pd.DataFrame:
    sub = res[(res["spike_peak"] == peak) & (res["family"] == family)
              & (res["window"] == window)]
    return sub.set_index("group")


def _returns(res: pd.DataFrame, peak, family: str, window: str,
             col: str = "return") -> pd.Series:
    return _rows(res, peak, family, window)[_col(family, col)].astype(float)


def _window_span(res: pd.DataFrame, peak, window: str,
                 family: str | None = None) -> tuple[str, str, bool]:
    sub = res[(res["spike_peak"] == peak) & (res["window"] == window)]
    if family:
        sub = sub[sub["family"] == family]
    return str(sub["start"].min()), str(sub["end"].max()), bool(sub["partial"].any())


def _tip(res, peak, family, window, group, col) -> str:
    """Tooltip for a hedged value: the raw return and beta behind it."""
    if _col(family, col) != "hedged":
        return ""
    rows = _rows(res, peak, family, window)
    if group not in rows.index:
        return ""
    r = rows.loc[group]
    if pd.isna(r["beta"]):
        return "no beta: under a year of history before the window"
    return f"raw {_pct(r['return'])}, beta {r['beta']:.2f}"


def _scale(values) -> tuple[float, float]:
    v = [x for x in values if not pd.isna(x)]
    lo, hi = min(v + [0.0]), max(v + [0.0])
    return (lo, hi) if hi > lo else (lo - 0.05, hi + 0.05)


def _bar(v: float, scale: tuple[float, float], color: str, tip: str = "",
         rank: str = "", label: str = "") -> str:
    """Inline diverging bar on a shared scale, with its value (and optional
    rank in the other window) beside it."""
    lo, hi = scale
    z = (0.0 - lo) / (hi - lo) * 100
    if pd.isna(v):
        fill = ""
    else:
        x = (v - lo) / (hi - lo) * 100
        left, width = min(x, z), max(abs(x - z), 0.6)
        fill = (f'<span class="fill" style="left:{left:.1f}%;width:{width:.1f}%;'
                f'background:{color}"></span>')
    title = f' title="{html.escape(tip)}"' if tip else ""
    rk = f' <span class="rnk">{rank}</span>' if rank else ""
    wl = f'<span class="wl">{label}</span>' if label else ""
    return (f'<div class="bar"{title}>{wl}<span class="track">{fill}'
            f'<span class="zero" style="left:{z:.1f}%"></span></span>'
            f'<span class="val">{"n/a" if pd.isna(v) else _pct(v)}</span>{rk}</div>')


def _ranks(s: pd.Series) -> pd.Series:
    return s.rank(ascending=False, method="min")


def _reversal_table(res, peak, family: str, k: int, col: str, scale) -> str:
    """One table in four blocks, paired to show reversals:
        best k into the peak   ->  worst k after the peak
        worst k into the peak  ->  best k after the peak
    Every row shows both windows' returns as stacked bars, its rank in the
    block's window (#), and its rank in the other window beside that bar --
    emphasised when it also sits in that window's top or bottom k."""
    into = _returns(res, peak, family, "into", col).dropna()
    out = _returns(res, peak, family, "out", col).dropna()
    if into.empty and out.empty:
        return '<p class="note">No data.</p>'
    data = {"into": into, "out": out}
    ranks = {w: _ranks(v) for w, v in data.items()}
    n = {w: len(v) for w, v in data.items()}
    blocks = [("into", "best"), ("out", "worst"), ("into", "worst"), ("out", "best")]

    def extreme(w, g):
        r = ranks[w].get(g)
        return r is not None and (r <= k or r > n[w] - k)

    def cell(g, by):
        other = "out" if by == "into" else "into"
        lines = []
        for w in ("into", "out"):
            rank = ""
            if w == other and g in ranks[w].index:
                rank = f"#{int(ranks[w][g])} of {n[w]}"
                if extreme(w, g):
                    rank = f"<b>{rank}</b>"
            lines.append(_bar(data[w].get(g, np.nan), scale,
                              INTO_COLOR if w == "into" else OUT_COLOR,
                              _tip(res, peak, family, w, g, col), rank,
                              "Into" if w == "into" else "After"))
        return f'<div class="bars">{"".join(lines)}</div>'

    body = []
    for i, (by, which) in enumerate(blocks):
        s = data[by].sort_values(ascending=False)
        if s.empty:
            continue
        groups = list(s.index[:k]) if which == "best" else list(s.index[-k:])
        color = INTO_COLOR if by == "into" else OUT_COLOR
        sep = " pairstart" if i in (0, 2) else ""
        body.append(f'<tr class="grp{sep}"><td colspan="3"><span class="sw" '
                    f'style="background:{color}"></span>{which.capitalize()} '
                    f'{min(k, len(s))} {WINDOW_LABEL[by].lower()}</td></tr>')
        for g in groups:
            body.append(
                f'<tr><td class="num">#{int(ranks[by][g])}</td>'
                f'<td class="name">{html.escape(str(g))}</td>'
                f'<td>{cell(g, by)}</td></tr>')
    return (f'<div class="scroll"><table class="rk"><thead><tr><th></th>'
            f'<th>{family}</th><th>{RETURN_HEAD}</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _family_block(res, peak, family: str, k: int, col: str) -> str:
    into = _returns(res, peak, family, "into", col).dropna()
    out = _returns(res, peak, family, "out", col).dropna()
    if into.empty and out.empty:
        return ""
    # one scale for every bar in the table, so all are comparable
    shown = set()
    for s in (into, out):
        shown |= set(s.nlargest(k).index) | set(s.nsmallest(k).index)
    scale = _scale(list(into.reindex(list(shown))) + list(out.reindex(list(shown))))
    note = (f"{len(into.index.union(out.index))} {PLURAL[family].lower()}. "
            f"Bold ranks mark a group that was also among the {k} best or "
            f"worst in the other window.")
    if family == "Factor" and col == "hedged":
        note += " Long-short already, so shown unhedged."
    _, b, partial = _window_span(res, peak, "out", family)
    if partial:
        note += f" After-peak returns run to {b}."
    if col == "hedged" and family != "Factor":
        note += " Hover a value for its raw return and beta."
    return (f'<div class="fam"><h3>{PLURAL[family]}</h3><p class="note">{note}</p>'
            f'{_reversal_table(res, peak, family, k, col, scale)}</div>')


def _legend(res: pd.DataFrame, peak) -> str:
    items = []
    for window, color in (("into", INTO_COLOR), ("out", OUT_COLOR)):
        a, b, partial = _window_span(res, peak, window)
        bench = _returns(res, peak, "Benchmark", window)
        tag = '<span class="tag">partial</span>' if partial else ""
        items.append(
            f'<span class="item"><span class="sw" style="background:{color}">'
            f'</span><b>{WINDOW_LABEL[window]}</b> {a} → {b}{tag} '
            f'<span class="bench">· S&amp;P 500 {_pct(bench.get("S&P 500 index"))}'
            f' · average member {_pct(bench.get("Average S&P 500 member"))}'
            f'</span></span>')
    return f'<div class="legend">{"<br>".join(items)}</div>'


def _reversal_line(res, peak, col: str) -> str:
    word = "hedged " if col == "hedged" else ""
    st = reversal_stats(res, peak, "Industry", col=col)
    if not st or pd.isna(st["corr"]):
        return ""
    return (f'<p class="rev"><b>Did leadership reverse?</b> The three best '
            f'industries going in returned {_pct(st["leaders_out"])} {word}on '
            f'average afterwards, the three worst {_pct(st["laggards_out"])}. '
            f'Rank correlation between into and after returns across all '
            f'industries: {st["corr"]:+.2f} (negative = reversal).</p>')


def _summary_card(res, sp: dict, col: str, view: str) -> str:
    """One spike: the best and worst industry, factor and theme going in and
    after the peak, each with both windows' returns."""
    peak = sp["peak"].date()
    a1, b1, _ = _window_span(res, peak, "into")
    a2, b2, part = _window_span(res, peak, "out")
    st = reversal_stats(res, peak, "Industry", col=col)
    corr = (f" · industry into-vs-after rank correlation {st['corr']:+.2f}"
            if st and not pd.isna(st["corr"]) else "")
    body = []
    for fam in FAMILIES:
        into = _returns(res, peak, fam, "into", col).dropna()
        out = _returns(res, peak, fam, "out", col).dropna()
        if into.empty:
            continue
        picks = [("Best going in", into.idxmax())]
        if not out.empty:
            picks.append(("Worst after", out.idxmin()))
        picks.append(("Worst going in", into.idxmin()))
        if not out.empty:
            picks.append(("Best after", out.idxmax()))
        groups = [g for _, g in picks]
        scale = _scale(list(into.reindex(groups)) + list(out.reindex(groups)))
        body.append(f'<tr class="grp"><td colspan="3">{PLURAL[fam]}</td></tr>')
        for i, (role, g) in enumerate(picks):
            bars = (_bar(into.get(g, np.nan), scale, INTO_COLOR,
                         _tip(res, peak, fam, "into", g, col), label="Into")
                    + _bar(out.get(g, np.nan), scale, OUT_COLOR,
                           _tip(res, peak, fam, "out", g, col), label="After"))
            gap = ' class="pairgap"' if i == 2 else ""
            body.append(
                f'<tr{gap}><td class="role">{role}</td>'
                f'<td class="name">{html.escape(str(g))}</td>'
                f'<td><div class="bars">{bars}</div></td></tr>')
    tag = '<span class="tag">partial</span>' if part else ""
    return (f'<div class="card"><h3><a href="#{view}-s{peak}">Spike peaking {peak}</a>'
            f'</h3><div class="sub">12M decile spread {sp["peak_value"]:.0%}{corr}'
            f'<br>Into {a1} → {b1} · after {a2} → {b2}{tag}</div>'
            f'<div class="scroll"><table class="rk"><thead><tr><th></th><th></th>'
            f'<th>{RETURN_HEAD}</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div></div>')


TOGGLE_JS = """
(function () {
  var buttons = document.querySelectorAll('.toggle button');
  function show(v) {
    document.querySelectorAll('.view').forEach(function (e) {
      e.hidden = e.dataset.view !== v; });
    buttons.forEach(function (b) {
      b.setAttribute('aria-pressed', String(b.dataset.v === v)); });
    try { localStorage.setItem('spikeView', v); } catch (e) {}
  }
  buttons.forEach(function (b) {
    b.addEventListener('click', function () { show(b.dataset.v); }); });
  var v = 'hedged';
  try { v = localStorage.getItem('spikeView') || v; } catch (e) {}
  show(v === 'raw' ? 'raw' : 'hedged');
})();
"""


def _view_html(res: pd.DataFrame, spikes: list[dict], thr: float,
               pctile: float, n: int, warnings: list[str], k: int,
               view: str) -> str:
    col = VIEWS[view]["col"]
    months = round(n / 21)
    if view == "hedged":
        how = (f"Returns are <b>beta-hedged</b>: each group's return minus its "
               f"beta times the market's return over the same window, as if "
               f"hedged at the window start and held. Beta comes from weekly "
               f"returns over the {BETA_WEEKS // 52} years before each window "
               f"(at least one year required). The market is the Fama-French "
               f"total market for industries and the S&amp;P 500 for themes. "
               f"Factors are long-short already and are shown unhedged. Hover "
               f"a value for its raw return and beta.")
    else:
        how = "Returns are <b>raw</b> total returns, with no adjustment for the market."
    cards = []
    for sp in reversed(spikes):
        peak = sp["peak"].date()
        fams = "".join(_family_block(res, peak, f, k, col) for f in FAMILIES)
        cards.append(
            f'<section class="spike" id="{view}-s{peak}">'
            f'<h2>Spike peaking {peak}: 12M decile spread {sp["peak_value"]:.0%}</h2>'
            f'<div class="sub">Above the threshold from {sp["start"].date()} '
            f'to {sp["end"].date()} · {VIEWS[view]["label"].lower()}</div>'
            f'{_legend(res, peak)}{_reversal_line(res, peak, col)}{fams}</section>')
    summary = "".join(_summary_card(res, sp, col, view) for sp in reversed(spikes))
    warn = "".join(f'<p class="note">⚠ {html.escape(w)}</p>' for w in warnings)
    return f"""<div class="view" data-view="{view}">
<section>
  <h2>Summary: best and worst around each spike</h2>
  <p class="desc">A spike is a stretch where the equal-weighted 12M decile
  spread ran above {thr:.0%}, its {pctile:.0%} percentile since 1995 (stretches
  less than 3 months apart are merged). <span style="color:{INTO_COLOR}">■</span>
  <b>Into the peak</b> is the {months} months ending at the peak, the same
  window the 12M spread measures; <span style="color:{OUT_COLOR}">■</span>
  <b>After the peak</b> is the {months} months after it. Each spike below pairs
  the best industry, factor and theme going in with the worst one after the
  peak, and the worst going in with the best after, with both windows'
  returns on one scale, so you can see whether leadership flipped. Its detail
  section further down does the same for the top and bottom {k}.</p>
  <p class="desc">{how}</p>
  <div class="cards">{summary}</div>
  <p class="note">{" · ".join(f"<b>{PLURAL[f]}</b>: {FAMILY_NOTES[f]}" for f in FAMILIES)}.
  The average-member benchmark uses today's S&amp;P 500 members, so it omits
  companies that later left the index. Fama-French data lags by about a month,
  so its after-peak window can end early; those windows are marked partial.</p>
  <p class="dl">Dataset: <a href="../data/spike_attribution.csv">spike_attribution.csv</a>
  (raw and hedged returns, betas and market returns)</p>
  {warn}
</section>
{''.join(cards)}
</div>"""


def build_report(res: pd.DataFrame, spikes: list[dict], thr: float,
                 pctile: float, n: int, asof, warnings: list[str],
                 k: int = 3) -> str:
    views = "".join(_view_html(res, spikes, thr, pctile, n, warnings, k, v)
                    for v in VIEWS)
    toggle = "".join(
        f'<button type="button" data-v="{v}" aria-pressed="{str(v == "hedged").lower()}">'
        f'{cfg["label"]}</button>' for v, cfg in VIEWS.items())
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dispersion Spike Attribution</title>
<style>{CSS}</style></head>
<body>
<header>
  <h1>Dispersion spike attribution</h1>
  <div class="asof">Dispersion data through {asof} · {len(spikes)} spikes ·
    <a href="index.html">back to the monitor</a></div>
  <div class="toggle" role="group" aria-label="Return view">{toggle}</div>
</header>
<main>{views}</main>
<script>{TOGGLE_JS}</script>
</body></html>"""


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pctile", type=float, default=0.90,
                    help="spike threshold as a full-history percentile (0.90)")
    ap.add_argument("--window", type=int, default=252,
                    help="trading days into / out of each peak (252 = 12M)")
    ap.add_argument("--merge-gap", type=int, default=63,
                    help="merge episodes closer than this many trading days")
    ap.add_argument("--top", type=int, default=3,
                    help="leaders / laggards listed per group family")
    args = ap.parse_args()

    ew = pd.read_csv(EW_CSV, index_col=0, parse_dates=True)
    s = ew[SPIKE_METRIC].dropna()
    spikes, thr = find_spikes(s, args.pctile, args.merge_gap)
    print(f"{len(spikes)} spikes above {thr:.2f} ({args.pctile:.0%} pctile): "
          + ", ".join(str(sp["peak"].date()) for sp in spikes))
    if not spikes:
        print("no spikes found", file=sys.stderr)
        return 1

    spx = pd.read_csv(SPX_CSV, index_col=0, parse_dates=True).iloc[:, 0]
    data = load_inputs()
    for w in data["warnings"]:
        print("WARNING:", w, file=sys.stderr)

    res = attribute(spikes, args.window, data, spx)
    odd = res[res["beta"].notna() & ~res["beta"].between(*BETA_RANGE)]
    if len(odd):
        data["warnings"].append(
            "Betas outside " + f"{BETA_RANGE[0]:g} to {BETA_RANGE[1]:g}, so their "
            "hedged returns are unreliable: " + "; ".join(
                f"{r.group} ({r.spike_peak}, {r.window}) {r.beta:.2f}"
                for r in odd.itertuples()))
        print("WARNING:", data["warnings"][-1], file=sys.stderr)
    DATA_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    res.to_csv(OUT_CSV, index=False)
    OUT_HTML.write_text(
        build_report(res, spikes, thr, args.pctile, args.window,
                     s.index.max().date(), data["warnings"], args.top),
        encoding="utf-8")
    print(f"wrote {OUT_CSV} ({len(res)} rows) and {OUT_HTML}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
