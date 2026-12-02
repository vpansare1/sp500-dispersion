"""
Spike attribution: which sectors, industries, factors and themes led and
lagged going INTO and coming OUT OF each dispersion spike.

A spike is an episode where the equal-weighted 12M decile spread runs above
the 90th percentile of its full history. Episodes less than ~3 months apart
are merged, and each spike is dated at its peak. For every spike the script
compares returns over the 12 months ending at the peak ("into" -- the same
window the 12M dispersion measures) with the 12 months after it ("out of";
partial for a spike less than a year old).

Groups
  Sectors     GICS sectors of today's S&P 500 members, equal-weighted. Same
              universe as the dispersion series, so it explains that series
              directly -- including its survivorship bias.
  Industries  Fama-French 49 industry portfolios: value-weighted, whole US
              market, survivorship-free (Ken French data library).
  Factors     Fama-French 5 factors + momentum, long-short.
  Themes      A fixed list of ETFs / indices, each where its history allows.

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
BETA_CLIP = 0.5              # cap single-stock WEEKLY returns at +/-50%, for
                             # beta estimation only (see weekly_inputs)
BETA_RANGE = (-1.0, 3.0)     # betas outside this are flagged in the report
FRENCH_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
              "{}_CSV.zip")

FAMILIES = ["Sector", "Industry", "Factor", "Theme"]
PLURAL = {"Sector": "Sectors", "Industry": "Industries", "Factor": "Factors",
          "Theme": "Themes"}
FAMILY_NOTES = {
    "Sector": "GICS sectors of today's S&P 500 members, equal-weighted",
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
    would silently shift a sector's average (one missing stock moved a 1998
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
    data["sectors"] = members.set_index("ticker")["sector"]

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
    Sectors are hedged against the average member (both equal-weighted),
    industries against the Fama-French total market (both value-weighted),
    themes against the S&P 500."""
    w = {}
    # Beta inputs only: a single bad weekly print in Yahoo's oldest adjusted
    # prices (one stock "up 400%" for a week) can dominate a thin early-1990s
    # sector and produce betas near 4. Capping each stock's weekly return
    # at +/-BETA_CLIP removes that without touching any reported return.
    stock_w = weekly_from_prices(data["prices"]).clip(-BETA_CLIP, BETA_CLIP)
    sec = data["sectors"].reindex(stock_w.columns)
    w["Sector"] = (stock_w.T.groupby(sec).mean().T, stock_w.mean(axis=1))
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
    sectors, industries and themes the beta, the market's return over the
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

            # sectors: equal-weighted mean of member returns
            stock_r = price_return(data["prices"], a, b).dropna()
            sec = data["sectors"].reindex(stock_r.index)
            avg_member = stock_r.mean()
            add(sp, "Benchmark", "Average S&P 500 member", window, a, b,
                avg_member, partial, len(stock_r))
            g = stock_r.groupby(sec)
            bs = betas("Sector", a)
            for name, ret in g.mean().items():
                add(sp, "Sector", name, window, a, b, ret, partial,
                    int(g.size()[name]), bs.get(name, np.nan), avg_member)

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
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}
FONT = "-apple-system,Segoe UI,Helvetica,Arial,sans-serif"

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
.charts{display:grid;grid-template-columns:1fr 1fr;gap:10px 18px}
.charts.one{grid-template-columns:1fr}
@media (max-width:860px){.charts{grid-template-columns:1fr}
  main{padding:12px 12px 40px}}
.chart{min-width:0}              /* let grid cells shrink; .scroll scrolls */
.chart h3{font-size:14px;margin:8px 4px 0}
.chart .note{margin:2px 4px 0}
.fig{min-width:540px}            /* narrow screens scroll the chart sideways */
.scroll{overflow-x:auto}
table.summary{min-width:640px}
table.summary th,table.summary td{text-align:left;padding:5px 10px}
table.summary td:nth-child(3),table.summary td:nth-child(4),
table.summary td:nth-child(6),table.summary td:nth-child(7),
table.summary th:nth-child(3),table.summary th:nth-child(4),
table.summary th:nth-child(6),table.summary th:nth-child(7){text-align:right;
  white-space:nowrap}
table.summary td:first-child{color:#666;padding-left:18px}
table.summary tr.grp td{background:#f3f5f8;font-weight:600;color:#222;
  padding:7px 10px;border-top:2px solid #dde1e6}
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


def _hover(res, peak, family, window, groups, col) -> list[str]:
    """Extra hover line per bar: in the hedged view, the raw return and the
    beta used."""
    if _col(family, col) != "hedged":
        return [""] * len(groups)
    rows = _rows(res, peak, family, window).reindex(groups)
    return [f"<br>raw {_pct(r)} · beta {b:.2f}" if not pd.isna(b) else
            "<br>no beta (under a year of history)"
            for r, b in zip(rows["return"], rows["beta"])]


def _window_span(res: pd.DataFrame, peak, window: str,
                 family: str | None = None) -> tuple[str, str, bool]:
    sub = res[(res["spike_peak"] == peak) & (res["window"] == window)]
    if family:
        sub = sub[sub["family"] == family]
    return str(sub["start"].min()), str(sub["end"].max()), bool(sub["partial"].any())


def _paired_bars(y, into_vals, out_vals, height: int,
                 into_hover=None, out_hover=None) -> str:
    """Horizontal paired bars: into (slot 1) above after (slot 2) for each
    row, value labels on the bars, hover per bar. `y` is a list of unique
    labels, drawn top to bottom in the order given."""
    import plotly.graph_objects as go

    vals = [v for v in list(into_vals) + list(out_vals) if not pd.isna(v)]
    lo, hi = min(vals + [0.0]), max(vals + [0.0])
    span = (hi - lo) or 0.1
    pad = 0.2 * span             # room for the value labels
    fig = go.Figure()
    for name, v, color, hv in (("Into the peak", into_vals, INTO_COLOR, into_hover),
                               ("After the peak", out_vals, OUT_COLOR, out_hover)):
        fig.add_trace(go.Bar(
            orientation="h", y=y, x=list(v), name=name,
            marker=dict(color=color, cornerradius=3, line=dict(width=0)),
            text=["n/a" if pd.isna(x) else _pct(x) for x in v],
            textposition="outside", cliponaxis=False,
            textfont=dict(size=11, color="#444"),
            customdata=hv or [""] * len(y),
            hovertemplate=(f"%{{y}}<br>{name}: %{{x:+.1%}}%{{customdata}}"
                           "<extra></extra>")))
    fig.update_layout(
        template="plotly_white", barmode="group", bargap=0.3,
        bargroupgap=0.06, height=height, showlegend=False,
        margin=dict(l=8, r=36, t=8, b=28),
        font=dict(family=FONT, size=12, color="#333"),
        hoverlabel=dict(font=dict(family=FONT, size=12)),
        xaxis=dict(tickformat=".0%", gridcolor="#eee", zeroline=True,
                   zerolinecolor="#9a9a9a", zerolinewidth=1,
                   range=[lo - (pad if lo < 0 else 0.02 * span),
                          hi + (pad if hi > 0 else 0.02 * span)]),
        yaxis=dict(autorange="reversed", automargin=True, showgrid=False,
                   ticks="", ticksuffix="  "),
    )
    inner = fig.to_html(full_html=False, include_plotlyjs=False,
                        config=PLOT_CONFIG)
    return f'<div class="scroll"><div class="fig">{inner}</div></div>'


def _detail_groups(into: pd.Series, out: pd.Series, family: str,
                   k: int) -> list:
    """Every group that ranks in the top or bottom k in EITHER window, so a
    leader going in still shows when it lands mid-pack afterwards. Ordered by
    return into the peak, best first."""
    allg = into.index.union(out.index)
    if family == "Factor" or len(allg) <= 2 * k:
        keep = set(allg)
    else:
        keep = set()
        for s in (into.dropna(), out.dropna()):
            keep |= set(s.nlargest(k).index) | set(s.nsmallest(k).index)
    order = into.reindex(list(keep)).sort_values(ascending=False,
                                                 na_position="last")
    return list(order.index)


def _detail_chart(res: pd.DataFrame, peak, family: str, k: int,
                  col: str) -> str:
    into = _returns(res, peak, family, "into", col)
    out = _returns(res, peak, family, "out", col)
    if into.dropna().empty and out.dropna().empty:
        return ""
    groups = _detail_groups(into, out, family, k)
    total = len(into.index.union(out.index))
    if family == "Factor" or len(groups) == total:
        note = f"All {total} {PLURAL[family].lower()}."
    else:
        note = (f"The {k} best and {k} worst in either window: {len(groups)} "
                f"of {total} {PLURAL[family].lower()}.")
    if family == "Factor" and col == "hedged":
        note += " Long-short already, so shown unhedged."
    _, b, partial = _window_span(res, peak, "out", family)
    if partial:
        note += f" After-peak returns run to {b}."
    fig = _paired_bars([html.escape(str(g)) for g in groups],
                       into.reindex(groups).values, out.reindex(groups).values,
                       height=40 + 46 * len(groups),
                       into_hover=_hover(res, peak, family, "into", groups, col),
                       out_hover=_hover(res, peak, family, "out", groups, col))
    return (f'<div class="chart"><h3>{PLURAL[family]}</h3>'
            f'<p class="note">{note}</p>{fig}</div>')


def _legend(res: pd.DataFrame, peak) -> str:
    items = []
    for window, color, title in (("into", INTO_COLOR, "Into the peak"),
                                 ("out", OUT_COLOR, "After the peak")):
        a, b, partial = _window_span(res, peak, window)
        bench = _returns(res, peak, "Benchmark", window)
        tag = '<span class="tag">partial</span>' if partial else ""
        items.append(
            f'<span class="item"><span class="sw" style="background:{color}">'
            f'</span><b>{title}</b> {a} → {b}{tag} '
            f'<span class="bench">· S&amp;P 500 {_pct(bench.get("S&P 500 index"))}'
            f' · average member {_pct(bench.get("Average S&P 500 member"))}'
            f'</span></span>')
    return f'<div class="legend">{"<br>".join(items)}</div>'


def _reversal_line(res, peak, col: str) -> str:
    word = "hedged " if col == "hedged" else ""
    parts = []
    for fam in ("Sector", "Industry"):
        st = reversal_stats(res, peak, fam, col=col)
        if not st or pd.isna(st["corr"]):
            continue
        parts.append(
            f"<b>{PLURAL[fam]}:</b> the three best going in returned "
            f"{_pct(st['leaders_out'])} {word}on average afterwards, the three "
            f"worst {_pct(st['laggards_out'])}; rank correlation between into "
            f"and after returns {st['corr']:+.2f}.")
    return f'<p class="rev">{" ".join(parts)}</p>' if parts else ""


def _summary_chart(res: pd.DataFrame, spikes: list[dict], family: str,
                   col: str) -> str:
    """For every spike, the best and worst group going in, with what each
    returned after the peak."""
    labels, iv, ov, ih, oh = [], [], [], [], []
    for sp in reversed(spikes):
        peak = sp["peak"].date()
        into = _returns(res, peak, family, "into", col).dropna()
        out = _returns(res, peak, family, "out", col)
        if into.empty:
            continue
        picks = [("Best", into.idxmax()), ("Worst", into.idxmin())]
        for label, g in picks:
            labels.append(f"<b>{peak}</b> · {label}: {html.escape(str(g))}")
            iv.append(into[g])
            ov.append(out.get(g, np.nan))
        groups = [g for _, g in picks]
        ih += _hover(res, peak, family, "into", groups, col)
        oh += _hover(res, peak, family, "out", groups, col)
    if not labels:
        return ""
    fig = _paired_bars(labels, iv, ov, height=40 + 40 * len(labels),
                       into_hover=ih, out_hover=oh)
    return (f'<div class="chart"><h3>{PLURAL[family]}: best and worst going in'
            f'</h3>{fig}</div>')


def _summary_table(res: pd.DataFrame, spikes: list[dict], col: str,
                   view: str) -> str:
    """One block per spike: a header row with the peak, its 12M spread and
    the into/after rank correlations, then a row per family with the best
    and worst group going in and what each returned after the peak."""
    body = []
    for sp in reversed(spikes):
        peak = sp["peak"].date()
        corr = []
        for fam in ("Sector", "Industry"):
            st = reversal_stats(res, peak, fam, col=col)
            if st and not pd.isna(st["corr"]):
                corr.append(f"{fam.lower()} {st['corr']:+.2f}")
        corr_txt = (f' · into vs after rank correlation: {", ".join(corr)}'
                    if corr else "")
        body.append(
            f'<tr class="grp"><td colspan="7"><a href="#{view}-s{peak}">{peak}</a>'
            f' · 12M spread {sp["peak_value"]:.0%}{corr_txt}</td></tr>')
        for fam in FAMILIES:
            into = _returns(res, peak, fam, "into", col).dropna()
            out = _returns(res, peak, fam, "out", col)
            if into.empty:
                continue
            cells = [PLURAL[fam]]
            for g in (into.idxmax(), into.idxmin()):
                cells += [html.escape(str(g)), _pct(into[g]), _pct(out.get(g))]
            body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return ('<div class="scroll"><table class="summary"><thead><tr>'
            '<th></th><th>Best going in</th><th>Into</th><th>After</th>'
            '<th>Worst going in</th><th>Into</th><th>After</th></tr></thead>'
            '<tbody>' + "".join(body) + "</tbody></table></div>")


def plotly_script_tag() -> str:
    from plotly.offline import get_plotlyjs_version
    return (f'<script charset="utf-8" src="https://cdn.plot.ly/plotly-'
            f'{get_plotlyjs_version()}.min.js"></script>')


TOGGLE_JS = """
(function () {
  var buttons = document.querySelectorAll('.toggle button');
  function show(v) {
    document.querySelectorAll('.view').forEach(function (e) {
      e.hidden = e.dataset.view !== v; });
    buttons.forEach(function (b) {
      b.setAttribute('aria-pressed', String(b.dataset.v === v)); });
    try { localStorage.setItem('spikeView', v); } catch (e) {}
    window.dispatchEvent(new Event('resize'));   // size the newly shown charts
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
        how = (f"Bars show <b>beta-hedged</b> returns: each group's return "
               f"minus its beta times the market's return over the same window, "
               f"as if hedged at the window start and held. Beta comes from "
               f"weekly returns over the {BETA_WEEKS // 52} years before each "
               f"window (at least one year required). The market is the "
               f"average S&amp;P 500 member for sectors, the Fama-French total "
               f"market for industries and the S&amp;P 500 for themes. Factors "
               f"are long-short already and are shown unhedged. Hover a bar for "
               f"its raw return and beta.")
    else:
        how = "Bars show <b>raw</b> total returns, with no adjustment for the market."
    cards = []
    for sp in reversed(spikes):
        peak = sp["peak"].date()
        charts = "".join(_detail_chart(res, peak, f, k, col) for f in FAMILIES)
        cards.append(
            f'<section class="spike" id="{view}-s{peak}">'
            f'<h2>Spike peaking {peak}: 12M decile spread {sp["peak_value"]:.0%}</h2>'
            f'<div class="sub">Above the threshold from {sp["start"].date()} '
            f'to {sp["end"].date()} · {VIEWS[view]["label"].lower()}</div>'
            f'{_legend(res, peak)}{_reversal_line(res, peak, col)}'
            f'<div class="charts">{charts}</div></section>')
    summary_charts = "".join(_summary_chart(res, spikes, f, col)
                             for f in ("Sector", "Industry", "Theme"))
    swatches = (f'<div class="legend"><span class="item"><span class="sw" '
                f'style="background:{INTO_COLOR}"></span><b>Into the peak</b> '
                f'({months} months ending at it)</span><span class="item">'
                f'<span class="sw" style="background:{OUT_COLOR}"></span>'
                f'<b>After the peak</b> ({months} months after it)</span></div>')
    warn = "".join(f'<p class="note">⚠ {html.escape(w)}</p>' for w in warnings)
    return f"""<div class="view" data-view="{view}">
<section>
  <h2>Leaders and laggards around each spike</h2>
  <p class="desc">A spike is a stretch where the equal-weighted 12M decile
  spread ran above {thr:.0%}, its {pctile:.0%} percentile since 1995 (stretches
  less than 3 months apart are merged). "Into" is the {months} months ending at
  the peak, the same window the 12M spread measures. "After" is the
  {months} months after the peak. The charts show, for each spike, the best
  and worst group going in and what it returned afterwards. The table lists
  the same for every family, grouped by spike; a negative rank correlation
  means leadership reversed after the peak.</p>
  <p class="desc">{how}</p>
  {swatches}
  <div class="charts one">{summary_charts}</div>
  {_summary_table(res, spikes, col, view)}
  <p class="note">{" · ".join(f"<b>{PLURAL[f]}</b>: {FAMILY_NOTES[f]}" for f in FAMILIES)}.
  Sector returns use today's members, so they omit companies that later left
  the index (the dispersion series has the same bias). Fama-French data lags
  by about a month, so its after-peak window can end early; those windows are
  marked partial.</p>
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
<style>{CSS}</style>
{plotly_script_tag()}</head>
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
