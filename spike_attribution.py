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


def load_inputs() -> dict:
    """Everything except the dispersion history. A source that fails is
    reported and skipped, so one dead feed doesn't sink the whole report."""
    data: dict = {"warnings": []}

    members = dl.get_sp500_constituents()
    print(f"{len(members)} constituents; downloading prices since 1994...")
    prices = dl.download_prices(members["ticker"].tolist(),
                                start="1994-01-01").dropna(axis=1, how="all")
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
        fac = f5.drop(columns=["RF"], errors="ignore").join(mom, how="outer")
        data["factors"] = fac.rename(columns=FACTORS)
    except Exception as exc:  # noqa: BLE001
        data["warnings"].append(f"Fama-French factors unavailable: {exc}")
    try:
        tick = [t for _, t in THEMES]
        px = dl.download_prices(tick, start="1994-01-01")
        data["themes"] = px.rename(columns={t: n for n, t in THEMES})
    except Exception as exc:  # noqa: BLE001
        data["warnings"].append(f"Theme prices unavailable: {exc}")
    return data


# --------------------------------------------------------------------------
# Attribution
# --------------------------------------------------------------------------
def attribute(spikes: list[dict], n: int, data: dict,
              spx: pd.Series) -> pd.DataFrame:
    rows = []

    def add(spike, family, group, window, a, b, ret, partial, nn=None):
        if pd.isna(ret):
            return
        rows.append({"spike_peak": spike["peak"].date(), "family": family,
                     "group": group, "window": window, "start": a.date(),
                     "end": b.date(), "return": round(float(ret), 6),
                     "n": nn, "partial": bool(partial)})

    for sp in spikes:
        for window, (a, b, partial) in spike_windows(spx.index, sp["peak"], n).items():
            # benchmarks
            spx_r = price_return(spx.to_frame(), a, b).iloc[0]
            add(sp, "Benchmark", "S&P 500 index", window, a, b, spx_r, partial)

            # sectors: equal-weighted mean of member returns
            stock_r = price_return(data["prices"], a, b).dropna()
            sec = data["sectors"].reindex(stock_r.index)
            add(sp, "Benchmark", "Average S&P 500 member", window, a, b,
                stock_r.mean(), partial, len(stock_r))
            g = stock_r.groupby(sec)
            for name, ret in g.mean().items():
                add(sp, "Sector", name, window, a, b, ret, partial,
                    int(g.size()[name]))

            # Fama-French industries & factors: compound daily returns
            for key, family in (("ff49", "Industry"), ("factors", "Factor")):
                if key not in data:
                    continue
                r, last = compound(data[key], a, b)
                if last is None:
                    continue
                cut = partial or last < b - pd.Timedelta(days=5)
                for name, ret in r.items():
                    add(sp, family, name, window, a, min(last, b), ret, cut)

            if "themes" in data:
                for name, ret in price_return(data["themes"], a, b).items():
                    add(sp, "Theme", name, window, a, b, ret, partial)
    return pd.DataFrame(rows)


def rank_corr(x: pd.Series, y: pd.Series) -> float:
    """Spearman correlation without scipy."""
    both = pd.concat([x, y], axis=1).dropna()
    if len(both) < 4:
        return float("nan")
    rk = both.rank()
    return float(rk.iloc[:, 0].corr(rk.iloc[:, 1]))


def reversal_stats(res: pd.DataFrame, peak, family: str, k: int = 3) -> dict:
    """How did the into-window leaders and laggards do afterwards?"""
    sub = res[(res["spike_peak"] == peak) & (res["family"] == family)]
    into = sub[sub["window"] == "into"].set_index("group")["return"]
    out = sub[sub["window"] == "out"].set_index("group")["return"]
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
CSS = dl._INDEX_CSS + """
.spike h2{font-size:17px}
.sub{color:#666;font-size:13px;margin:0 4px 10px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media (max-width:820px){.grid{grid-template-columns:1fr}
  main{padding:12px 12px 40px}}
.win h3{font-size:14px;margin:6px 4px}
.fam{margin:4px 4px 12px}
.fam .lbl{font-size:12px;color:#777;text-transform:uppercase;
          letter-spacing:.04em;margin-bottom:3px}
.fam table td{border-bottom:1px solid #f2f2f2;padding:3px 6px}
.fam table td:first-child{width:18px;color:#999}
td.pos{color:#1a7f37}
td.neg{color:#c62828}
.rev{font-size:13px;color:#444;margin:4px 4px 8px;line-height:1.5}
.tag{display:inline-block;font-size:11px;color:#8a5a00;background:#fff4d6;
     border-radius:4px;padding:1px 6px;margin-left:6px}
.scroll{overflow-x:auto}
table.summary th,table.summary td{text-align:left;vertical-align:top}
table.summary td:first-child{white-space:nowrap}
table.summary td:nth-child(2),table.summary th:nth-child(2),
table.summary td:last-child,table.summary th:last-child{text-align:right}
p.dl{font-size:13px;margin:8px 4px}
"""


def _pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:+.0%}" if abs(x) >= 0.995 else f"{x:+.1%}"


def _cls(x: float) -> str:
    return "" if pd.isna(x) else ("pos" if x >= 0 else "neg")


def _ranked(sub: pd.DataFrame, family: str, k: int) -> str:
    s = (sub[sub["family"] == family].set_index("group")["return"]
         .sort_values(ascending=False))
    if s.empty:
        return '<div class="note">No data for this window.</div>'
    if family == "Factor" or len(s) <= 2 * k:
        picks = list(s.items())
        marks = ["▲" if v >= 0 else "▼" for v in s.values]
    else:
        picks = list(s.head(k).items()) + list(s.tail(k).items())
        marks = ["▲"] * k + ["▼"] * k
    trs = "".join(
        f'<tr><td>{m}</td><td>{html.escape(str(g))}</td>'
        f'<td class="{_cls(v)}">{_pct(v)}</td></tr>'
        for m, (g, v) in zip(marks, picks))
    return f"<table>{trs}</table>"


def _window_html(res: pd.DataFrame, peak, window: str, k: int) -> str:
    sub = res[(res["spike_peak"] == peak) & (res["window"] == window)]
    if sub.empty:
        return ""
    bench = sub[sub["family"] == "Benchmark"].set_index("group")["return"]
    a, b = sub["start"].min(), sub["end"].max()
    partial = sub["partial"].any()
    title = "Into the peak" if window == "into" else "Out of the peak"
    tag = '<span class="tag">partial</span>' if partial else ""
    head = (f'<h3>{title}: {a} → {b}{tag}</h3>'
            f'<div class="sub">S&amp;P 500 {_pct(bench.get("S&P 500 index"))}'
            f' · average member {_pct(bench.get("Average S&P 500 member"))}</div>')
    fams = "".join(
        f'<div class="fam"><div class="lbl">{PLURAL[f]}</div>{_ranked(sub, f, k)}</div>'
        for f in FAMILIES)
    return f'<div class="win">{head}{fams}</div>'


def _reversal_line(res, peak) -> str:
    parts = []
    for fam in ("Sector", "Industry"):
        st = reversal_stats(res, peak, fam)
        if not st or pd.isna(st["corr"]):
            continue
        parts.append(
            f"<b>{PLURAL[fam]}:</b> the three best going in returned "
            f"{_pct(st['leaders_out'])} on average afterwards, the three worst "
            f"{_pct(st['laggards_out'])}; rank correlation between into and "
            f"out returns {st['corr']:+.2f}.")
    return f'<p class="rev">{" ".join(parts)}</p>' if parts else ""


def _summary_table(res: pd.DataFrame, spikes: list[dict]) -> str:
    trs = []
    for sp in reversed(spikes):
        peak = sp["peak"].date()
        cells = [f'<a href="#s{peak}">{peak}</a>', f"{sp['peak_value']:.0%}"]
        for fam in ("Sector", "Industry"):
            sub = res[(res["spike_peak"] == peak) & (res["family"] == fam)]
            into = sub[sub["window"] == "into"].set_index("group")["return"]
            out = sub[sub["window"] == "out"].set_index("group")["return"]
            if into.empty:
                cells += ["–", "–"]
                continue
            best, worst = into.idxmax(), into.idxmin()
            cells.append(f"{html.escape(best)} {_pct(into[best])} → "
                         f"{_pct(out.get(best))}")
            cells.append(f"{html.escape(worst)} {_pct(into[worst])} → "
                         f"{_pct(out.get(worst))}")
        st = reversal_stats(res, peak, "Sector")
        cells.append("–" if not st or pd.isna(st["corr"]) else f"{st['corr']:+.2f}")
        trs.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return ('<div class="scroll"><table class="summary"><thead><tr><th>Peak</th>'
            '<th>12M spread</th><th>Best sector in → after</th>'
            '<th>Worst sector in → after</th><th>Best industry in → after</th>'
            '<th>Worst industry in → after</th><th>Sector rank corr.</th>'
            '</tr></thead><tbody>' + "".join(trs) + "</tbody></table></div>")


def build_report(res: pd.DataFrame, spikes: list[dict], thr: float,
                 pctile: float, n: int, asof, warnings: list[str],
                 k: int = 3) -> str:
    cards = []
    for sp in reversed(spikes):
        peak = sp["peak"].date()
        cards.append(
            f'<section class="spike" id="s{peak}">'
            f'<h2>Spike peaking {peak}: 12M decile spread {sp["peak_value"]:.0%}</h2>'
            f'<div class="sub">Above the threshold from {sp["start"].date()} '
            f'to {sp["end"].date()}</div>'
            f'{_reversal_line(res, peak)}'
            f'<div class="grid">{_window_html(res, peak, "into", k)}'
            f'{_window_html(res, peak, "out", k)}</div></section>')
    warn = "".join(f'<p class="note">⚠ {html.escape(w)}</p>' for w in warnings)
    months = round(n / 21)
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
</header>
<main>
<section id="summary">
  <h2>Leaders and laggards around each spike</h2>
  <p class="desc">A spike is a stretch where the equal-weighted 12M decile
  spread ran above {thr:.0%}, its {pctile:.0%} percentile since 1995 (stretches
  less than 3 months apart are merged). "Into" is the {months} months ending at
  the peak, the same window the 12M spread measures. "Out of" is the
  {months} months after the peak. Each row shows the best and worst group
  going in, and what it returned afterwards. A negative rank correlation means
  leadership reversed after the peak.</p>
  {_summary_table(res, spikes)}
  <p class="note">{" · ".join(f"<b>{PLURAL[f]}</b>: {FAMILY_NOTES[f]}" for f in FAMILIES)}.
  Sector returns use today's members, so they omit companies that later left
  the index (the dispersion series has the same bias). Fama-French data lags
  by about a month, so its "out of" window can end early; those windows are
  marked partial. Factor returns are long-short.</p>
  <p class="dl">Dataset: <a href="../data/spike_attribution.csv">spike_attribution.csv</a></p>
  {warn}
</section>
{''.join(cards)}
</main></body></html>"""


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
