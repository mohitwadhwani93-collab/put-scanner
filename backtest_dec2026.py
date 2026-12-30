import datetime as dt
import sys, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, yfinance as yf

warnings.filterwarnings("ignore")

from mohit_put_scanner import (
    FO_SYMBOLS, MAX_WORKERS, MIN_RANGE_PCT, MIN_BODY_PCT, MIN_RVOL, SL_PCT
)

START_DATE = dt.date(2026, 10, 1)
END_DATE = dt.date(2026, 12, 30)

# (label, tgt_pct, exit_hm, min_adr_pct)
VARIANTS = [
    ("A: 1:3 | EOD 15:15 (Base)",        0.030, "15:15", 0.0),
    ("B: 1:2 | EOD 15:15",               0.020, "15:15", 0.0),
    ("C: 1:2 | 13:00 Stop",              0.020, "13:00", 0.0),
    ("D: 1:3 | ADR>=2.5% | EOD 15:15",   0.030, "15:15", 2.5),
        ("E: 1:2 | ADR>=2.5% | 13:00 Stop",  0.020, "13:00", 2.5),
    ("F: 1:2 | ADR>=2.5% | EOD 15:15",   0.020, "15:15", 2.5),
]

def get_nifty_map():
    df = yf.download("^NSEI", period="60d", interval="15m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return {}, []
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "Close"]].dropna().copy()
    df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
    df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")
    nmap = {}
    dates = sorted(d for d in df["Date"].unique() if START_DATE <= d <= END_DATE)
    for d in dates:
        nt = df[df["Date"] == d]
        do = float(nt.iloc[0]["Open"])
        nmap[d] = {r["HM"]: (1 if float(r["Close"]) >= do else -1) for _, r in nt.iterrows()}
    return nmap, dates

def eval_exit(tdf, i, side, cl, tgt_pct, max_hm):
    sl = cl * (1 - SL_PCT) if side == "CE" else cl * (1 + SL_PCT)
    tgt = cl * (1 + tgt_pct) if side == "CE" else cl * (1 - tgt_pct)
    tgt_r = tgt_pct / SL_PCT
    outcome, r_mult = "EOD", 0.0
    for j in range(i + 1, len(tdf)):
        fb = tdf.iloc[j]
        if fb["HM"] > max_hm:
            break
        fh, fl, fc = float(fb["High"]), float(fb["Low"]), float(fb["Close"])
        if side == "CE":
            if fl <= sl:
                return "SL", -1.0
            if fh >= tgt:
                return "TGT", tgt_r
        else:
            if fh >= sl:
                return "SL", -1.0
            if fl <= tgt:
                return "TGT", tgt_r
        r_mult = ((fc - cl) / (cl * SL_PCT)) if side == "CE" else ((cl - fc) / (cl * SL_PCT))
    return outcome, r_mult

def scan_sym_dec(sym, nmap, dates):
    try:
        df = yf.download(f"{sym}.NS", period="60d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 100:
            return [], False
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")

        daily = df.groupby("Date").agg(dh=("High", "max"), dl=("Low", "min"), dc=("Close", "last"))
        drng = daily["dh"] - daily["dl"]
        drng_pct = (drng / daily["dc"]) * 100.0
        d_idx = {d: i for i, d in enumerate(daily.index)}

        hits = []
        for tdate in dates:
            idx = d_idx.get(tdate)
            if idx is None or idx < 6:
                continue
            if not (float(drng.iloc[idx - 1]) < float(drng.iloc[idx - 6:idx - 1].mean())):
                continue
            adr10 = float(drng_pct.iloc[max(0, idx - 10):idx].mean())
            tdf = df[df["Date"] == tdate].reset_index(drop=True)
            if len(tdf) < 2:
                continue
            ndir = nmap.get(tdate, {})
            for i in range(1, len(tdf)):
                bar = tdf.iloc[i]
                hm = bar["HM"]
                if hm < "09:15" or hm > "11:15":
                    continue
                op, hi, lo, cl, vol = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"]), float(bar["Volume"])
                rng = hi - lo
                if op <= 0 or rng <= 0 or (rng / op) < MIN_RANGE_PCT or (abs(cl - op) / rng) < MIN_BODY_PCT:
                    continue
                prior = df[(df["Date"] < tdate) & (df["HM"] == hm)].tail(10)
                if len(prior) < 3 or prior["Volume"].mean() <= 0:
                    continue
                rvol = vol / float(prior["Volume"].mean())
                if rvol < MIN_RVOL:
                    continue
                side = "CE" if cl > op else "PE"
                nd = ndir.get(hm, 0)
                if nd != 0 and ((side == "CE" and nd != 1) or (side == "PE" and nd != -1)):
                    continue
                prior_today = tdf.iloc[:i]
                if not ((cl > float(prior_today["High"].max())) if side == "CE" else (cl < float(prior_today["Low"].min()))):
                    continue

                res = {}
                for lbl, tp, ehm, _ in VARIANTS:
                    res[lbl] = eval_exit(tdf, i, side, cl, tp, ehm)
                hits.append({
                    "date": tdate, "bar": hm, "sym": sym, "side": side,
                    "rvol": rvol, "adr10": adr10, "res": res,
                })
        return hits, True
    except Exception:
        return [], False

def main():
    nmap, dates = get_nifty_map()
    if not dates:
        print("NIFTY data load failed")
        sys.exit(1)
    print(f"=== DEC 2026 EOD SOLUTION TEST ({dates[0]} to {dates[-1]}, {len(dates)} days) ===")

    all_hits, ok_cnt = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for f in as_completed([ex.submit(scan_sym_dec, s, nmap, dates) for s in FO_SYMBOLS]):
            h, ok = f.result()
            ok_cnt += int(ok)
            all_hits.extend(h)
    print(f"Scanned: {ok_cnt}/{len(FO_SYMBOLS)} OK | Total bar matches: {len(all_hits)}\n")

    print("VARIANT                         | T  | TGT | SL | EOD | PURE(TGT-SL) | TOTAL R | PF   | MaxL")
    print("-" * 96)
    for lbl, tp, ehm, min_adr in VARIANTS:
        by_date = {}
        for h in all_hits:
            if h["adr10"] >= min_adr:
                by_date.setdefault(h["date"], []).append(h)
        trades = []
        for d in dates:
            dh = by_date.get(d, [])
            if not dh:
                continue
            fb = min(x["bar"] for x in dh)
            top = max([x for x in dh if x["bar"] == fb], key=lambda x: x["rvol"])
            trades.append(top["res"][lbl])
        n = len(trades)
        if n == 0:
            print(f"{lbl:<31} |  0 |  -- | -- |  -- |           -- |      -- |   -- |   --")
            continue
        tgts = sum(1 for o, _ in trades if o == "TGT")
        sls = sum(1 for o, _ in trades if o == "SL")
        eods = sum(1 for o, _ in trades if o == "EOD")
        pure_r = sum(r for o, r in trades if o in ("TGT", "SL"))
        tot_r = sum(r for _, r in trades)
        gp = sum(r for _, r in trades if r > 0)
        gl = abs(sum(r for _, r in trades if r < 0))
        pf = (gp / gl) if gl > 0 else float("inf")
        max_l = cur_l = 0
        for _, r in trades:
            if r < 0:
                cur_l += 1
                max_l = max(max_l, cur_l)
            else:
                cur_l = 0
        print(
            f"{lbl:<31} | {n:2d} |  {tgts:2d} | {sls:2d} |  {eods:2d} | "
            f"{pure_r:+11.2f}R | {tot_r:+6.2f}R | {pf:4.2f} |   {max_l:2d}"
        )

if __name__ == "__main__":
    main()
