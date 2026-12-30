import datetime as dt
import sys, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, yfinance as yf

warnings.filterwarnings("ignore")

from mohit_put_scanner import (
    FO_SYMBOLS, MAX_WORKERS, MIN_RANGE_PCT, MIN_BODY_PCT, MIN_RVOL, SL_PCT, TGT_PCT
)

START_DATE = dt.date(2026, 12, 1)
END_DATE = dt.date(2026, 12, 30)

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

        daily = df.groupby("Date").agg(dh=("High", "max"), dl=("Low", "min"))
        drng = daily["dh"] - daily["dl"]
        daily_dates = list(daily.index)
        d_idx = {d: i for i, d in enumerate(daily_dates)}

        hits = []
        for tdate in dates:
            idx = d_idx.get(tdate)
            if idx is None or idx < 6:
                continue
            if not (float(drng.iloc[idx - 1]) < float(drng.iloc[idx - 6:idx - 1].mean())):
                continue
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

                sl = cl * (1 - SL_PCT) if side == "CE" else cl * (1 + SL_PCT)
                tgt = cl * (1 + TGT_PCT) if side == "CE" else cl * (1 - TGT_PCT)
                outcome, exit_px, exit_hm, r_mult = "EOD", cl, hm, 0.0
                for j in range(i + 1, len(tdf)):
                    fb = tdf.iloc[j]
                    if fb["HM"] > "15:15":
                        break
                    fh, fl, fc = float(fb["High"]), float(fb["Low"]), float(fb["Close"])
                    if side == "CE":
                        if fl <= sl:
                            outcome, exit_px, exit_hm, r_mult = "SL", sl, fb["HM"], -1.0
                            break
                        if fh >= tgt:
                            outcome, exit_px, exit_hm, r_mult = "TGT", tgt, fb["HM"], 3.0
                            break
                    else:
                        if fh >= sl:
                            outcome, exit_px, exit_hm, r_mult = "SL", sl, fb["HM"], -1.0
                            break
                        if fl <= tgt:
                            outcome, exit_px, exit_hm, r_mult = "TGT", tgt, fb["HM"], 3.0
                            break
                    exit_px, exit_hm = fc, fb["HM"]
                    r_mult = ((fc - cl) / (cl * SL_PCT)) if side == "CE" else ((cl - fc) / (cl * SL_PCT))

                hits.append({
                    "date": tdate, "bar": hm, "sym": sym, "side": side,
                    "entry": cl, "sl": sl, "tgt": tgt, "rvol": rvol,
                    "outcome": outcome, "exit_px": exit_px, "exit_hm": exit_hm, "r": r_mult,
                })
        return hits, True
    except Exception:
        return [], False

def main():
    nmap, dates = get_nifty_map()
    if not dates:
        print("NIFTY data load failed")
        sys.exit(1)
    print(f"=== DEC 2026 BACKTEST ({dates[0]} to {dates[-1]}, {len(dates)} days) | 1st TOP-1 ONLY ===")

    all_hits, ok_cnt = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for f in as_completed([ex.submit(scan_sym_dec, s, nmap, dates) for s in FO_SYMBOLS]):
            h, ok = f.result()
            ok_cnt += int(ok)
            all_hits.extend(h)
    print(f"Scanned: {ok_cnt}/{len(FO_SYMBOLS)} OK | Total bar matches: {len(all_hits)}\n")

    by_date = {}
    for h in all_hits:
        by_date.setdefault(h["date"], []).append(h)

    trades = []
    print("DATE       | BAR   | STOCK      | SD | ENTRY    | SL       | TGT      | RVOL  | RESULT       | R")
    print("-" * 98)
    for d in dates:
        dhits = by_date.get(d, [])
        if not dhits:
            print(f"{d} |   --  | NO TRADE   | -- |    --    |    --    |    --    |  --   | --           | --")
            continue
        first_bar = min(h["bar"] for h in dhits)
        top = max([h for h in dhits if h["bar"] == first_bar], key=lambda x: x["rvol"])
        trades.append(top)
        print(
            f"{d} | {top['bar']} | {top['sym']:<10} | {top['side']} | {top['entry']:8.2f} | "
            f"{top['sl']:8.2f} | {top['tgt']:8.2f} | {top['rvol']:4.1f}x | "
            f"{top['outcome']:<3} ({top['exit_hm']})  | {top['r']:+5.2f}R"
        )

    n = len(trades)
    if n == 0:
        print("\nNO TRADES IN DEC 2026")
        return
    wins = sum(1 for t in trades if t["r"] > 0)
    losses = sum(1 for t in trades if t["r"] < 0)
    tgts = sum(1 for t in trades if t["outcome"] == "TGT")
    sls = sum(1 for t in trades if t["outcome"] == "SL")
    eods = sum(1 for t in trades if t["outcome"] == "EOD")
    net_r = sum(t["r"] for t in trades)
    gp = sum(t["r"] for t in trades if t["r"] > 0)
    gl = abs(sum(t["r"] for t in trades if t["r"] < 0))
    pf = (gp / gl) if gl > 0 else float("inf")
    max_l, cur_l = 0, 0
    for t in trades:
        if t["r"] < 0:
            cur_l += 1
            max_l = max(max_l, cur_l)
        else:
            cur_l = 0
    print("\n=== DEC 2026 SUMMARY (1st TOP-1 ONLY) ===")
    print(f"Trades: {n}/{len(dates)} days | Win: {wins} ({wins/n*100:.1f}%) | Loss: {losses}")
    print(f"Hits: TGT {tgts} | SL {sls} | EOD {eods}")
    print(f"Net R: {net_r:+.2f}R | PF: {pf:.2f} | Max Loss Streak: {max_l}")

if __name__ == "__main__":
    main()
