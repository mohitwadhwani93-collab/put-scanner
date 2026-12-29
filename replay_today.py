import datetime as dt
import os, sys, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, yfinance as yf

warnings.filterwarnings("ignore")

from mohit_put_scanner import (
    FO_SYMBOLS, MAX_WORKERS, MIN_RANGE_PCT, MIN_BODY_PCT, MIN_RVOL, SL_PCT, TGT_PCT
)

TARGET_DATE = os.environ.get("TARGET_DATE", "").strip()  # YYYY-MM-DD (blank = latest trading day)

def get_nifty_data():
    df = yf.download("^NSEI", period="10d", interval="15m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "Close"]].dropna().copy()
    df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
    df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")
    return df

def replay_sym(sym, tdate, ndir):
    try:
        df = yf.download(f"{sym}.NS", period="25d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 30:
            return [], False
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")

        prev_daily = df[df["Date"] < tdate].groupby("Date").agg(dh=("High", "max"), dl=("Low", "min"))
        if len(prev_daily) < 6:
            return [], True
        drng = prev_daily["dh"] - prev_daily["dl"]
        if not (float(drng.iloc[-1]) < float(drng.iloc[-6:-1].mean())):
            return [], True

        tdf = df[df["Date"] == tdate].reset_index(drop=True)
        if len(tdf) < 2:
            return [], True

        hits = []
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
                "sym": sym, "side": side, "bar_hm": hm, "entry": cl,
                "sl": sl, "tgt": tgt, "rvol": rvol,
                "rng_pct": (rng / op) * 100, "body_pct": (abs(cl - op) / rng) * 100,
                "nifty": "UP" if nd == 1 else ("DN" if nd == -1 else "?"),
                "outcome": outcome, "exit_px": exit_px, "exit_hm": exit_hm, "r": r_mult,
            })
        return hits, True
    except Exception:
        return [], False

def main():
    ndf = get_nifty_data()
    if ndf is None or ndf.empty:
        print("NIFTY data load failed")
        sys.exit(1)
    tdate = dt.date.fromisoformat(TARGET_DATE) if TARGET_DATE else ndf["Date"].max()
    nt = ndf[ndf["Date"] == tdate]
    do = float(nt.iloc[0]["Open"])
    ndir = {r["HM"]: (1 if float(r["Close"]) >= do else -1) for _, r in nt.iterrows()}
    print(f"=== REPLAY DATE: {tdate} | NIFTY Open: {do:.2f} | Close: {float(nt.iloc[-1]['Close']):.2f} ===")

    all_hits, ok_cnt = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for f in as_completed([ex.submit(replay_sym, s, tdate, ndir) for s in FO_SYMBOLS]):
            h, ok = f.result()
            ok_cnt += int(ok)
            all_hits.extend(h)
    print(f"Scanned: {ok_cnt}/{len(FO_SYMBOLS)} OK | Total bar matches: {len(all_hits)}")
    if not all_hits:
        print("RESULT: NO TRADE MATCHED v8.2+NIFTY TODAY")
        return

    by_bar = {}
    for h in all_hits:
        by_bar.setdefault(h["bar_hm"], []).append(h)

    first_top = None
    print("\n--- SCAN-BY-SCAN TOP-1 ---")
    for hm in sorted(by_bar.keys()):
        cands = sorted(by_bar[hm], key=lambda x: x["rvol"], reverse=True)
        t = cands[0]
        if first_top is None:
            first_top = t
        print(
            f"Bar {hm} | {t['sym']} {t['side']} | Entry {t['entry']:.2f} | SL {t['sl']:.2f} | TGT {t['tgt']:.2f} "
            f"| RVol {t['rvol']:.2f}x | Rng {t['rng_pct']:.2f}% | Body {t['body_pct']:.0f}% | NIFTY {t['nifty']} "
            f"==> {t['outcome']} @ {t['exit_px']:.2f} ({t['exit_hm']}) [{t['r']:+.2f}R] (matches: {len(cands)})"
        )

    print("\n=== 1st TOP-1 OF DAY (TRADEABLE RULE) ===")
    ft = first_top
    print(
        f"{ft['sym']} {ft['side']} | Bar {ft['bar_hm']} | Entry ₹{ft['entry']:.2f} | "
        f"SL ₹{ft['sl']:.2f} | TGT ₹{ft['tgt']:.2f} | RVol {ft['rvol']:.2f}x\n"
        f"OUTCOME: {ft['outcome']} at ₹{ft['exit_px']:.2f} ({ft['exit_hm']} IST) => {ft['r']:+.2f}R"
    )

if __name__ == "__main__":
    main()
