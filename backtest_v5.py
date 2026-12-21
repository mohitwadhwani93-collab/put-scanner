import os, warnings, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests, yfinance as yf

warnings.filterwarnings("ignore")

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
MAX_WORKERS = 12
SL_PCT = 0.010

FO_SYMBOLS = [
    "360ONE","ABB","ABCAPITAL","ADANIENSOL","ADANIENT","ADANIGREEN","ADANIPORTS","ALKEM",
    "AMBER","AMBUJACEM","ANGELONE","APLAPOLLO","APOLLOHOSP","ASHOKLEY","ASIANPAINT","ASTRAL",
    "AUBANK","AUROPHARMA","AXISBANK","BAJAJ-AUTO","BAJAJFINSV","BAJFINANCE","BANDHANBNK",
    "BANKBARODA","BANKINDIA","BDL","BEL","BHARATFORG","BHARTIARTL","BHEL","BIOCON","BLUESTARCO",
    "BOSCHLTD","BPCL","BRITANNIA","BSE","CAMS","CANBK","CDSL","CGPOWER","CHOLAFIN","CIPLA",
    "COALINDIA","COFORGE","COLPAL","CONCOR","CROMPTON","CUMMINSIND","CYIENT","DABUR","DALBHARAT",
    "DELHIVERY","DIVISLAB","DIXON","DLF","DMART","DRREDDY","EICHERMOT","ETERNAL","EXIDEIND",
    "FEDERALBNK","FORTIS","GAIL","GLENMARK","GMRAIRPORT","GODREJCP","GODREJPROP","GRASIM",
    "HAL","HAVELLS","HCLTECH","HDFCAMC","HDFCBANK","HDFCLIFE","HEROMOTOCO","HFCL","HINDALCO",
    "HINDPETRO","HINDUNILVR","HINDZINC","HUDCO","ICICIBANK","ICICIGI","ICICIPRULI","IDEA",
    "IDFCFIRSTB","IEX","IGL","IIFL","INDHOTEL","INDIANB","INDIGO","INDUSINDBK","INDUSTOWER",
    "INFY","INOXWIND","IOC","IRB","IRCTC","IREDA","IRFC","ITC","JINDALSTEL","JIOFIN",
    "JSWENERGY","JSWSTEEL","JUBLFOOD","KALYANKJIL","KAYNES","KEI","KFINTECH","KOTAKBANK",
    "KPITTECH","LAURUSLABS","LICHSGFIN","LICI","LODHA","LT","LTF","LTIM","LUPIN","M&M",
    "MANAPPURAM","MANKIND","MARICO","MARUTI","MAXHEALTH","MAZDOCK","MCX","MFSL","MOTHERSON",
    "MPHASIS","MUTHOOTFIN","NATIONALUM","NAUKRI","NBCC","NCC","NESTLEIND","NHPC","NMDC",
    "NTPC","NYKAA","OBEROIRLTY","OFSS","OIL","ONGC","PAGEIND","PATANJALI","PAYTM","PERSISTENT",
    "PETRONET","PFC","PGEL","PHOENIXLTD","PIDILITIND","PIIND","PNB","PNBHOUSING","POLICYBZR",
    "POLYCAB","POWERGRID","PPLPHARMA","PRESTIGE","RBLBANK","RECLTD","RELIANCE","RVNL","SAIL",
    "SBICARD","SBILIFE","SBIN","SHREECEM","SHRIRAMFIN","SIEMENS","SJVN","SOLARINDS","SONACOMS",
    "SRF","SUNPHARMA","SUPREMEIND","SYNGENE","TATACONSUM","TATAELXSI","TATAPOWER","TATASTEEL",
    "TATATECH","TCS","TECHM","TIINDIA","TITAN","TORNTPHARM","TRENT","TVSMOTOR","ULTRACEMCO",
    "UNIONBANK","UNITDSPR","UNOMINDA","UPL","VBL","VEDL","VOLTAS","WIPRO","YESBANK","ZYDUSLIFE",
    "PREMIERENE","WAAREEENER","SWIGGY","HYUNDAI","NTPCGREEN","BAJAJHFL","ENRIN","FORCE",
    "FORCEMOT","NAM-INDIA","COROMANDEL","MUTHOOTMF","RADICO","SUNDRMFAST","THERMAX","TATAINVEST",
    "GODFRYPHLP","KPRMILL","APARINDS","ABBOTINDIA","3MINDIA","GLAXO"
]
def send_telegram(text):
    if not TG_TOKEN or not TG_CHAT_ID:
        print(text)
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage", data={"chat_id": TG_CHAT_ID, "text": text}, timeout=15)
    except Exception as e:
        print("TG error:", e)

def sim_trade(after_df, entry, side, tgt_pct):
    sl = entry * (1 - SL_PCT) if side == "CE" else entry * (1 + SL_PCT)
    tgt = (entry * (1 + tgt_pct) if side == "CE" else entry * (1 - tgt_pct)) if tgt_pct else None
    risk = entry * SL_PCT
    for _, r in after_df.iterrows():
        hi, lo = float(r["High"]), float(r["Low"])
        if side == "CE":
            if lo <= sl: return -1.0
            if tgt is not None and hi >= tgt: return tgt_pct / SL_PCT
        else:
            if hi >= sl: return -1.0
            if tgt is not None and lo <= tgt: return tgt_pct / SL_PCT
    if len(after_df) == 0:
        return 0.0
    cl = float(after_df.iloc[-1]["Close"])
    return ((cl - entry) if side == "CE" else (entry - cl)) / risk

def scan_sym(sym):
    try:
        df = yf.download(f"{sym}.NS", period="60d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 120:
            return [], False
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")
        daily = df.groupby("Date").agg(dh=("High", "max"), dl=("Low", "min"))
        daily["drng"] = daily["dh"] - daily["dl"]
        daily["prev_rng"] = daily["drng"].shift(1)
        daily["avg5_rng"] = daily["drng"].shift(2).rolling(5).mean()
        slot_avg, out = {}, []
        for d in sorted(daily.index):
            tdf = df[df["Date"] == d]
            if len(tdf) < 4:
                continue
            di = daily.loc[d]
            nr = pd.notna(di["prev_rng"]) and pd.notna(di["avg5_rng"]) and (di["prev_rng"] < di["avg5_rng"])
            eod = tdf[tdf["HM"] <= "15:00"]
            for i in range(1, len(eod)):
                bar = eod.iloc[i]
                hm = bar["HM"]
                if hm < "09:15" or hm > "11:15":
                    continue
                pv = slot_avg.get(hm, [])
                if len(pv) < 3:
                    continue
                av = sum(pv[-10:]) / len(pv[-10:])
                if av <= 0:
                    continue
                op, hi, lo, cl, vol = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"]), float(bar["Volume"])
                rng = hi - lo
                if op <= 0 or rng <= 0 or (rng / op) < 0.007 or (abs(cl - op) / rng) < 0.60:
                    continue
                rvol = vol / av
                if rvol < 3.0:
                    continue
                side = "CE" if cl > op else "PE"
                pt = eod.iloc[:i]
                if not ((cl > float(pt["High"].max())) if side == "CE" else (cl < float(pt["Low"].min()))):
                    continue
                af = eod.iloc[i + 1:]
                out.append({"d": d, "m": d.strftime("%Y-%m"), "hm": hm, "side": side, "rvol": rvol, "nr": bool(nr),
                            "r2": sim_trade(af, cl, side, 0.020), "r3": sim_trade(af, cl, side, 0.030), "re": sim_trade(af, cl, side, None)})
            for _, r in tdf.iterrows():
                slot_avg.setdefault(r["HM"], []).append(float(r["Volume"]))
        return out, True
    except Exception:
        return [], False
def pick_trades(cands, dates, key):
    by_d = {}
    for c in cands:
        by_d.setdefault(c["d"], []).append(c)
    res = []
    for d in dates:
        cs = by_d.get(d)
        if not cs: continue
        cs.sort(key=lambda x: (x["hm"], -x["rvol"]))
        top = cs[0]
        res.append((top["m"], top["side"], top[key]))
    return res

def fmt_stats(label, res, total_d):
    n = len(res)
    if n == 0: return f"{label}: 0T"
    vals = [x[2] for x in res]
    wr = sum(1 for v in vals if v > 0) / n * 100
    gp, gl = sum(v for v in vals if v > 0), abs(sum(v for v in vals if v < 0))
    pf = gp / gl if gl > 0 else 9.99
    cur, ml = 0, 0
    for v in vals:
        cur = (cur + 1) if v < 0 else 0
        ml = max(ml, cur)
    return f"{label}\n  {n}T ({n}/{total_d}d) WR:{wr:.1f}% Net:{sum(vals):+.2f}R PF:{pf:.2f} MaxL:{ml}"

def breakdown(label, res):
    by_m, by_s = {}, {"CE": [], "PE": []}
    for m, s, v in res:
        by_m.setdefault(m, []).append(v)
        by_s[s].append(v)
    mtxt = " | ".join(f"{m[5:]}:{sum(vs):+.1f}R({len(vs)}T)" for m, vs in sorted(by_m.items()))
    stxt = " | ".join(f"{s}:{sum(vs):+.1f}R({len(vs)}T)" for s, vs in by_s.items())
    return f"{label}\n  Mo: {mtxt}\n  Side: {stxt}"

def main():
    all_c, ok = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for f in as_completed([ex.submit(scan_sym, s) for s in FO_SYMBOLS]):
            cs, g = f.result()
            ok += int(g)
            all_c.extend(cs)
    dates = sorted({c["d"] for c in all_c})
    nr_c = [c for c in all_c if c["nr"]]
    td = len(dates)
    ta, tb, tc, te = pick_trades(all_c, dates, "r2"), pick_trades(nr_c, dates, "r2"), pick_trades(nr_c, dates, "r3"), pick_trades(nr_c, dates, "re")
    msg = (
        f"v8.2 Sanity Check (60D 15m)\n{dates[0]} to {dates[-1]} ({td}d) | {ok}/{len(FO_SYMBOLS)} OK\n"
        f"------------------------\n"
        f"{fmt_stats('A) v8.1 Base (1:2)', ta, td)}\n"
        f"{fmt_stats('B) v8.2 NR (1:2)', tb, td)}\n"
        f"{fmt_stats('C) v8.2 NR (1:3)', tc, td)}\n"
        f"{fmt_stats('D) v8.2 NR (EOD Only)', te, td)}\n"
        f"------------------------\n"
        f"{breakdown('B) NR 1:2 Split', tb)}\n"
        f"{breakdown('C) NR 1:3 Split', tc)}"
    )
    send_telegram(msg)

if __name__ == "__main__":
    main()
