import os, warnings, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests, yfinance as yf

warnings.filterwarnings("ignore")

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
MAX_WORKERS = 12
SL_PCT, TGT_PCT, TGT3_PCT = 0.010, 0.020, 0.030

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
    tgt = entry * (1 + tgt_pct) if side == "CE" else entry * (1 - tgt_pct)
    risk = entry * SL_PCT
    for _, r in after_df.iterrows():
        hi, lo = float(r["High"]), float(r["Low"])
        if side == "CE":
            if lo <= sl: return -1.0, "SL"
            if hi >= tgt: return tgt_pct / SL_PCT, "TGT"
        else:
            if hi >= sl: return -1.0, "SL"
            if lo <= tgt: return tgt_pct / SL_PCT, "TGT"
    if len(after_df) == 0:
        return 0.0, "EOD"
    cl = float(after_df.iloc[-1]["Close"])
    ret = ((cl - entry) if side == "CE" else (entry - cl)) / risk
    return ret, "EOD"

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

        daily = df.groupby("Date").agg(dh=("High", "max"), dl=("Low", "min"), do=("Open", "first"))
        daily["drng"] = daily["dh"] - daily["dl"]
        daily["prev_h"] = daily["dh"].shift(1)
        daily["prev_l"] = daily["dl"].shift(1)
        daily["prev_rng"] = daily["drng"].shift(1)
        daily["avg5_rng"] = daily["drng"].shift(2).rolling(5).mean()
        slot_avg = {}
        dates = sorted(daily.index)
        out = []
        for d in dates:
            tdf = df[df["Date"] == d]
            if len(tdf) < 4:
                continue
            dinfo = daily.loc[d]
            ph, pl = dinfo["prev_h"], dinfo["prev_l"]
            day_open = float(dinfo["do"])
            narrow = pd.notna(dinfo["prev_rng"]) and pd.notna(dinfo["avg5_rng"]) and (dinfo["prev_rng"] < dinfo["avg5_rng"])
            eod_df = tdf[tdf["HM"] <= "15:00"]
            for i in range(1, len(eod_df)):
                bar = eod_df.iloc[i]
                hm = bar["HM"]
                if hm < "09:15" or hm > "11:15":
                    continue
                prior_vols = slot_avg.get(hm, [])
                if len(prior_vols) < 3:
                    continue
                avg_v = sum(prior_vols[-10:]) / len(prior_vols[-10:])
                if avg_v <= 0:
                    continue
                op, hi, lo, cl, vol = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"]), float(bar["Volume"])
                rng = hi - lo
                if op <= 0 or rng <= 0 or (rng / op) < 0.007 or (abs(cl - op) / rng) < 0.60:
                    continue
                rvol = vol / avg_v
                if rvol < 3.0:
                    continue
                side = "CE" if cl > op else "PE"
                prior_t = eod_df.iloc[:i]
                if not ((cl > float(prior_t["High"].max())) if side == "CE" else (cl < float(prior_t["Low"].min()))):
                    continue
                pdhl = (pd.notna(ph) and cl > ph) if side == "CE" else (pd.notna(pl) and cl < pl)
                stretch = abs(cl - day_open) / day_open if day_open > 0 else 0.0
                after = eod_df.iloc[i + 1:]
                r2, o2 = sim_trade(after, cl, side, TGT_PCT)
                r3, o3 = sim_trade(after, cl, side, TGT3_PCT)
                out.append({"d": d, "hm": hm, "rvol": rvol, "pdhl": bool(pdhl), "narrow": bool(narrow), "stretch": stretch, "r2": r2, "o2": o2, "r3": r3, "o3": o3})
            for _, r in tdf.iterrows():
                slot_avg.setdefault(r["HM"], []).append(float(r["Volume"]))
        return out, True
    except Exception:
        return [], False

def summarize(label, cands, dates, use_r3=False):
    by_d = {}
    for c in cands:
        by_d.setdefault(c["d"], []).append(c)
    trades, cur_l, max_l = [], 0, 0
    cnt = {"TGT": 0, "SL": 0, "EOD": 0}
    for d in dates:
        cs = by_d.get(d)
        if not cs:
            continue
        cs.sort(key=lambda x: (x["hm"], -x["rvol"]))
        top = cs[0]
        r, o = (top["r3"], top["o3"]) if use_r3 else (top["r2"], top["o2"])
        trades.append(r)
        cnt[o] = cnt.get(o, 0) + 1
        cur_l = (cur_l + 1) if r < 0 else 0
        max_l = max(max_l, cur_l)
    n = len(trades)
    if n == 0:
        return f"{label}\n  0T"
    wins = sum(1 for x in trades if x > 0)
    gp = sum(x for x in trades if x > 0)
    gl = abs(sum(x for x in trades if x < 0))
    pf = gp / gl if gl > 0 else 9.99
    return f"{label}\n  {n}T ({n}/{len(dates)}d) WR:{wins/n*100:.1f}% Net:{sum(trades):+.2f}R PF:{pf:.2f} MaxL:{max_l} | TGT:{cnt['TGT']} SL:{cnt['SL']} EOD:{cnt['EOD']}"

def main():
    all_c, ok = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for f in as_completed([ex.submit(scan_sym, s) for s in FO_SYMBOLS]):
            cs, good = f.result()
            ok += int(good)
            all_c.extend(cs)
    dates = sorted({c["d"] for c in all_c})
    if not dates:
        send_telegram("v8.1 Next Backtest: no data")
        return
    lines = [
        "v8.1 Next Backtest (60D 15m)",
        f"{dates[0]} to {dates[-1]} ({len(dates)}d) | {ok}/{len(FO_SYMBOLS)} OK",
        "------------------------",
        summarize("A) v8.1 Base (1:2 RR)", all_c, dates),
        summarize("B) v8.1 + PDH/PDL Break", [c for c in all_c if c["pdhl"]], dates),
        summarize("C) v8.1 + Narrow Range (Prev<Avg5)", [c for c in all_c if c["narrow"]], dates),
        summarize("D) v8.1 + Max Stretch <= 2.5%", [c for c in all_c if c["stretch"] <= 0.025], dates),
        summarize("E) v8.1 + Runner TGT (1:3 RR)", all_c, dates, use_r3=True),
    ]
    send_telegram("\n\n".join(lines[:1]) + "\n" + "\n".join(lines[1:3]) + "\n\n" + "\n\n".join(lines[3:]))

if __name__ == "__main__":
    main()
