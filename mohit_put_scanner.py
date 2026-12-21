import os
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
SL_PCT, TGT_PCT = 0.010, 0.020
WIN_1130 = {"09:15","09:30","09:45","10:00","10:15","10:30","10:45","11:00","11:15"}
WIN_1015 = {"09:15","09:30","09:45","10:00"}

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

def send_tg(text):
    if not TG_TOKEN or not TG_CHAT_ID:
        print(text)
        return
    url = "https://" + f"api.telegram.org/bot{TG_TOKEN}/sendMessage"
    try:
        requests.post(url, data={"chat_id": TG_CHAT_ID, "text": text}, timeout=15)
    except Exception as e:
        print("TG error:", e)

def fetch(sym):
    try:
        df = yf.download(f"{sym}.NS", period="60d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 60:
            return sym, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open","High","Low","Close","Volume"]].dropna().copy()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")
        return sym, df
    except Exception:
        return sym, None

def sim(ba, side, entry):
    if ba.empty: return 0.0, "SKIP"
    sd = entry * SL_PCT
    sl = entry - sd if side == "CE" else entry + sd
    tgt = entry + entry * TGT_PCT if side == "CE" else entry - entry * TGT_PCT
    for _, r in ba.iterrows():
        hi, lo = float(r["High"]), float(r["Low"])
        if (lo <= sl) if side == "CE" else (hi >= sl): return -1.0, "SL"
        if (hi >= tgt) if side == "CE" else (lo <= tgt): return 2.0, "TGT"
    ex = float(ba["Close"].iloc[-1])
    return ((ex - entry) if side == "CE" else (entry - ex)) / sd, "EOD"

def summ(name, tr, nd):
    if not tr: return f"{name}: 0T"
    df = pd.DataFrame(tr)
    n, wr, net = len(df), 100*(df["r"] > 0).mean(), df["r"].sum()
    gp, gl = df.loc[df["r"] > 0, "r"].sum(), abs(df.loc[df["r"] <= 0, "r"].sum())
    pf = gp / gl if gl > 0 else 99.9
    ml = cl = 0
    for r in df["r"]:
        cl = cl + 1 if r <= 0 else 0
        ml = max(ml, cl)
    outs = " ".join(f"{k}:{v}" for k, v in df["o"].value_counts().items())
    return f"{name}\n  {n}T ({df['d'].nunique()}/{nd}d) WR:{wr:.1f}% Net:{net:+.2f}R PF:{pf:.2f} MaxL:{ml} | {outs}"

def main():
    data = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for sym, df in (f.result() for f in as_completed([ex.submit(fetch, s) for s in FO_SYMBOLS])):
            if df is not None: data[sym] = df
    dates = sorted({d for df in data.values() for d in df["Date"].unique()})[10:]
    keys = ["base", "dayhl", "early", "rng10", "hl_rv3"]
    cands = {k: {} for k in keys}

    for sym, df in data.items():
        savg = df.groupby(["HM","Date"])["Volume"].first().groupby(level=0).apply(lambda s: s.rolling(10).mean().shift(1))
        if isinstance(savg.index, pd.MultiIndex) and savg.index.nlevels == 3:
            savg.index = savg.index.droplevel(0)
        for d in dates:
            db = df[df["Date"] == d]
            if len(db) < 6: continue
            got = {k: False for k in keys}
            for bi in range(1, len(db) - 2):
                b = db.iloc[bi]
                hm = b["HM"]
                if hm not in WIN_1130: continue
                op, hi, lo, cl, vol = float(b["Open"]), float(b["High"]), float(b["Low"]), float(b["Close"]), float(b["Volume"])
                rng = hi - lo
                if op <= 0 or rng <= 0 or (rng / op) < 0.007 or (abs(cl - op) / rng) < 0.60: continue
                av = float(savg.loc[(hm, d)]) if ((hm, d) in savg.index and pd.notna(savg.loc[(hm, d)]) and savg.loc[(hm, d)] > 0) else 0.0
                rvol = vol / av if av > 0 else 1.0
                if rvol < 2.0: continue
                side = "CE" if cl > op else "PE"
                prior = db.iloc[:bi]
                day_hl_ok = (cl > float(prior["High"].max())) if side == "CE" else (cl < float(prior["Low"].min()))
                rec = (hm, -rvol, sym, side, cl, db.iloc[bi+1:])
                conds = {
                    "base": True,
                    "dayhl": day_hl_ok,
                    "early": hm in WIN_1015,
                    "rng10": (rng / op) >= 0.010,
                    "hl_rv3": day_hl_ok and rvol >= 3.0,
                }
                for k, ok in conds.items():
                    if ok and not got[k]:
                        cands[k].setdefault(d, []).append(rec)
                        got[k] = True

    res = {}
    for k in keys:
        res[k] = []
        for d in dates:
            if d in cands[k]:
                cands[k][d].sort(key=lambda x: (x[0], x[1]))
                _, _, sym, side, cl, ba = cands[k][d][0]
                r, o = sim(ba, side, cl)
                res[k].append({"d": d, "r": r, "o": o})

    msg = (
        f"v8 Trap-Filter Backtest (60D 15m)\n"
        f"{dates[0]} to {dates[-1]} ({len(dates)}d) | {len(data)}/{len(FO_SYMBOLS)} OK\n"
        f"Fixed 1% SL / 2% TGT (1:2 RR)\n------------------------\n"
        + summ("A) Base v8 (9:15-11:30)", res["base"], len(dates)) + "\n\n"
        + summ("B) v8 + Day High/Low Break", res["dayhl"], len(dates)) + "\n\n"
        + summ("C) v8 Early (9:15-10:15)", res["early"], len(dates)) + "\n\n"
        + summ("D) v8 + Range >= 1.0%", res["rng10"], len(dates)) + "\n\n"
        + summ("E) Day H/L + RVol >= 3.0x", res["hl_rv3"], len(dates))
    )
    send_tg(msg)

if __name__ == "__main__":
    main()
