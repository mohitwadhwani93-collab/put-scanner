import os, warnings, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests, yfinance as yf

warnings.filterwarnings("ignore")

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
MAX_WORKERS, SL_PCT, TGT_PCT = 12, 0.010, 0.030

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
        print(text); return
    try:
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage", data={"chat_id": TG_CHAT_ID, "text": text}, timeout=15)
    except Exception as e:
        print("TG err:", e)

def load_nifty_dir():
    ndir = {}
    try:
        df = yf.download("^NSEI", period="60d", interval="15m", progress=False, auto_adjust=False)
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df = df[["Open","Close"]].dropna().copy()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")
        for d, g in df.groupby("Date"):
            do = float(g.iloc[0]["Open"])
            for _, r in g.iterrows():
                ndir[(d, r["HM"])] = 1 if float(r["Close"]) >= do else -1
    except Exception:
        pass
    return ndir

def sim(af, entry, side):
    sl = entry*(1-SL_PCT) if side=="CE" else entry*(1+SL_PCT)
    tgt = entry*(1+TGT_PCT) if side=="CE" else entry*(1-TGT_PCT)
    risk = entry*SL_PCT
    for _, r in af.iterrows():
        hi, lo = float(r["High"]), float(r["Low"])
        if side=="CE":
            if lo <= sl: return -1.0
            if hi >= tgt: return TGT_PCT/SL_PCT
        else:
            if hi >= sl: return -1.0
            if lo <= tgt: return TGT_PCT/SL_PCT
    if len(af) == 0: return 0.0
    cl = float(af.iloc[-1]["Close"])
    return ((cl-entry) if side=="CE" else (entry-cl))/risk
def scan_sym(sym, ndir):
    try:
        df = yf.download(f"{sym}.NS", period="60d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 120: return [], False
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df = df[["Open","High","Low","Close","Volume"]].dropna().copy()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")
        daily = df.groupby("Date").agg(dh=("High","max"), dl=("Low","min"))
        daily["dr"] = daily["dh"] - daily["dl"]
        daily["pr"] = daily["dr"].shift(1)
        daily["a5"] = daily["dr"].shift(2).rolling(5).mean()
        slot_v, out = {}, []
        for d in sorted(daily.index):
            tdf = df[df["Date"] == d]
            if len(tdf) < 4: continue
            di = daily.loc[d]
            if pd.notna(di["pr"]) and pd.notna(di["a5"]) and di["pr"] < di["a5"]:
                tight_nr = di["pr"] < 0.85 * di["a5"]
                eod = tdf[tdf["HM"] <= "15:00"].copy()
                if len(eod) < 2: continue
                tp = (eod["High"] + eod["Low"] + eod["Close"]) / 3.0
                cv = eod["Volume"].cumsum()
                eod["VWAP"] = (tp * eod["Volume"]).cumsum() / cv.replace(0, float("nan"))
                for i in range(1, len(eod)):
                    b = eod.iloc[i]; hm = b["HM"]
                    if hm < "09:15" or hm > "11:15": continue
                    pv = slot_v.get(hm, [])
                    if len(pv) < 3: continue
                    av = sum(pv[-10:])/len(pv[-10:])
                    if av <= 0: continue
                    op, hi, lo, cl, vol = float(b["Open"]), float(b["High"]), float(b["Low"]), float(b["Close"]), float(b["Volume"])
                    rng = hi - lo
                    if op <= 0 or rng <= 0 or (rng/op) < 0.007 or (abs(cl-op)/rng) < 0.60: continue
                    rvol = vol/av
                    if rvol < 3.0: continue
                    side = "CE" if cl > op else "PE"
                    pt = eod.iloc[:i]
                    if not ((cl > float(pt["High"].max())) if side=="CE" else (cl < float(pt["Low"].min()))): continue
                    wick_ok = ((hi - cl)/rng <= 0.25) if side=="CE" else ((cl - lo)/rng <= 0.25)
                    vw = float(b["VWAP"]) if pd.notna(b["VWAP"]) else cl
                    vwap_ok = (cl > vw) if side=="CE" else (cl < vw)
                    nd = ndir.get((d, hm), 0)
                    nifty_ok = (nd == 0) or (nd == 1 if side=="CE" else nd == -1)
                    out.append({"d":d,"m":d.strftime("%m"),"hm":hm,"rvol":rvol,"r":sim(eod.iloc[i+1:],cl,side),
                                "wick":wick_ok,"vwap":vwap_ok,"nifty":nifty_ok,"tnr":bool(tight_nr)})
            for _, r in tdf.iterrows():
                slot_v.setdefault(r["HM"], []).append(float(r["Volume"]))
        return out, True
    except Exception:
        return [], False

def stats(label, cands, dates):
    by_d = {}
    for c in cands: by_d.setdefault(c["d"], []).append(c)
    vals, by_m, cur, ml, losses = [], {}, 0, 0, 0
    for d in dates:
        cs = by_d.get(d)
        if not cs: continue
        cs.sort(key=lambda x: (x["hm"], -x["rvol"]))
        t = cs[0]; v = t["r"]
        vals.append(v); by_m.setdefault(t["m"], []).append(v)
        if v < 0: losses += 1; cur += 1; ml = max(ml, cur)
        else: cur = 0
    n = len(vals)
    if n == 0: return f"{label}\n  0T"
    wr = sum(1 for v in vals if v > 0)/n*100
    gp, gl = sum(v for v in vals if v > 0), abs(sum(v for v in vals if v < 0))
    pf = gp/gl if gl > 0 else 9.99
    mt = " | ".join(f"{m}:{sum(vs):+.1f}R" for m, vs in sorted(by_m.items()))
    return f"{label}\n  {n}T L:{losses} WR:{wr:.1f}% Net:{sum(vals):+.2f}R PF:{pf:.2f} MaxL:{ml}\n  Mo: {mt}"

def main():
    ndir = load_nifty_dir()
    all_c, ok = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for f in as_completed([ex.submit(scan_sym, s, ndir) for s in FO_SYMBOLS]):
            cs, g = f.result(); ok += int(g); all_c.extend(cs)
    dates = sorted({c["d"] for c in all_c})
    lines = [
        f"v8.2 Quality-Filter 60D | {dates[0]}..{dates[-1]} ({len(dates)}d) | {ok}/{len(FO_SYMBOLS)} OK",
        "------------------------",
        stats("A) v8.2 Base", all_c, dates),
        stats("B) + Close Top/Bot 25% (No Wick)", [c for c in all_c if c["wick"]], dates),
        stats("C) + VWAP Alignment", [c for c in all_c if c["vwap"]], dates),
        stats("D) + NIFTY Intraday Align", [c for c in all_c if c["nifty"]], dates),
        stats("E) + Tighter NR (<0.85x Avg5)", [c for c in all_c if c["tnr"]], dates),
    ]
    send_tg("\n\n".join(lines[:1]) + "\n" + lines[1] + "\n\n" + "\n\n".join(lines[2:]))

if __name__ == "__main__":
    main()
