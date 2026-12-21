import os, warnings, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests, yfinance as yf

warnings.filterwarnings("ignore")

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
MAX_WORKERS, SL_PCT, TGT_PCT, DAYS = 12, 0.010, 0.030, 7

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
        df = yf.download("^NSEI", period="30d", interval="15m", progress=False, auto_adjust=False)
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
def check_sym(sym, ndir):
    try:
        df = yf.download(f"{sym}.NS", period="30d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 60: return [], [], False
        if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
        df = df[["Open","High","Low","Close","Volume"]].dropna().copy()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")
        last_n = sorted(df["Date"].unique())[-DAYS:]
        daily = df.groupby("Date").agg(dh=("High","max"), dl=("Low","min"))
        daily["dr"] = daily["dh"] - daily["dl"]
        daily["prev_r"] = daily["dr"].shift(1)
        daily["avg5_r"] = daily["dr"].shift(2).rolling(5).mean()
        hits = []
        for td in last_n:
            di = daily.loc[td]
            if not (pd.notna(di["prev_r"]) and pd.notna(di["avg5_r"]) and di["prev_r"] < di["avg5_r"]): continue
            tdf = df[(df["Date"] == td) & (df["HM"] <= "15:00")]
            if len(tdf) < 2: continue
            for i in range(1, len(tdf)):
                b = tdf.iloc[i]; hm = b["HM"]
                if hm < "09:15" or hm > "11:15": continue
                op, hi, lo, cl, vol = float(b["Open"]), float(b["High"]), float(b["Low"]), float(b["Close"]), float(b["Volume"])
                rng = hi - lo
                if op <= 0 or rng <= 0 or (rng/op) < 0.007 or (abs(cl-op)/rng) < 0.60: continue
                pr = df[(df["Date"] < td) & (df["HM"] == hm)].tail(10)
                if len(pr) < 3 or pr["Volume"].mean() <= 0: continue
                rvol = vol / float(pr["Volume"].mean())
                if rvol < 3.0: continue
                side = "CE" if cl > op else "PE"
                nd = ndir.get((td, hm), 0)
                if nd != 0 and ((side == "CE" and nd != 1) or (side == "PE" and nd != -1)): continue
                pt = tdf.iloc[:i]
                if not ((cl > float(pt["High"].max())) if side == "CE" else (cl < float(pt["Low"].min()))): continue
                sl = cl*(1-SL_PCT) if side=="CE" else cl*(1+SL_PCT)
                tgt = cl*(1+TGT_PCT) if side=="CE" else cl*(1-TGT_PCT)
                af = tdf.iloc[i+1:]
                out, ex_px, ex_hm = "EOD", float(af.iloc[-1]["Close"]) if len(af) else cl, af.iloc[-1]["HM"] if len(af) else hm
                for _, r in af.iterrows():
                    rh, rl = float(r["High"]), float(r["Low"])
                    if side=="CE":
                        if rl <= sl: out, ex_px, ex_hm = "SL HIT", sl, r["HM"]; break
                        if rh >= tgt: out, ex_px, ex_hm = "TGT HIT", tgt, r["HM"]; break
                    else:
                        if rh >= sl: out, ex_px, ex_hm = "SL HIT", sl, r["HM"]; break
                        if rl <= tgt: out, ex_px, ex_hm = "TGT HIT", tgt, r["HM"]; break
                rr = ((ex_px-cl) if side=="CE" else (cl-ex_px))/(cl*SL_PCT)
                ntxt = "UP" if nd==1 else ("DN" if nd==-1 else "?")
                hits.append({"d":td,"sym":sym,"side":side,"hm":hm,"entry":cl,"sl":sl,"tgt":tgt,"rvol":rvol,"out":out,"ex_px":ex_px,"ex_hm":ex_hm,"rr":rr,"n":ntxt})
                break
        return hits, last_n, True
    except Exception:
        return [], [], False

def main():
    ndir = load_nifty_dir()
    by_d, ok, dset = {}, 0, set()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for f in as_completed([ex.submit(check_sym, s, ndir) for s in FO_SYMBOLS]):
            hs, ln, g = f.result(); ok += int(g); dset.update(ln)
            for h in hs: by_d.setdefault(h["d"], []).append(h)
    last_n = sorted(dset)[-DAYS:]
    lines = [f"v8.2+NIFTY (D) Last-7D | {ok}/{len(FO_SYMBOLS)} OK", "------------------------"]
    tot_r, wins, trades = 0.0, 0, 0
    for td in last_n:
        hs = by_d.get(td, [])
        if not hs:
            lines.append(f"{td}: No trade")
            continue
        hs.sort(key=lambda x: (x["hm"], -x["rvol"]))
        t = hs[0]; tot_r += t["rr"]; trades += 1; wins += int(t["rr"] > 0)
        lines.append(
            f"{td} | {t['sym']} {t['side']} ({t['hm']}) NIFTY:{t['n']}\n"
            f"  In ₹{t['entry']:.2f} | SL ₹{t['sl']:.2f} | TGT ₹{t['tgt']:.2f}\n"
            f"  -> {t['out']} @ ₹{t['ex_px']:.2f} ({t['ex_hm']}) | {t['rr']:+.2f}R"
        )
    lines.append(f"------------------------\n7D: {trades}/7T | W:{wins}/{trades} | Net: {tot_r:+.2f}R")
    send_tg("\n".join(lines))

if __name__ == "__main__":
    main()
