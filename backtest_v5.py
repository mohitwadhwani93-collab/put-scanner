import os
import warnings
import datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

MAX_WORKERS = 12
MIN_RANGE_PCT = 0.007
MIN_BODY_PCT = 0.60
MIN_RVOL = 2.0
SL_PCT = 0.010
TGT_PCT = 0.020
WIN_HMS = {"09:15","09:30","09:45","10:00","10:15","10:30","10:45","11:00","11:15"}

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
        print("\n[TELEGRAM OUTPUT]\n" + text)
        return
    url = "https://" + f"api.telegram.org/bot{TG_TOKEN}/sendMessage"
    try:
        requests.post(url, data={"chat_id": TG_CHAT_ID, "text": text}, timeout=15)
    except Exception as e:
        print("TG error:", e)

def fetch_symbol(sym):
    try:
        df = yf.download(f"{sym}.NS", period="25d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 30:
            return sym, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")
        df["Date"] = df.index.date
        df["HM"] = df.index.strftime("%H:%M")
        return sym, df
    except Exception:
        return sym, None

def sim_outcome(bars_after, side, entry, sl, tgt):
    if bars_after.empty:
        return "NO_BARS", 0.0, entry, ""
    for ts, row in bars_after.iterrows():
        hi, lo = float(row["High"]), float(row["Low"])
        sl_hit = (lo <= sl) if side == "CE" else (hi >= sl)
        tgt_hit = (hi >= tgt) if side == "CE" else (lo <= tgt)
        hm = ts.strftime("%H:%M")
        if sl_hit:
            return "SL HIT", -1.0, sl, hm
        if tgt_hit:
            return "TARGET HIT", 2.0, tgt, hm
    exit_px = float(bars_after["Close"].iloc[-1])
    move = (exit_px - entry) if side == "CE" else (entry - exit_px)
    r_val = move / (entry * SL_PCT)
    return "EOD EXIT", r_val, exit_px, bars_after.index[-1].strftime("%H:%M")

def round_atm(price):
    step = 2.5 if price < 100 else 5 if price < 250 else 10 if price < 500 else 20 if price < 1000 else 50 if price < 2500 else 100 if price < 5000 else 200
    return int(round(price / step) * step) if step >= 5 else round(price / step) * step

def main():
    data = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(fetch_symbol, s) for s in FO_SYMBOLS]
        for f in as_completed(futs):
            sym, df = f.result()
            if df is not None:
                data[sym] = df

    if not data:
        send_telegram("No data fetched.")
        return

    all_dates = sorted({d for df in data.values() for d in df["Date"].unique()})
    target_date = all_dates[-1]  # Latest trading day (18 Dec 2026)

    cands = []
    for sym, df in data.items():
        day_df = df[df["Date"] == target_date]
        if len(day_df) < 4:
            continue
        for bi in range(1, len(day_df) - 1):
            bar = day_df.iloc[bi]
            hm = bar["HM"]
            if hm not in WIN_HMS:
                continue
            op, hi, lo, cl, vol = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"]), float(bar["Volume"])
            rng = hi - lo
            if op <= 0 or rng <= 0:
                continue
            rng_pct = rng / op
            body_pct = abs(cl - op) / rng
            if rng_pct < MIN_RANGE_PCT or body_pct < MIN_BODY_PCT:
                continue
            prior = df[(df["Date"] < target_date) & (df["HM"] == hm)].tail(10)
            if len(prior) < 3 or prior["Volume"].mean() <= 0:
                continue
            rvol = vol / float(prior["Volume"].mean())
            if rvol < MIN_RVOL:
                continue

            side = "CE" if cl > op else "PE"
            sl = cl * (1.0 - SL_PCT) if side == "CE" else cl * (1.0 + SL_PCT)
            tgt = cl * (1.0 + TGT_PCT) if side == "CE" else cl * (1.0 - TGT_PCT)
            ba = day_df.iloc[bi + 1:]
            # Close time of 15m bar is hm + 15 min
            bar_dt = day_df.index[bi]
            alert_hm = (bar_dt + dt.timedelta(minutes=15)).strftime("%H:%M")
            cands.append((hm, -rvol, sym, side, alert_hm, cl, sl, tgt, rng_pct*100, body_pct*100, rvol, ba))
            break

    if not cands:
        send_telegram(f"v8 Replay ({target_date}): No Top-1 match found ({len(data)}/{len(FO_SYMBOLS)} OK)")
        return

    cands.sort(key=lambda x: (x[0], x[1]))
    hm, _, sym, side, alert_hm, cl, sl, tgt, rp, bp, rv, ba = cands[0]
    out_lbl, r_val, exit_px, exit_hm = sim_outcome(ba, side, cl, sl, tgt)
    day_hi = float(ba["High"].max()) if not ba.empty else cl
    day_lo = float(ba["Low"].min()) if not ba.empty else cl
    strike = round_atm(cl)

    msg = (
        f"v8 Aaj Ka Exact Replay ({target_date})\n"
        f"------------------------\n"
        f"Alert Time: {alert_hm} IST (Bar: {hm})\n"
        f"Trade: {sym} {strike} {side}\n"
        f"Spot Entry: ₹{cl:.2f}\n"
        f"SL (-1.0%): ₹{sl:.2f}\n"
        f"Target (+2.0%): ₹{tgt:.2f}\n"
        f"Strength: Range {rp:.2f}% | Body {bp:.0f}% | RVol {rv:.2f}x\n"
        f"------------------------\n"
        f"Outcome: {out_lbl} @ ₹{exit_px:.2f} ({exit_hm} IST) | {r_val:+.2f}R\n"
        f"After Entry High/Low: ₹{day_hi:.2f} / ₹{day_lo:.2f}\n"
        f"Total first-burst stocks: {len(cands)} | Scanned: {len(data)}/{len(FO_SYMBOLS)} OK"
    )
    send_telegram(msg)

if __name__ == "__main__":
    main()
