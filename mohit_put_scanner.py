import os
import time
import warnings
import datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# ---- CONFIG (v8 Chalti-Train Live + FYERS API v3 Option Chain) ----
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

FYERS_APP_ID = os.environ.get("FYERS_APP_ID", "").strip()
FYERS_ACCESS_TOKEN = os.environ.get("FYERS_ACCESS_TOKEN", "").strip()

MAX_WORKERS = 12
MIN_RANGE_PCT = 0.007   # >= 0.7% 15m candle range (speed)
MIN_BODY_PCT = 0.60     # >= 60% solid body (low wick)
MIN_RVOL = 2.0          # >= 2.0x vs 10-day avg volume for same 15m slot
SL_PCT = 0.010          # Fixed 1.0% spot SL (~15-20% option)
TGT_PCT = 0.020         # Fixed 2.0% spot TGT (Strict 1:2 RR, ~30-40% option)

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

def get_expiry_label(today_ist):
    """Last Tuesday approximation: use next month if near month-end (< 5 days left)."""
    year, month = today_ist.year, today_ist.month
    next_m = dt.date(year + 1, 1, 1) if month == 12 else dt.date(year, month + 1, 1)
    last_day = next_m - dt.timedelta(days=1)
    offset = (last_day.weekday() - 1) % 7
    expiry_dt = last_day - dt.timedelta(days=offset)
    if (expiry_dt - today_ist).days < 5:
        after_m = dt.date(next_m.year + 1, 1, 1) if next_m.month == 12 else dt.date(next_m.year, next_m.month + 1, 1)
        return after_m.strftime("%b").upper() if after_m != next_m else next_m.strftime("%b").upper()
    return today_ist.strftime("%b").upper()

def get_strike_step(price):
    if price < 100:
        return 2.5
    elif price < 250:
        return 5
    elif price < 500:
        return 10
    elif price < 1000:
        return 20
    elif price < 2500:
        return 50
    elif price < 5000:
        return 100
    return 200

def round_atm_strike(price):
    step = get_strike_step(price)
    val = round(price / step) * step
    return int(val) if step >= 5 else val

def fetch_fyers_option_details(sym, side, spot_price, today_ist):
    """Fetch live ATM + 1-ITM Option Chain details (LTP, Bid-Ask, OI, Delta/IV) from FYERS API v3."""
    if not FYERS_APP_ID or not FYERS_ACCESS_TOKEN:
        return None, "FYERS_APP_ID / FYERS_ACCESS_TOKEN missing"
    try:
        from fyers_apiv3 import fyersModel
        fyers = fyersModel.FyersModel(
            client_id=FYERS_APP_ID,
            is_async=False,
            token=FYERS_ACCESS_TOKEN,
            log_path=""
        )
        fyers_sym = f"NSE:{sym}-EQ"
        base_resp = fyers.optionchain(data={
            "symbol": fyers_sym,
            "strikecount": 3,
            "timestamp": "",
            "greeks": "1"
        })
        if not isinstance(base_resp, dict) or base_resp.get("s") != "ok":
            return None, f"FYERS error: {base_resp.get('message', 'token expired?')}"

        data = base_resp.get("data", {})
        expiries = data.get("expiryData", [])
        chosen_exp_date = ""
        chosen_ts = ""
        for e in expiries:
            try:
                ed = dt.datetime.strptime(e.get("date", ""), "%d-%m-%Y").date()
                if (ed - today_ist).days >= 5:
                    chosen_exp_date = e.get("date", "")
                    chosen_ts = str(e.get("expiry", ""))
                    break
            except Exception:
                continue

        if chosen_ts and expiries and chosen_ts != str(expiries[0].get("expiry", "")):
            r2 = fyers.optionchain(data={
                "symbol": fyers_sym,
                "strikecount": 3,
                "timestamp": chosen_ts,
                "greeks": "1"
            })
            if isinstance(r2, dict) and r2.get("s") == "ok":
                data = r2.get("data", data)
        elif expiries and not chosen_exp_date:
            chosen_exp_date = expiries[0].get("date", "")

        chain = data.get("optionsChain", [])
        live_spot = spot_price
        for row in chain:
            if row.get("strike_price") == -1 and row.get("ltp"):
                live_spot = float(row["ltp"])
                break

        opts = [r for r in chain if r.get("option_type") == side and r.get("strike_price", -1) > 0]
        if not opts:
            return None, "No option strikes returned"

        opts_sorted = sorted(opts, key=lambda r: float(r["strike_price"]))
        atm = min(opts_sorted, key=lambda r: abs(float(r["strike_price"]) - live_spot))
        atm_idx = opts_sorted.index(atm)

        itm = None
        if side == "CE" and atm_idx > 0:
            itm = opts_sorted[atm_idx - 1]
        elif side == "PE" and atm_idx < len(opts_sorted) - 1:
            itm = opts_sorted[atm_idx + 1]

        def fmt_opt(row):
            if not row:
                return None
            ltp = float(row.get("ltp") or 0)
            bid = float(row.get("bid") or 0)
            ask = float(row.get("ask") or 0)
            oi = int(row.get("oi") or 0)
            g = row.get("greeks") or {}
            delta = float(g.get("delta") or (0.50 if row is atm else 0.65))
            iv = float(g.get("iv") or 0)
            spread = (ask - bid) if (ask > 0 and bid > 0) else 0.0
            opt_sl = max(0.05, ltp - abs(delta) * (live_spot * SL_PCT)) if ltp > 0 else 0
            opt_tgt = (ltp + abs(delta) * (live_spot * TGT_PCT)) if ltp > 0 else 0
            return {
                "symbol": row.get("symbol", ""),
                "strike": row.get("strike_price"),
                "ltp": ltp,
                "bid": bid,
                "ask": ask,
                "spread": spread,
                "oi": oi,
                "delta": delta,
                "iv": iv,
                "opt_sl": opt_sl,
                "opt_tgt": opt_tgt,
            }

        return {
            "expiry": chosen_exp_date,
            "live_spot": live_spot,
            "atm": fmt_opt(atm),
            "itm": fmt_opt(itm),
        }, ""
    except Exception as e:
        return None, f"FYERS exception: {str(e)[:80]}"

def scan_symbol(sym, today_ist):
    try:
        df = yf.download(f"{sym}.NS", period="25d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 30:
            return None, False
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
        else:
            df.index = df.index.tz_convert("Asia/Kolkata")

        df["Date"] = df.index.date
        df["HM"] = df.index.strftime("%H:%M")

        today_df = df[df["Date"] == today_ist]
        if today_df.empty:
            return None, True

        now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        completed = today_df[today_df.index <= (now_ist - dt.timedelta(minutes=15))]
        bar = today_df.iloc[-1] if completed.empty else completed.iloc[-1]

        hm = bar["HM"]
        if hm < "09:15" or hm > "11:15":
            return None, True

        op, hi, lo, cl, vol = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"]), float(bar["Volume"])
        rng = hi - lo
        if op <= 0 or rng <= 0:
            return None, True

        rng_pct = rng / op
        body_pct = abs(cl - op) / rng
        if rng_pct < MIN_RANGE_PCT or body_pct < MIN_BODY_PCT:
            return None, True

        prior = df[(df["Date"] < today_ist) & (df["HM"] == hm)].tail(10)
        if len(prior) < 3 or prior["Volume"].mean() <= 0:
            return None, True

        avg_vol = float(prior["Volume"].mean())
        rvol = vol / avg_vol
        if rvol < MIN_RVOL:
            return None, True

        side = "CE" if cl > op else "PE"
        return {
            "sym": sym,
            "side": side,
            "hm": hm,
            "entry": cl,
            "sl": cl * (1.0 - SL_PCT) if side == "CE" else cl * (1.0 + SL_PCT),
            "tgt": cl * (1.0 + TGT_PCT) if side == "CE" else cl * (1.0 - TGT_PCT),
            "rng_pct": rng_pct * 100.0,
            "body_pct": body_pct * 100.0,
            "rvol": rvol,
        }, True
    except Exception:
        return None, False

def main():
    now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
    today_ist = now_ist.date()
    exp_lbl = get_expiry_label(today_ist)

    matches = []
    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(scan_symbol, s, today_ist) for s in FO_SYMBOLS]
        for f in as_completed(futs):
            res, ok = f.result()
            if ok:
                ok_cnt += 1
            if res is not None:
                matches.append(res)

    failed = len(FO_SYMBOLS) - ok_cnt
    time_str = now_ist.strftime("%d %b %Y, %H:%M IST")

    if not matches:
        msg = (
            f"Mohit v8 Chalti-Train ({time_str})\n"
            f"No Top-1 burst candle matched (Range>=0.7%, Body>=60%, RVol>=2x)\n"
            f"Next scan in 15 min | Scanned: {ok_cnt}/{len(FO_SYMBOLS
