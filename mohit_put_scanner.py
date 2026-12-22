import os, base64, warnings, datetime as dt
from urllib.parse import urlparse, parse_qs
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd, requests, yfinance as yf

warnings.filterwarnings("ignore")

# ---- CONFIG (v8.2+NIFTY NR Breakout + Auto-TOTP FYERS v3) ----
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
FYERS_APP_ID = os.environ.get("FYERS_APP_ID", "").strip()
FYERS_SECRET_KEY = os.environ.get("FYERS_SECRET_KEY", "").strip()
FYERS_USER_ID = os.environ.get("FYERS_USER_ID", "").strip()
FYERS_PIN = os.environ.get("FYERS_PIN", "").strip()
FYERS_TOTP_KEY = os.environ.get("FYERS_TOTP_KEY", "").replace(" ", "").strip()
FYERS_ACCESS_TOKEN = os.environ.get("FYERS_ACCESS_TOKEN", "").strip()
FYERS_REDIRECT_URI = os.environ.get("FYERS_REDIRECT_URI", "https://www.google.com").strip()

MAX_WORKERS = 12
MIN_RANGE_PCT = 0.007
MIN_BODY_PCT = 0.60
MIN_RVOL = 3.0
SL_PCT = 0.010
TGT_PCT = 0.030          # Strict 1:3 RR (60D: +26.12R, PF 2.35, MaxL 3, Dec +5.1R)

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
    try:
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage", data={"chat_id": TG_CHAT_ID, "text": text}, timeout=15)
    except Exception as e:
        print("TG error:", e)

def _b64(s):
    return base64.b64encode(s.encode("ascii")).decode("ascii")

def get_nifty_dir_today(today_ist):
    ndir = {}
    try:
        df = yf.download("^NSEI", period="5d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return ndir
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "Close"]].dropna().copy()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")
        tdf = df[df["Date"] == today_ist]
        if tdf.empty:
            return ndir
        do = float(tdf.iloc[0]["Open"])
        for _, r in tdf.iterrows():
            ndir[r["HM"]] = 1 if float(r["Close"]) >= do else -1
    except Exception:
        pass
    return ndir
def get_fyers_token():
    if FYERS_ACCESS_TOKEN:
        return FYERS_ACCESS_TOKEN, ""
    if not all([FYERS_APP_ID, FYERS_SECRET_KEY, FYERS_USER_ID, FYERS_PIN, FYERS_TOTP_KEY]):
        return "", "FYERS secrets incomplete"
    hdr = {"User-Agent": "Mozilla/5.0"}
    try:
        import pyotp
        from fyers_apiv3 import fyersModel
        r1 = requests.post("https://api-t2.fyers.in/vagator/v2/send_login_otp", json={"fy_id": FYERS_USER_ID, "app_id": "2"}, headers=hdr, timeout=15).json()
        if "request_key" not in r1:
            r1 = requests.post("https://api-t2.fyers.in/vagator/v2/send_login_otp_v2", json={"fy_id": _b64(FYERS_USER_ID), "app_id": "2"}, headers=hdr, timeout=15).json()
        if "request_key" not in r1:
            return "", f"OTP step fail: {r1.get('message', r1.get('code', 'err'))}"
        totp = pyotp.TOTP(FYERS_TOTP_KEY).now()
        r2 = requests.post("https://api-t2.fyers.in/vagator/v2/verify_otp", json={"request_key": r1["request_key"], "otp": totp}, headers=hdr, timeout=15).json()
        if "request_key" not in r2:
            return "", f"TOTP fail: {r2.get('message', r2.get('code', 'err'))}"
        r3 = requests.post("https://api-t2.fyers.in/vagator/v2/verify_pin", json={"request_key": r2["request_key"], "identity_type": "pin", "identifier": FYERS_PIN}, headers=hdr, timeout=15).json()
        bearer = (r3.get("data") or {}).get("access_token", "")
        if not bearer:
            r3 = requests.post("https://api-t2.fyers.in/vagator/v2/verify_pin_v2", json={"request_key": r2["request_key"], "identity_type": "pin", "identifier": _b64(FYERS_PIN)}, headers=hdr, timeout=15).json()
            bearer = (r3.get("data") or {}).get("access_token", "")
        if not bearer:
            return "", f"PIN fail: {r3.get('message', r3.get('code', 'err'))}"
        app_prefix, app_type = FYERS_APP_ID.split("-", 1) if "-" in FYERS_APP_ID else (FYERS_APP_ID, "100")
        r4 = requests.post(
            "https://api-t1.fyers.in/api/v3/token",
            headers={"authorization": f"Bearer {bearer}", "User-Agent": "Mozilla/5.0"},
            json={"fyers_id": FYERS_USER_ID, "app_id": app_prefix, "redirect_uri": FYERS_REDIRECT_URI,
                  "appType": app_type, "code_challenge": "", "state": "v82", "scope": "", "nonce": "",
                  "response_type": "code", "create_cookie": True},
            timeout=15
        ).json()
        url = r4.get("Url", "")
        auth_code = parse_qs(urlparse(url).query).get("auth_code", [""])[0]
        if not auth_code:
            return "", f"Auth code fail: {r4.get('message', r4.get('code', 'err'))}"
        sess = fyersModel.SessionModel(client_id=FYERS_APP_ID, secret_key=FYERS_SECRET_KEY, redirect_uri=FYERS_REDIRECT_URI, response_type="code", grant_type="authorization_code")
        sess.set_token(auth_code)
        tok = sess.generate_token().get("access_token", "")
        return (tok, "") if tok else ("", "FYERS token exchange failed")
    except Exception as e:
        return "", f"FYERS login err: {str(e)[:70]}"

def get_expiry_label(today_ist):
    y, m = today_ist.year, today_ist.month
    nm = dt.date(y + 1, 1, 1) if m == 12 else dt.date(y, m + 1, 1)
    ld = nm - dt.timedelta(days=1)
    exp = ld - dt.timedelta(days=(ld.weekday() - 1) % 7)
    if (exp - today_ist).days < 5:
        am = dt.date(nm.year + 1, 1, 1) if nm.month == 12 else dt.date(nm.year, nm.month + 1, 1)
        return am.strftime("%b").upper() if am != nm else nm.strftime("%b").upper()
    return today_ist.strftime("%b").upper()

def get_strike_step(p):
    return 2.5 if p < 100 else 5 if p < 250 else 10 if p < 500 else 20 if p < 1000 else 50 if p < 2500 else 100 if p < 5000 else 200

def round_atm_strike(p):
    s = get_strike_step(p)
    v = round(p / s) * s
    return int(v) if s >= 5 else v

def fetch_fyers_option_details(sym, side, spot_price, today_ist):
    tok, err = get_fyers_token()
    if not tok:
        return None, err
    try:
        from fyers_apiv3 import fyersModel
        fyers = fyersModel.FyersModel(client_id=FYERS_APP_ID, is_async=False, token=tok, log_path="")
        fyers_sym = f"NSE:{sym}-EQ"
        base_resp = fyers.optionchain(data={"symbol": fyers_sym, "strikecount": 3, "timestamp": "", "greeks": "1"})
        if not isinstance(base_resp, dict) or base_resp.get("s") != "ok":
            return None, f"FYERS error: {base_resp.get('message', 'chain fail')}"
        data = base_resp.get("data", {})
        expiries = data.get("expiryData", [])
        chosen_exp, chosen_ts = "", ""
        for e in expiries:
            try:
                ed = dt.datetime.strptime(e.get("date", ""), "%d-%m-%Y").date()
                if (ed - today_ist).days >= 5:
                    chosen_exp, chosen_ts = e.get("date", ""), str(e.get("expiry", ""))
                    break
            except Exception:
                continue
        if chosen_ts and expiries and chosen_ts != str(expiries[0].get("expiry", "")):
            r2 = fyers.optionchain(data={"symbol": fyers_sym, "strikecount": 3, "timestamp": chosen_ts, "greeks": "1"})
            if isinstance(r2, dict) and r2.get("s") == "ok":
                data = r2.get("data", data)
        elif expiries and not chosen_exp:
            chosen_exp = expiries[0].get("date", "")
        chain = data.get("optionsChain", [])
        live_spot = next((float(r["ltp"]) for r in chain if r.get("strike_price") == -1 and r.get("ltp")), spot_price)
        opts = sorted([r for r in chain if r.get("option_type") == side and r.get("strike_price", -1) > 0], key=lambda r: float(r["strike_price"]))
        if not opts:
            return None, "No option strikes returned"
        atm = min(opts, key=lambda r: abs(float(r["strike_price"]) - live_spot))
        idx = opts.index(atm)
        itm = opts[idx - 1] if (side == "CE" and idx > 0) else (opts[idx + 1] if (side == "PE" and idx < len(opts) - 1) else None)
        def fmt(r):
            if not r: return None
            ltp, bid, ask = float(r.get("ltp") or 0), float(r.get("bid") or 0), float(r.get("ask") or 0)
            g = r.get("greeks") or {}
            delta = float(g.get("delta") or (0.50 if r is atm else 0.65))
            return {
                "symbol": r.get("symbol", ""), "ltp": ltp, "bid": bid, "ask": ask,
                "spread": (ask - bid) if (ask > 0 and bid > 0) else 0.0,
                "oi": int(r.get("oi") or 0), "delta": delta, "iv": float(g.get("iv") or 0),
                "opt_sl": max(0.05, ltp - abs(delta) * live_spot * SL_PCT) if ltp > 0 else 0,
                "opt_tgt": (ltp + abs(delta) * live_spot * TGT_PCT) if ltp > 0 else 0,
            }
        return {"expiry": chosen_exp, "atm": fmt(atm), "itm": fmt(itm)}, ""
    except Exception as e:
        return None, f"FYERS error: {str(e)[:80]}"
def scan_symbol(sym, today_ist, ndir):
    try:
        df = yf.download(f"{sym}.NS", period="25d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 30:
            return None, False
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        df["Date"], df["HM"] = df.index.date, df.index.strftime("%H:%M")

        prev_daily = df[df["Date"] < today_ist].groupby("Date").agg(dh=("High", "max"), dl=("Low", "min"))
        if len(prev_daily) < 6:
            return None, True
        drng = prev_daily["dh"] - prev_daily["dl"]
        if not (float(drng.iloc[-1]) < float(drng.iloc[-6:-1].mean())):
            return None, True

        tdf = df[df["Date"] == today_ist]
        if len(tdf) < 2:
            return None, True
        now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
        done = tdf[tdf.index <= (now_ist - dt.timedelta(minutes=15))]
        if len(done) < 2:
            return None, True
        bar, prior_today = done.iloc[-1], done.iloc[:-1]
        hm = bar["HM"]
        if hm < "09:15" or hm > "11:15":
            return None, True
        op, hi, lo, cl, vol = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"]), float(bar["Volume"])
        rng = hi - lo
        if op <= 0 or rng <= 0 or (rng / op) < MIN_RANGE_PCT or (abs(cl - op) / rng) < MIN_BODY_PCT:
            return None, True
        prior = df[(df["Date"] < today_ist) & (df["HM"] == hm)].tail(10)
        if len(prior) < 3 or prior["Volume"].mean() <= 0:
            return None, True
        rvol = vol / float(prior["Volume"].mean())
        if rvol < MIN_RVOL:
            return None, True
        side = "CE" if cl > op else "PE"
        nd = ndir.get(hm, 0)
        if nd != 0 and ((side == "CE" and nd != 1) or (side == "PE" and nd != -1)):
            return None, True
        if not ((cl > float(prior_today["High"].max())) if side == "CE" else (cl < float(prior_today["Low"].min()))):
            return None, True
        return {
            "sym": sym, "side": side, "hm": hm, "entry": cl,
            "sl": cl * (1 - SL_PCT) if side == "CE" else cl * (1 + SL_PCT),
            "tgt": cl * (1 + TGT_PCT) if side == "CE" else cl * (1 - TGT_PCT),
            "rng_pct": (rng / op) * 100, "body_pct": (abs(cl - op) / rng) * 100,
            "rvol": rvol, "nifty": "UP" if nd == 1 else ("DN" if nd == -1 else "?"),
        }, True
    except Exception:
        return None, False

def main():
    now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
    today_ist = now_ist.date()
    exp_lbl = get_expiry_label(today_ist)
    ndir = get_nifty_dir_today(today_ist)
    matches, ok_cnt = [], 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for f in as_completed([ex.submit(scan_symbol, s, today_ist, ndir) for s in FO_SYMBOLS]):
            res, ok = f.result()
            ok_cnt += int(ok)
            if res: matches.append(res)
    failed = len(FO_SYMBOLS) - ok_cnt
    ts = now_ist.strftime("%d %b %Y, %H:%M IST")
    if not matches:
        send_telegram(f"Mohit v8.2+NIFTY Breakout ({ts})\nNo Top-1 NR + NIFTY-Aligned match\nNext scan in 15 min | Scanned: {ok_cnt}/{len(FO_SYMBOLS)} OK ({failed} failed)")
        return
    matches.sort(key=lambda x: x["rvol"], reverse=True)
    top = matches[0]
    fd, ferr = fetch_fyers_option_details(top["sym"], top["side"], top["entry"], today_ist)
    if fd and fd.get("atm"):
        a, itm = fd["atm"], fd.get("itm")
        opt_txt = f"ATM: {a['symbol']} (Exp {fd.get('expiry') or exp_lbl})\n  LTP: ₹{a['ltp']:.2f} | Bid/Ask: ₹{a['bid']:.2f}/₹{a['ask']:.2f} (Spr ₹{a['spread']:.2f})\n  OI: {a['oi']:,} | Delta: {a['delta']:.2f} | IV: {a['iv']:.1f}%\n  Est Opt SL: ₹{a['opt_sl']:.2f} | Est Opt TGT: ₹{a['opt_tgt']:.2f}"
        if itm:
            opt_txt += f"\nAlt 1-ITM: {itm['symbol']}\n  LTP: ₹{itm['ltp']:.2f} | OI: {itm['oi']:,} | Delta: {itm['delta']:.2f}\n  Est Opt SL: ₹{itm['opt_sl']:.2f} | Est Opt TGT: ₹{itm['opt_tgt']:.2f}"
    else:
        st, sk = get_strike_step(top["entry"]), round_atm_strike(top["entry"])
        ir = (sk - st) if top["side"] == "CE" else (sk + st)
        opt_txt = f"Option (ATM): {top['sym']} {exp_lbl} {sk} {top['side']}\nAlt (1-ITM):  {top['sym']} {exp_lbl} {int(ir) if st >= 5 else ir} {top['side']}\nFYERS Note:   {ferr} (live LTP app me check karein)"
    send_telegram(
        f"Mohit v8.2+NIFTY | TOP-1 ALERT\n{ts} (Bar: {top['hm']})\n------------------------\n"
        f"{opt_txt}\n------------------------\n"
        f"Spot Entry: ₹{top['entry']:.2f} | SL: ₹{top['sl']:.2f} (-1%) | TGT: ₹{top['tgt']:.2f} (+3%)\n"
        f"RR: Strict 1:3 | Hard Exit: 3:15 PM IST\n"
        f"Strength: Range {top['rng_pct']:.2f}% | Body {top['body_pct']:.0f}% | RVol {top['rvol']:.2f}x | NR: YES | NIFTY: {top['nifty']}\n"
        f"Matches: {len(matches)} (ONLY Top-1) | Scanned: {ok_cnt}/{len(FO_SYMBOLS)} OK ({failed} failed)"
    )

if __name__ == "__main__":
    main()
