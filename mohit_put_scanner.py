import os, time, warnings, datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote
import pandas as pd, requests, yfinance as yf

warnings.filterwarnings("ignore")

# ---- CONFIG (v8.3+NIFTY NR + ADR>=2.5% + 1:2 RR + Free NSE Option Chain) ----
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
FYERS_APP_ID = os.environ.get("FYERS_APP_ID", "").strip()
FYERS_ACCESS_TOKEN = os.environ.get("FYERS_ACCESS_TOKEN", "").strip()

MAX_WORKERS = 12
MIN_RANGE_PCT = 0.007
MIN_BODY_PCT = 0.60
MIN_RVOL = 3.0
SL_PCT = 0.010
TGT_PCT = 0.020          # Strict 1:2 RR (v8.3+NIFTY 60D: PURE +19R, +28.97R, PF 3.19, MaxL 2)
MIN_ADR_PCT = 2.5        # Min 10-day avg daily range % (filters slow stocks)
MIN_DTE = 10             # Auto-roll to next month when < 10 days to expiry (low theta)
OPT_SL_BUF = 1.15        # 1.15x breathing buffer on Option SL vs Spot 1%
MIN_OPT_OI = 50          # Minimum OI for tradeable liquidity (else auto-SKIP)
MAX_SPREAD_PCT = 5.0     # Max Bid-Ask spread % before auto-SKIP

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

def get_expiry_label(today_ist):
    y, m = today_ist.year, today_ist.month
    nm = dt.date(y + 1, 1, 1) if m == 12 else dt.date(y, m + 1, 1)
    ld = nm - dt.timedelta(days=1)
    exp = ld - dt.timedelta(days=(ld.weekday() - 1) % 7)
    if (exp - today_ist).days < MIN_DTE:
        am = dt.date(nm.year + 1, 1, 1) if nm.month == 12 else dt.date(nm.year, nm.month + 1, 1)
        return am.strftime("%b").upper() if am != nm else nm.strftime("%b").upper()
    return today_ist.strftime("%b").upper()

def get_strike_step(p):
    return 2.5 if p < 100 else 5 if p < 250 else 10 if p < 500 else 20 if p < 1000 else 50 if p < 2500 else 100 if p < 5000 else 200

def round_atm_strike(p):
    s = get_strike_step(p)
    v = round(p / s) * s
    return int(v) if s >= 5 else v

def _parse_nse_date(s):
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except Exception:
            continue
    return None
def fetch_nse_option_details(sym, side, spot_price, today_ist):
    hdr = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/option-chain",
    }
    sess = requests.Session()
    sess.headers.update(hdr)
    sym_q = quote(sym, safe="")
    try:
        sess.get("https://www.nseindia.com", timeout=10)
        time.sleep(0.4)
        rows, chosen_exp, live_spot = [], "", spot_price
        err_msg = ""

        # 1) Try newer NSE NextApi endpoint
        dd = sess.get(f"https://www.nseindia.com/api/NextApi/apiClient/GetQuoteApi?functionName=getOptionChainDropdown&symbol={sym_q}", timeout=12)
        if dd.status_code == 200:
            exps = dd.json().get("expiryDates", [])
            for e in exps:
                ed = _parse_nse_date(e)
                if ed and (ed - today_ist).days >= MIN_DTE:
                    chosen_exp = e
                    break
            if not chosen_exp and exps:
                chosen_exp = exps[0]
            if chosen_exp:
                oc = sess.get(f"https://www.nseindia.com/api/NextApi/apiClient/GetQuoteApi?functionName=getOptionChainData&symbol={sym_q}&params=expiryDate={quote(chosen_exp, safe='')}", timeout=12)
                if oc.status_code == 200:
                    j = oc.json()
                    recs = j.get("records") or j
                    rows = recs.get("data", [])
                    live_spot = float(recs.get("underlyingValue") or spot_price)
                else:
                    err_msg = f"NextApi OC HTTP {oc.status_code}"
        else:
            err_msg = f"NextApi DD HTTP {dd.status_code}"

        # 2) Fallback to classic option-chain-equities endpoint
        if not rows:
            oc2 = sess.get(f"https://www.nseindia.com/api/option-chain-equities?symbol={sym_q}", timeout=12)
            if oc2.status_code == 200:
                recs = oc2.json().get("records", {})
                exps = recs.get("expiryDates", [])
                for e in exps:
                    ed = _parse_nse_date(e)
                    if ed and (ed - today_ist).days >= MIN_DTE:
                        chosen_exp = e
                        break
                if not chosen_exp and exps:
                    chosen_exp = exps[0]
                all_rows = recs.get("data", [])
                rows = [r for r in all_rows if r.get("expiryDate") == chosen_exp] if chosen_exp else all_rows
                live_spot = float(recs.get("underlyingValue") or spot_price)
            elif not err_msg:
                err_msg = f"NSE HTTP {oc2.status_code}"
            else:
                err_msg = f"{err_msg} | Legacy HTTP {oc2.status_code}"

        opts = sorted([r for r in rows if side in r and r.get("strikePrice")], key=lambda r: float(r["strikePrice"]))
        if not opts:
            return None, err_msg or "NSE empty chain"
        atm = min(opts, key=lambda r: abs(float(r["strikePrice"]) - live_spot))
        idx = opts.index(atm)
        itm = opts[idx - 1] if (side == "CE" and idx > 0) else (opts[idx + 1] if (side == "PE" and idx < len(opts) - 1) else None)

        def fmt(r, is_atm):
            if not r: return None
            d = r.get(side, {})
            sk = float(r["strikePrice"])
            sk_s = str(int(sk)) if sk.is_integer() else str(sk)
            ltp = float(d.get("lastPrice") or 0)
            bid = float(d.get("bidprice") or d.get("buyPrice1") or 0)
            ask = float(d.get("askPrice") or d.get("sellPrice1") or 0)
            oi = int(d.get("openInterest") or 0)
            coi = int(d.get("changeinOpenInterest") or 0)
            iv = float(d.get("impliedVolatility") or 0)
            delta = 0.50 if is_atm else 0.65
            return {
                "symbol": f"{sym} {chosen_exp} {sk_s} {side}",
                "ltp": ltp, "bid": bid, "ask": ask,
                "spread": (ask - bid) if (ask > 0 and bid > 0) else 0.0,
                "oi": oi, "coi": coi, "iv": iv, "delta": delta,
                "opt_sl": max(0.05, ltp - delta * live_spot * SL_PCT * OPT_SL_BUF) if ltp > 0 else 0,
                "opt_tgt": (ltp + delta * live_spot * TGT_PCT) if ltp > 0 else 0,
            }
        return {"src": "NSE", "expiry": chosen_exp, "atm": fmt(atm, True), "itm": fmt(itm, False)}, ""
    except Exception as e:
        return None, f"NSE err: {str(e)[:60]}"

def fetch_fyers_token_only(sym, side, spot_price, today_ist):
    if not (FYERS_ACCESS_TOKEN and FYERS_APP_ID):
        return None, ""
    try:
        from fyers_apiv3 import fyersModel
        fyers = fyersModel.FyersModel(client_id=FYERS_APP_ID, is_async=False, token=FYERS_ACCESS_TOKEN, log_path="")
        fyers_sym = f"NSE:{sym}-EQ"
        base_resp = fyers.optionchain(data={"symbol": fyers_sym, "strikecount": 3, "timestamp": "", "greeks": "1"})
        if not isinstance(base_resp, dict) or base_resp.get("s") != "ok":
            return None, ""
        data = base_resp.get("data", {})
        expiries = data.get("expiryData", [])
        chosen_exp, chosen_ts = "", ""
        for e in expiries:
            ed = _parse_nse_date(e.get("date", ""))
            if ed and (ed - today_ist).days >= MIN_DTE:
                chosen_exp, chosen_ts = e.get("date", ""), str(e.get("expiry", ""))
                break
        if chosen_ts and expiries and chosen_ts != str(expiries[0].get("expiry", "")):
            r2 = fyers.optionchain(data={"symbol": fyers_sym, "strikecount": 3, "timestamp": chosen_ts, "greeks": "1"})
            if isinstance(r2, dict) and r2.get("s") == "ok":
                data = r2.get("data", data)
        chain = data.get("optionsChain", [])
        live_spot = next((float(r["ltp"]) for r in chain if r.get("strike_price") == -1 and r.get("ltp")), spot_price)
        opts = sorted([r for r in chain if r.get("option_type") == side and r.get("strike_price", -1) > 0], key=lambda r: float(r["strike_price"]))
        if not opts:
            return None, ""
        atm = min(opts, key=lambda r: abs(float(r["strike_price"]) - live_spot))
        idx = opts.index(atm)
        itm = opts[idx - 1] if (side == "CE" and idx > 0) else (opts[idx + 1] if (side == "PE" and idx < len(opts) - 1) else None)
        def fmt(r):
            if not r: return None
            ltp, bid, ask = float(r.get("ltp") or 0), float(r.get("bid") or 0), float(r.get("ask") or 0)
            g = r.get("greeks") or {}
            delta = abs(float(g.get("delta") or (0.50 if r is atm else 0.65)))
            return {
                "symbol": r.get("symbol", ""), "ltp": ltp, "bid": bid, "ask": ask,
                "spread": (ask - bid) if (ask > 0 and bid > 0) else 0.0,
                "oi": int(r.get("oi") or 0), "coi": int(r.get("oich") or 0),
                "iv": float(g.get("iv") or 0), "delta": delta,
                "opt_sl": max(0.05, ltp - delta * live_spot * SL_PCT * OPT_SL_BUF) if ltp > 0 else 0,
                "opt_tgt": (ltp + delta * live_spot * TGT_PCT) if ltp > 0 else 0,
            }
        return {"src": "FYERS", "expiry": chosen_exp, "atm": fmt(atm), "itm": fmt(itm)}, ""
    except Exception:
        return None, ""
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

        prev_daily = df[df["Date"] < today_ist].groupby("Date").agg(dh=("High", "max"), dl=("Low", "min"), dc=("Close", "last"))
        if len(prev_daily) < 6:
            return None, True
        drng = prev_daily["dh"] - prev_daily["dl"]
        if not (float(drng.iloc[-1]) < float(drng.iloc[-6:-1].mean())):
            return None, True
        adr10 = float(((drng / prev_daily["dc"]) * 100.0).tail(10).mean())
        if adr10 < MIN_ADR_PCT:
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
            "rvol": rvol, "adr": adr10, "nifty": "UP" if nd == 1 else ("DN" if nd == -1 else "?"),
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
        send_telegram(f"Mohit v8.3+NIFTY Breakout ({ts})\nNo Top-1 NR + ADR>=2.5% + NIFTY match\nNext scan in 15 min | Scanned: {ok_cnt}/{len(FO_SYMBOLS)} OK ({failed} failed)")
        return
    matches.sort(key=lambda x: x["rvol"], reverse=True)
    top = matches[0]
    fd, ferr = fetch_fyers_token_only(top["sym"], top["side"], top["entry"], today_ist)
    if not fd:
        fd, ferr = fetch_nse_option_details(top["sym"], top["side"], top["entry"], today_ist)
    if fd and fd.get("atm"):
        def _liq_issues(o):
            if not o:
                return ["Missing strike"]
            issues = []
            if o["ltp"] <= 0:
                issues.append("No live LTP (₹0.00)")
            if o["oi"] < MIN_OPT_OI:
                issues.append(f"Low OI ({o['oi']:,} < {MIN_OPT_OI})")
            ref_p = o["ltp"] if o["ltp"] > 0 else ((o["bid"] + o["ask"]) / 2 if (o["bid"] > 0 and o["ask"] > 0) else 0.0)
            if ref_p > 0 and o["spread"] > 0:
                sp = o["spread"] / ref_p * 100
                if sp > MAX_SPREAD_PCT:
                    issues.append(f"Wide spread ({sp:.1f}% > {MAX_SPREAD_PCT:.0f}%)")
            return issues

        a, itm = fd["atm"], fd.get("itm")
        a_bad = _liq_issues(a)
        i_bad = _liq_issues(itm)
        a_ok, i_ok = (len(a_bad) == 0), (bool(itm) and len(i_bad) == 0)

        if not a_ok and not i_ok:
            hdr_txt = (
                f"SKIP — ILLIQUID / NO LTP (TRADE MAT LO!)\n"
                f"  Strike: {a['symbol']} [{fd['src']}]\n"
                f"  ATM Reason: {', '.join(a_bad)}\n"
                f"  1-ITM Reason: {', '.join(i_bad)}"
            )
        else:
            if a_ok and i_ok:
                atm_spr_pct = (a["spread"] / a["ltp"] * 100) if (a["ltp"] > 0 and a["spread"] > 0) else 0.0
                use_itm = (
                    (atm_spr_pct > 2.5 and itm["oi"] >= a["oi"]) or
                    (itm["oi"] > a["oi"] * 1.25)
                )
                pick, pick_lbl = (itm, "1-ITM") if use_itm else (a, "ATM")
                reason = "better OI / tight spread" if use_itm else "default liquid ATM"
            elif i_ok:
                pick, pick_lbl, reason = itm, "1-ITM", "ATM illiquid — switched to liquid 1-ITM"
            else:
                pick, pick_lbl, reason = a, "ATM", "default liquid ATM"
            max_buy = pick["ltp"] * 1.15
            hdr_txt = (
                f"PICK ({pick_lbl}): {pick['symbol']} [{fd['src']}]\n"
                f"  Why: {reason} | Limit | 1 Lot | Only 1st alert/day\n"
                f"  Max Buy: ₹{max_buy:.2f} (upar ho to SKIP — No Chase!)\n"
                f"  OPT EXIT (1.15x buf): SL ₹{pick['opt_sl']:.2f} / TGT ₹{pick['opt_tgt']:.2f} | 3:15 PM"
            )

        opt_txt = (
            f"{hdr_txt}\n"
            f"------------------------\n"
            f"ATM: {a['symbol']}\n"
            f"  LTP: ₹{a['ltp']:.2f} | Bid/Ask: ₹{a['bid']:.2f}/₹{a['ask']:.2f} (Spr ₹{a['spread']:.2f})\n"
            f"  OI: {a['oi']:,} (Chg {a['coi']:+,}) | IV: {a['iv']:.1f}% | ~Δ {a['delta']:.2f}\n"
            f"  Est Opt SL: ₹{a['opt_sl']:.2f} | Est Opt TGT: ₹{a['opt_tgt']:.2f}"
        )
        if itm:
            opt_txt += (
                f"\nAlt 1-ITM: {itm['symbol']}\n"
                f"  LTP: ₹{itm['ltp']:.2f} | OI: {itm['oi']:,} (Chg {itm['coi']:+,}) | IV: {itm['iv']:.1f}%\n"
                f"  Est Opt SL: ₹{itm['opt_sl']:.2f} | Est Opt TGT: ₹{itm['opt_tgt']:.2f}"
            )
    else:
        st, sk = get_strike_step(top["entry"]), round_atm_strike(top["entry"])
        ir = (sk - st) if top["side"] == "CE" else (sk + st)
        ir_s = int(ir) if st >= 5 else ir
        opt_txt = (
            f"Option (ATM): {top['sym']} {exp_lbl} {sk} {top['side']}\n"
            f"Alt (1-ITM):  {top['sym']} {exp_lbl} {ir_s} {top['side']}\n"
            f"Chain Note:   {ferr}"
        )
    send_telegram(
        f"Mohit v8.3+NIFTY | TOP-1 ALERT\n{ts} (Bar: {top['hm']})\n------------------------\n"
        f"{opt_txt}\n------------------------\n"
        f"Spot Entry: ₹{top['entry']:.2f} | SL: ₹{top['sl']:.2f} (-1%) | TGT: ₹{top['tgt']:.2f} (+2%)\n"
        f"RR: Strict 1:2 | Hard Exit: 3:15 PM IST\n"
        f"Strength: Range {top['rng_pct']:.2f}% | Body {top['body_pct']:.0f}% | RVol {top['rvol']:.2f}x | ADR: {top['adr']:.1f}% | NR: YES | NIFTY: {top['nifty']}\n"
        f"Matches: {len(matches)} (ONLY Top-1) | Scanned: {ok_cnt}/{len(FO_SYMBOLS)} OK ({failed} failed)"
    )

if __name__ == "__main__":
    main()
