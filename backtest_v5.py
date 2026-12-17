from datetime import timedelta, timezone
import os
import pandas as pd
import requests
import yfinance as yf

# Full liquid NSE F&O universe (226 symbols)
FNO_SYMBOLS = sorted(set([
    "ABB", "ABCAPITAL", "ABFRL", "ACC", "ADANIENSOL", "ADANIENT", "ADANIGREEN", "ADANIPORTS",
    "ALKEM", "AMBER", "AMBUJACEM", "ANGELONE", "APLAPOLLO", "APOLLOHOSP", "ASHOKLEY", "ASIANPAINT",
    "ASTRAL", "ATUL", "AUBANK", "AUROPHARMA", "AXISBANK", "BAJAJ-AUTO", "BAJAJFINSV", "BAJFINANCE",
    "BANDHANBNK", "BANKBARODA", "BDL", "BEL", "BERGEPAINT", "BHARATFORG", "BHARTIARTL", "BHEL",
    "BIOCON", "BLUESTARCO", "BOSCHLTD", "BPCL", "BRITANNIA", "BSE", "CAMS", "CANBK",
    "CDSL", "CESC", "CGPOWER", "CHAMBLFERT", "CHOLAFIN", "CIPLA", "COALINDIA", "COCHINSHIP",
    "COFORGE", "COLPAL", "CONCOR", "COROMANDEL", "CROMPTON", "CUMMINSIND", "CYIENT", "DABUR",
    "DALBHARAT", "DEEPAKNTR", "DELHIVERY", "DEVYANI", "DIVISLAB", "DIXON", "DLF", "DMART",
    "DRREDDY", "EICHERMOT", "ESCORTS", "ETERNAL", "EXIDEIND", "FEDERALBNK", "FORTIS", "GAIL",
    "GLENMARK", "GMRAIRPORT", "GODREJCP", "GODREJPROP", "GRANULES", "GRASIM", "GRSE", "GUJGASLTD",
    "HAL", "HAVELLS", "HCLTECH", "HDFCAMC", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO", "HINDALCO",
    "HINDPETRO", "HINDUNILVR", "HINDZINC", "HUDCO", "HYUNDAI", "ICICIBANK", "ICICIGI", "ICICIPRULI",
    "IDFCFIRSTB", "IEX", "IGL", "INDHOTEL", "INDIANB", "INDIGO", "INDUSINDBK", "INDUSTOWER",
    "INFY", "INOXWIND", "IOC", "IRCTC", "IREDA", "IRFC", "ITC", "JINDALSTEL",
    "JIOFIN", "JKCEMENT", "JSWENERGY", "JSWSTEEL", "JUBLFOOD", "KALYANKJIL", "KAYNES", "KEI",
    "KFINTECH", "KOTAKBANK", "KPITTECH", "LALPATHLAB", "LAURUSLABS", "LICHSGFIN", "LICI", "LODHA",
    "LT", "LTF", "LTTS", "LUPIN", "M&M", "M&MFIN", "MANAPPURAM", "MANKIND",
    "MARICO", "MARUTI", "MAXHEALTH", "MAZDOCK", "MCX", "MFSL", "MGL", "MOTHERSON",
    "MPHASIS", "MUTHOOTFIN", "NATIONALUM", "NAUKRI", "NAVINFLUOR", "NBCC", "NCC", "NESTLEIND",
    "NHPC", "NMDC", "NTPC", "NYKAA", "OBEROIRLTY", "OFSS", "OIL", "ONGC",
    "PAGEIND", "PATANJALI", "PAYTM", "PERSISTENT", "PETRONET", "PFC", "PGEL", "PHOENIXLTD",
    "PIDILITIND", "PIIND", "PNB", "PNBHOUSING", "POLICYBZR", "POLYCAB", "POWERGRID", "PREMIERENE",
    "PRESTIGE", "RADICO", "RBLBANK", "RECLTD", "RELIANCE", "RVNL", "SAIL", "SBICARD",
    "SBILIFE", "SBIN", "SHREECEM", "SHRIRAMFIN", "SIEMENS", "SJVN", "SOLARINDS", "SONACOMS",
    "SRF", "SUNPHARMA", "SUPREMEIND", "SUZLON", "SWIGGY", "SYNGENE", "TATACHEM", "TATACOMM",
    "TATACONSUM", "TATAELXSI", "TATAPOWER", "TATASTEEL", "TCS", "TECHM", "THERMAX", "TIINDIA",
    "TITAN", "TORNTPHARM", "TORNTPOWER", "TRENT", "TVSMOTOR", "UBL", "ULTRACEMCO", "UNIONBANK",
    "UNITDSPR", "UNOMINDA", "UPL", "VBL", "VEDL", "VOLTAS", "WAAREEENER", "WIPRO",
    "YESBANK", "ZYDUSLIFE",
]))

IST = timezone(timedelta(hours=5, minutes=30))


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def to_ist_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)
    return df


def sim_trap(side: str, entry: float, sl: float, risk: float, day_bars: pd.DataFrame) -> tuple[float, float, float, str]:
    t15 = entry + 1.5 * risk if side == "CE" else entry - 1.5 * risk
    t25 = entry + 2.5 * risk if side == "CE" else entry - 2.5 * risk
    follow = day_bars.iloc[1:]
    follow = follow[(follow.index.hour < 15) | ((follow.index.hour == 15) & (follow.index.minute <= 0))]
    if follow.empty:
        return 0.0, 0.0, 0.0, "SKIP"

    d15 = d25 = dtr = False
    r15 = r25 = rtr = 0.0
    be_active = False

    for _, row in follow.iterrows():
        hi, lo = float(row["High"]), float(row["Low"])
        sl_hit = (lo <= sl) if side == "CE" else (hi >= sl)
        be_hit = (lo <= entry) if side == "CE" else (hi >= entry)
        t15_hit = (hi >= t15) if side == "CE" else (lo <= t15)
        t25_hit = (hi >= t25) if side == "CE" else (lo <= t25)

        if not d15:
            if sl_hit:
                r15, d15 = -1.0, True
            elif t15_hit:
                r15, d15 = 1.5, True

        if not d25:
            if sl_hit:
                r25, d25 = -1.0, True
            elif t25_hit:
                r25, d25 = 2.5, True

        if not dtr:
            if not be_active:
                if sl_hit:
                    rtr, dtr = -1.0, True
                elif t25_hit:
                    rtr, dtr = 2.5, True
                elif t15_hit:
                    be_active = True
            else:
                if be_hit:
                    rtr, dtr = 0.0, True
                elif t25_hit:
                    rtr, dtr = 2.5, True

        if d15 and d25 and dtr:
            break

    last_close = float(follow.iloc[-1]["Close"])
    eod_r = ((last_close - entry) / risk) if side == "CE" else ((entry - last_close) / risk)
    if not d15:
        r15 = round(eod_r, 2)
    if not d25:
        r25 = round(eod_r, 2)
    if not dtr:
        rtr = round(eod_r, 2)
    return r15, r25, rtr, "OK"


def max_losing_streak(r_values: list[float]) -> int:
    best = cur = 0
    for r in r_values:
        if r < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def summarize(picks: list[dict], key: str = "r25") -> dict:
    n = len(picks)
    if n == 0:
        return {"n": 0, "wr": 0.0, "net": 0.0, "avg": 0.0, "pf": 0.0, "streak": 0}
    vals = [t[key] for t in picks]
    wins = sum(1 for r in vals if r > 0)
    gw = sum(r for r in vals if r > 0)
    gl = abs(sum(r for r in vals if r < 0))
    return {
        "n": n,
        "wr": round((wins / n) * 100, 1),
        "net": round(sum(vals), 2),
        "avg": round(sum(vals) / n, 2),
        "pf": round(gw / gl, 2) if gl > 0 else 99.0,
        "streak": max_losing_streak(vals),
    }


def pick_top1(all_by_date: dict, predicate) -> list[dict]:
    picks = []
    for d in sorted(all_by_date.keys()):
        cands = [t for t in all_by_date[d] if predicate(t)]
        if not cands:
            continue
        cands.sort(key=lambda x: (x["score"], -x["risk_pct"]), reverse=True)
        picks.append(cands[0])
    return picks


def send_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print(message)
        return
    url = "https://" + f"api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}, timeout=20)
    resp.raise_for_status()


def main() -> None:
    by_date: dict = {}
    all_dates = set()
    ok_cnt = err_cnt = 0

    for sym in FNO_SYMBOLS:
        ticker = f"{sym}.NS"
        try:
            ddf = normalize_df(yf.download(ticker, period="3mo", interval="1d", progress=False, auto_adjust=True))
            idf = normalize_df(yf.download(ticker, period="60d", interval="15m", progress=False, auto_adjust=True))
            if ddf.empty or idf.empty:
                err_cnt += 1
                continue

            daily_dates = [d.date() for d in ddf.index]
            prev_hl = {}
            for i in range(1, len(daily_dates)):
                prev_hl[daily_dates[i]] = (float(ddf.iloc[i - 1]["High"]), float(ddf.iloc[i - 1]["Low"]))

            idf = to_ist_index(idf)
            fb_vols = []

            for d, grp in idf.groupby(idf.index.date):
                if len(grp) < 3:
                    continue
                fb = grp.iloc[0]
                if fb.name.hour != 9 or fb.name.minute != 15:
                    continue
                o, h, l, c, v = float(fb["Open"]), float(fb["High"]), float(fb["Low"]), float(fb["Close"]), float(fb["Volume"])
                br = h - l
                if br <= 0 or c <= 0:
                    continue
                avg_fb_vol = (sum(fb_vols[-10:]) / len(fb_vols[-10:])) if len(fb_vols) >= 5 else 0.0
                rvol = (v / avg_fb_vol) if avg_fb_vol > 0 else 0.0
                fb_vols.append(v)

                if d not in prev_hl:
                    continue
                prev_h, prev_l = prev_hl[d]
                all_dates.add(d)

                body_pct = (abs(c - o) / br) * 100.0
                side = None
                wick_pct = 0.0
                sl = 0.0
                risk = 0.0

                if h > prev_h and c < prev_h and c < o:
                    side = "PE"
                    wick_pct = ((h - max(o, c)) / br) * 100.0
                    sl = h
                    risk = h - c
                elif l < prev_l and c > prev_l and c > o:
                    side = "CE"
                    wick_pct = ((min(o, c) - l) / br) * 100.0
                    sl = l
                    risk = c - l

                if not side:
                    continue
                rp = (risk / c) * 100.0
                if not (0.25 <= rp <= 2.50):
                    continue

                r15, r25, rtr, st = sim_trap(side, c, sl, risk, grp)
                if st == "SKIP":
                    continue

                sc = int(min(100, wick_pct + (rvol * 15) + body_pct * 0.3))
                by_date.setdefault(d, []).append({
                    "symbol": sym,
                    "side": side,
                    "wick_pct": round(wick_pct, 1),
                    "rvol": round(rvol, 2),
                    "risk_pct": round(rp, 2),
                    "score": sc,
                    "r15": r15,
                    "r25": r25,
                    "rtr": rtr,
                })

            ok_cnt += 1
        except Exception:
            err_cnt += 1

    if not all_dates:
        send_telegram(f"🧪 *Trap Tuning Lab* — No data ({ok_cnt}/{len(FNO_SYMBOLS)} OK)")
        return

    sd = min(all_dates).strftime("%d %b")
    ed = max(all_dates).strftime("%d %b %Y")

    tests = [
        ("Base (2.5R)", lambda t: True, "r25"),
        ("Base + BE Trail @1.5R", lambda t: True, "rtr"),
        ("CE-Only Trap (2.5R)", lambda t: t["side"] == "CE", "r25"),
        ("PE-Only Trap (2.5R)", lambda t: t["side"] == "PE", "r25"),
        ("Wick ≥ 35% (2.5R)", lambda t: t["wick_pct"] >= 35.0, "r25"),
        ("RVol ≥ 1.2x (2.5R)", lambda t: t["rvol"] >= 1.2, "r25"),
        ("Tight SL ≤ 1.5% (2.5R)", lambda t: t["risk_pct"] <= 1.5, "r25"),
        ("Combo: W≥30%+SL≤1.5%+RV≥1x", lambda t: t["wick_pct"] >= 30.0 and t["risk_pct"] <= 1.5 and t["rvol"] >= 1.0, "r25"),
        ("Combo + BE Trail @1.5R", lambda t: t["wick_pct"] >= 30.0 and t["risk_pct"] <= 1.5 and t["rvol"] >= 1.0, "rtr"),
    ]

    lines = [
        f"🧪 *PDH/PDL Sweep Trap Tuning ({sd} – {ed})*",
        f"🔎 *Scanned:* {ok_cnt}/{len(FNO_SYMBOLS)} OK | Top-1/day\n",
    ]
    for name, pred, key in tests:
        picks = pick_top1(by_date, pred)
        s = summarize(picks, key)
        lines.append(
            f"• *{name}*: {s['n']}T | WR *{s['wr']}%* | Net *{s['net']:+}R* | Avg {s['avg']:+}R | PF *{s['pf']}* | MaxL {s['streak']}"
        )

    lines.append("\n⚠️ _Spot-price backtest (no brokerage/slippage/theta). Same-bar SL+TGT counted as SL._")
    send_telegram("\n".join(lines))


if __name__ == "__main__":
    main()
    
