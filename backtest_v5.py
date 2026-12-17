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


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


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


def build_nifty_bias() -> dict:
    out = {}
    try:
        df = normalize_df(yf.download("^NSEI", period="60d", interval="15m", progress=False, auto_adjust=True))
        if df.empty:
            return out
        df = to_ist_index(df)
        prev_close = None
        for d, grp in df.groupby(df.index.date):
            fb = grp.iloc[0]
            if fb.name.hour == 9 and fb.name.minute == 15:
                o, c = float(fb["Open"]), float(fb["Close"])
                if prev_close is None:
                    out[d] = "BULL" if c > o else ("BEAR" if c < o else "NEUTRAL")
                elif c > o and c >= prev_close * 0.999:
                    out[d] = "BULL"
                elif c < o and c <= prev_close * 1.001:
                    out[d] = "BEAR"
                else:
                    out[d] = "NEUTRAL"
            prev_close = float(grp.iloc[-1]["Close"])
    except Exception:
        pass
    return out


def build_daily_stats(daily_df: pd.DataFrame) -> dict:
    out = {}
    if len(daily_df) < 35:
        return out
    df = daily_df.copy()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["RSI14"] = compute_rsi(df["Close"], 14)
    df["AVG_VOL20"] = df["Volume"].rolling(20).mean()
    df["HIGH10"] = df["High"].rolling(10).max()
    df["LOW10"] = df["Low"].rolling(10).min()
    dates = [d.date() for d in df.index]

    for i in range(25, len(df)):
        prev = df.iloc[i - 1]
        prev2 = df.iloc[i - 2]
        p_open, p_high, p_low, p_close = float(prev["Open"]), float(prev["High"]), float(prev["Low"]), float(prev["Close"])
        p_vol, p_ema20, p_rsi = float(prev["Volume"]), float(prev["EMA20"]), float(prev["RSI14"])
        p_avg_vol = float(prev["AVG_VOL20"])
        p_h10, p_l10 = float(prev["HIGH10"]), float(prev["LOW10"])
        p2_close = float(prev2["Close"])
        cr = p_high - p_low
        if p_l10 <= 0 or p_avg_vol <= 0 or p2_close <= 0 or cr <= 0:
            continue

        range_pct = ((p_h10 - p_l10) / p_l10) * 100.0
        pct_chg = ((p_close - p2_close) / p2_close) * 100.0
        vol_ratio = p_vol / p_avg_vol
        upper_wick_pct = ((p_high - max(p_open, p_close)) / cr) * 100.0
        clv = (p_close - p_low) / cr

        is_ce = (
            range_pct <= 11.5 and p_close > p_ema20 and 50.0 <= p_rsi <= 70.0
            and p_close > p_open and pct_chg >= 0.30 and clv >= 0.55 and vol_ratio >= 1.0
        )
        is_pe = (
            range_pct <= 11.5 and p_close > p_ema20 and 50.0 <= p_rsi <= 72.0 and (
                (p_close < p_open and pct_chg <= -0.30 and vol_ratio >= 1.0 and (clv <= 0.50 or upper_wick_pct >= 30.0))
                or (upper_wick_pct >= 40.0 and clv <= 0.45 and vol_ratio >= 1.2)
            )
        )

        daily_score = 0
        daily_score += 20 if range_pct <= 5.5 else (14 if range_pct <= 8.5 else 8)
        daily_score += 20 if vol_ratio >= 1.8 else (15 if vol_ratio >= 1.3 else 10)
        if is_ce:
            daily_score += 20 if (clv >= 0.70 and upper_wick_pct <= 25.0) else 14
        elif is_pe:
            daily_score += 20 if (clv <= 0.40 or upper_wick_pct >= 40.0) else 14

        out[dates[i]] = {
            "prev_high": p_high, "prev_low": p_low, "prev_close": p_close,
            "is_ce": is_ce, "is_pe": is_pe, "daily_score": daily_score,
            "range_pct": range_pct, "vol_ratio": vol_ratio,
        }
    return out


def sim_outcome(side: str, entry: float, sl: float, risk: float, day_bars: pd.DataFrame) -> tuple[float, float, str]:
    t1 = entry + 1.5 * risk if side == "CE" else entry - 1.5 * risk
    t2 = entry + 2.5 * risk if side == "CE" else entry - 2.5 * risk
    follow = day_bars.iloc[1:]
    follow = follow[(follow.index.hour < 15) | ((follow.index.hour == 15) & (follow.index.minute <= 0))]
    if follow.empty:
        return 0.0, 0.0, "SKIP"

    d15 = d25 = False
    r15 = r25 = 0.0
    o15 = "EOD"

    for _, row in follow.iterrows():
        hi, lo = float(row["High"]), float(row["Low"])
        sl_hit = (lo <= sl) if side == "CE" else (hi >= sl)
        t1_hit = (hi >= t1) if side == "CE" else (lo <= t1)
        t2_hit = (hi >= t2) if side == "CE" else (lo <= t2)

        if not d15:
            if sl_hit:
                o15, r15, d15 = "SL", -1.0, True
            elif t1_hit:
                o15, r15, d15 = "T1", 1.5, True
        if not d25:
            if sl_hit:
                r25, d25 = -1.0, True
            elif t2_hit:
                r25, d25 = 2.5, True
        if d15 and d25:
            break

    last_close = float(follow.iloc[-1]["Close"])
    eod_r = ((last_close - entry) / risk) if side == "CE" else ((entry - last_close) / risk)
    if not d15:
        r15 = round(eod_r, 2)
    if not d25:
        r25 = round(eod_r, 2)
    return r15, r25, o15


def max_losing_streak(r_values: list[float]) -> int:
    best = cur = 0
    for r in r_values:
        if r < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def summarize_strat(by_date: dict) -> dict:
    days = sorted(by_date.keys())
    if not days:
        return {"n": 0, "wr": 0.0, "r15": 0.0, "avg": 0.0, "pf": 0.0, "streak": 0, "r25": 0.0, "ce": 0, "pe": 0}
    picks = [sorted(by_date[d], key=lambda x: (x["score"], -x["risk_pct"]), reverse=True)[0] for d in days]
    n = len(picks)
    r15_vals = [t["r15"] for t in picks]
    r25_vals = [t["r25"] for t in picks]
    wins = sum(1 for r in r15_vals if r > 0)
    gw = sum(r for r in r15_vals if r > 0)
    gl = abs(sum(r for r in r15_vals if r < 0))
    return {
        "n": n,
        "wr": round((wins / n) * 100, 1),
        "r15": round(sum(r15_vals), 2),
        "avg": round(sum(r15_vals) / n, 2),
        "pf": round(gw / gl, 2) if gl > 0 else 99.0,
        "streak": max_losing_streak(r15_vals),
        "r25": round(sum(r25_vals), 2),
        "ce": sum(1 for t in picks if t["side"] == "CE"),
        "pe": sum(1 for t in picks if t["side"] == "PE"),
    }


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
    nifty_bias = build_nifty_bias()
    strats = {
        "S1_v5_PE": {},
        "S2_v5_NIFTY": {},
        "S3_PDH_PDL_Trap": {},
        "S4_ORB_RVol_NIFTY": {},
    }
    all_dates = set()
    ok_cnt = err_cnt = 0

    for sym in FNO_SYMBOLS:
        ticker = f"{sym}.NS"
        try:
            ddf = normalize_df(yf.download(ticker, period="6mo", interval="1d", progress=False, auto_adjust=True))
            idf = normalize_df(yf.download(ticker, period="60d", interval="15m", progress=False, auto_adjust=True))
            if ddf.empty or idf.empty or len(ddf) < 35:
                err_cnt += 1
                continue
            dstats = build_daily_stats(ddf)
            idf = to_ist_index(idf)

            first_bar_vols = []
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
                avg_fb_vol = (sum(first_bar_vols[-10:]) / len(first_bar_vols[-10:])) if len(first_bar_vols) >= 5 else 0.0
                rvol = (v / avg_fb_vol) if avg_fb_vol > 0 else 0.0
                first_bar_vols.append(v)

                if d not in dstats:
                    continue
                ds = dstats[d]
                all_dates.add(d)
                nb = nifty_bias.get(d, "NEUTRAL")
                prev_h, prev_l, prev_c = ds["prev_high"], ds["prev_low"], ds["prev_close"]
                ext_pct = ((c - prev_c) / prev_c) * 100.0
                body_pct = (abs(c - o) / br) * 100.0

                if ds["is_pe"] and c < prev_l and c < o and -2.5 <= ext_pct < 0.0:
                    risk = h - c
                    rp = (risk / c) * 100.0
                    if 0.30 <= rp <= 2.50:
                        m_sc = (20 if body_pct >= 65 else (14 if body_pct >= 45 else 8)) + (20 if 0.3 <= abs(ext_pct) <= 1.3 else (12 if abs(ext_pct) <= 2.0 else 6))
                        r15, r25, o15 = sim_outcome("PE", c, h, risk, grp)
                        if o15 != "SKIP":
                            rec = {"side": "PE", "score": ds["daily_score"] + m_sc, "risk_pct": rp, "r15": r15, "r25": r25}
                            strats["S1_v5_PE"].setdefault(d, []).append(rec)
                            if nb == "BEAR":
                                strats["S2_v5_NIFTY"].setdefault(d, []).append(rec)

                if ds["is_ce"] and c > prev_h and c > o and 0.0 < ext_pct <= 2.5 and nb == "BULL":
                    risk = c - l
                    rp = (risk / c) * 100.0
                    if 0.30 <= rp <= 2.50:
                        m_sc = (20 if body_pct >= 65 else (14 if body_pct >= 45 else 8)) + (20 if 0.3 <= abs(ext_pct) <= 1.3 else (12 if abs(ext_pct) <= 2.0 else 6))
                        r15, r25, o15 = sim_outcome("CE", c, l, risk, grp)
                        if o15 != "SKIP":
                            strats["S2_v5_NIFTY"].setdefault(d, []).append(
                                {"side": "CE", "score": ds["daily_score"] + m_sc, "risk_pct": rp, "r15": r15, "r25": r25}
                            )

                if h > prev_h and c < prev_h and c < o:
                    risk = h - c
                    rp = (risk / c) * 100.0
                    if 0.25 <= rp <= 2.50:
                        uw_pct = ((h - max(o, c)) / br) * 100.0
                        sc = int(min(100, uw_pct + (rvol * 15) + body_pct * 0.3))
                        r15, r25, o15 = sim_outcome("PE", c, h, risk, grp)
                        if o15 != "SKIP":
                            strats["S3_PDH_PDL_Trap"].setdefault(d, []).append(
                                {"side": "PE", "score": sc, "risk_pct": rp, "r15": r15, "r25": r25}
                            )
                elif l < prev_l and c > prev_l and c > o:
                    risk = c - l
                    rp = (risk / c) * 100.0
                    if 0.25 <= rp <= 2.50:
                        lw_pct = ((min(o, c) - l) / br) * 100.0
                        sc = int(min(100, lw_pct + (rvol * 15) + body_pct * 0.3))
                        r15, r25, o15 = sim_outcome("CE", c, l, risk, grp)
                        if o15 != "SKIP":
                            strats["S3_PDH_PDL_Trap"].setdefault(d, []).append(
                                {"side": "CE", "score": sc, "risk_pct": rp, "r15": r15, "r25": r25}
                            )

                if rvol >= 1.5 and body_pct >= 55.0:
                    if nb == "BULL" and c > o and c > prev_c and 0.2 <= ext_pct <= 2.5:
                        risk = c - l
                        rp = (risk / c) * 100.0
                        if 0.30 <= rp <= 2.50:
                            r15, r25, o15 = sim_outcome("CE", c, l, risk, grp)
                            if o15 != "SKIP":
                                strats["S4_ORB_RVol_NIFTY"].setdefault(d, []).append(
                                    {"side": "CE", "score": int(rvol * 25 + body_pct * 0.5), "risk_pct": rp, "r15": r15, "r25": r25}
                                )
                    elif nb == "BEAR" and c < o and c < prev_c and -2.5 <= ext_pct <= -0.2:
                        risk = h - c
                        rp = (risk / c) * 100.0
                        if 0.30 <= rp <= 2.50:
                            r15, r25, o15 = sim_outcome("PE", c, h, risk, grp)
                            if o15 != "SKIP":
                                strats["S4_ORB_RVol_NIFTY"].setdefault(d, []).append(
                                    {"side": "PE", "score": int(rvol * 25 + body_pct * 0.5), "risk_pct": rp, "r15": r15, "r25": r25}
                                )

            ok_cnt += 1
        except Exception:
            err_cnt += 1

    if not all_dates:
        send_telegram(f"⚔️ *4-Strategy Battle* — No data ({ok_cnt}/{len(FNO_SYMBOLS)} OK)")
        return

    sd = min(all_dates).strftime("%d %b")
    ed = max(all_dates).strftime("%d %b %Y")
    labels = {
        "S1_v5_PE": "1️⃣ v5 PE-Only (Baseline)",
        "S2_v5_NIFTY": "2️⃣ v5 + NIFTY Filter (CE+PE)",
        "S3_PDH_PDL_Trap": "3️⃣ PDH/PDL Sweep Trap",
        "S4_ORB_RVol_NIFTY": "4️⃣ ORB + RVol 1.5x + NIFTY",
    }

    rows = []
    for k, label in labels.items():
        s = summarize_strat(strats[k])
        rows.append((s["r15"], label, s))
    rows.sort(key=lambda x: x[0], reverse=True)

    lines = [
        f"⚔️ *4-Strategy Battle Leaderboard ({sd} – {ed})*",
        f"🔎 *Scanned:* {ok_cnt}/{len(FNO_SYMBOLS)} OK | Top-1/day | Same-day exit\n",
    ]
    for rank, (_, label, s) in enumerate(rows, 1):
        medal = "🥇" if rank == 1 else ("🥈" if rank == 2 else ("🥉" if rank == 3 else "4️⃣"))
        lines.append(
            f"{medal} *{label}*\n"
            f"• Trades: {s['n']} (CE {s['ce']} | PE {s['pe']}) | WR: *{s['wr']}%*\n"
            f"• 1.5R Net: *{s['r15']:+}R* (Avg {s['avg']:+}R) | PF: *{s['pf']}* | MaxLoss: {s['streak']}\n"
            f"• 2.5R Net: *{s['r25']:+}R*\n"
        )

    lines.append("⚠️ _Spot-price backtest (no brokerage/slippage/theta). Same-bar SL+Target counted as SL._")
    send_telegram("\n".join(lines))


if __name__ == "__main__":
    main()
    
