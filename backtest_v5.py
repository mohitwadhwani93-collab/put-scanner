from datetime import datetime, timedelta, timezone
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


def max_losing_streak(r_values: list[float]) -> int:
    best = cur = 0
    for r in r_values:
        if r < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def simulate_symbol_v4(symbol: str, df: pd.DataFrame, start_cutoff, max_hold_days: int = 10) -> list[dict]:
    trades = []
    if len(df) < 40:
        return trades

    df = df.copy()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["RSI14"] = compute_rsi(df["Close"], 14)
    df["AVG_VOL20"] = df["Volume"].rolling(20).mean()

    dates = [d.date() for d in df.index]

    for i in range(25, len(df) - 1):
        entry_date = dates[i]
        if entry_date < start_cutoff:
            continue

        setup = df.iloc[i - 1]
        prev2 = df.iloc[i - 2]
        box = df.iloc[i - 11 : i - 1]
        if len(box) < 10:
            continue

        high_10 = float(box["High"].max())
        low_10 = float(box["Low"].min())

        s_open = float(setup["Open"])
        s_high = float(setup["High"])
        s_low = float(setup["Low"])
        s_close = float(setup["Close"])
        s_vol = float(setup["Volume"])
        s_ema20 = float(setup["EMA20"])
        s_rsi = float(setup["RSI14"])
        s_avg_vol = float(setup["AVG_VOL20"])
        p2_close = float(prev2["Close"])

        candle_range = s_high - s_low
        if low_10 <= 0 or s_avg_vol <= 0 or p2_close <= 0 or candle_range <= 0:
            continue

        range_pct = ((high_10 - low_10) / low_10) * 100.0
        pct_chg = ((s_close - p2_close) / p2_close) * 100.0
        vol_ratio = s_vol / s_avg_vol
        upper_wick_pct = ((s_high - max(s_open, s_close)) / candle_range) * 100.0
        clv = (s_close - s_low) / candle_range

        if not (
            s_close > s_ema20
            and 52.0 <= s_rsi <= 70.0
            and range_pct <= 11.5
            and s_close <= high_10
        ):
            continue

        is_red_rejection = (
            (s_close < s_open)
            and (pct_chg <= -0.30)
            and (vol_ratio >= 1.0)
            and (clv <= 0.50 or upper_wick_pct >= 30.0)
        )
        is_wick_rejection = (
            (upper_wick_pct >= 40.0)
            and (clv <= 0.45)
            and (vol_ratio >= 1.2)
        )
        if not (is_red_rejection or is_wick_rejection):
            continue

        sl_price = max(high_10, s_high) * 1.005
        target_ema = s_ema20

        entry_bar = df.iloc[i]
        entry_price = float(entry_bar["Open"])
        if entry_price >= sl_price or entry_price <= target_ema:
            continue
        if entry_price > s_close * 1.001:
            continue

        risk = sl_price - entry_price
        reward = entry_price - target_ema
        if risk <= 0 or reward <= 0:
            continue

        rr_ratio = reward / risk
        if rr_ratio < 1.0:
            continue

        dist_to_ema_pct = ((entry_price - target_ema) / entry_price) * 100.0

        score = 0
        if is_red_rejection:
            score += 30 if (pct_chg <= -0.55 and clv <= 0.40) else 22
        else:
            score += 24

        if vol_ratio >= 1.8:
            score += 25
        elif vol_ratio >= 1.3:
            score += 18
        elif vol_ratio >= 1.0:
            score += 12

        if rr_ratio >= 1.8 and dist_to_ema_pct >= 2.0:
            score += 25
        elif rr_ratio >= 1.2 and dist_to_ema_pct >= 1.5:
            score += 17
        elif dist_to_ema_pct >= 1.0:
            score += 10

        if range_pct <= 5.5:
            score += 20
        elif range_pct <= 8.5:
            score += 14
        else:
            score += 8

        if score < 60:
            continue

        end_idx = min(i + max_hold_days, len(df))
        outcome = "TIME"
        r_mult = 0.0
        exit_date = dates[end_idx - 1]
        days_held = end_idx - i
        decided = False

        for j in range(i, end_idx):
            bar = df.iloc[j]
            hi = float(bar["High"])
            lo = float(bar["Low"])
            if hi >= sl_price:
                outcome, r_mult, exit_date, days_held, decided = "SL", -1.0, dates[j], j - i + 1, True
                break
            if lo <= target_ema:
                outcome, r_mult, exit_date, days_held, decided = "TGT", round(rr_ratio, 2), dates[j], j - i + 1, True
                break

        if not decided:
            exit_close = float(df.iloc[end_idx - 1]["Close"])
            r_mult = round((entry_price - exit_close) / risk, 2)

        trades.append({
            "date": entry_date,
            "exit_date": exit_date,
            "days": days_held,
            "symbol": symbol,
            "entry": round(entry_price, 2),
            "sl": round(sl_price, 2),
            "target": round(target_ema, 2),
            "rr": round(rr_ratio, 2),
            "score": score,
            "outcome": outcome,
            "r": r_mult,
        })

    return trades


def summarize(trades: list[dict]) -> dict:
    n = len(trades)
    if n == 0:
        return {"n": 0}
    r_vals = [t["r"] for t in trades]
    wins = sum(1 for r in r_vals if r > 0)
    losses = sum(1 for r in r_vals if r < 0)
    tgt = sum(1 for t in trades if t["outcome"] == "TGT")
    sl = sum(1 for t in trades if t["outcome"] == "SL")
    tm = sum(1 for t in trades if t["outcome"] == "TIME")
    total_r = round(sum(r_vals), 2)
    avg_r = round(total_r / n, 2)
    wr = round((wins / n) * 100, 1)
    gw = sum(r for r in r_vals if r > 0)
    gl = abs(sum(r for r in r_vals if r < 0))
    pf = round(gw / gl, 2) if gl > 0 else 99.0
    streak = max_losing_streak(r_vals)
    avg_days = round(sum(t["days"] for t in trades) / n, 1)
    return {
        "n": n, "wins": wins, "losses": losses, "tgt": tgt, "sl": sl, "tm": tm,
        "total_r": total_r, "avg_r": avg_r, "wr": wr, "pf": pf, "streak": streak, "avg_days": avg_days,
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
    cutoff_6m = (datetime.now(timezone(timedelta(hours=5, minutes=30))) - timedelta(days=185)).date()
    cutoff_v5 = datetime(2026, 9, 21).date()

    by_date: dict = {}
    scanned_ok = 0
    scanned_err = 0

    for sym in FNO_SYMBOLS:
        try:
            df = normalize_df(yf.download(f"{sym}.NS", period="1y", interval="1d", progress=False, auto_adjust=True))
            if df.empty or len(df) < 40:
                scanned_err += 1
                continue
            sym_trades = simulate_symbol_v4(sym, df, cutoff_6m, max_hold_days=10)
            for t in sym_trades:
                by_date.setdefault(t["date"], []).append(t)
            scanned_ok += 1
        except Exception:
            scanned_err += 1

    all_days = sorted(by_date.keys())
    if not all_days:
        send_telegram(
            f"📊 *v4 Positional PUT Backtest (6M)*\n\nKoi valid trade nahi mila.\n🔎 Scanned: {scanned_ok}/{len(FNO_SYMBOLS)} OK ({scanned_err} failed)"
        )
        return

    top1_6m = []
    for d in all_days:
        cands = sorted(by_date[d], key=lambda x: (x["score"], x["rr"]), reverse=True)
        top1_6m.append(cands[0])

    top1_v5_win = [t for t in top1_6m if t["date"] >= cutoff_v5]

    s6 = summarize(top1_6m)
    s3 = summarize(top1_v5_win)

    start_d = all_days[0].strftime("%d %b")
    end_d = all_days[-1].strftime("%d %b %Y")

    lines = [
        f"📊 *v4 Positional PUT-Only Backtest ({start_d} – {end_d})*",
        f"🔎 *Scanned:* {scanned_ok}/{len(FNO_SYMBOLS)} OK ({scanned_err} failed) | Max hold: 10d\n",
        f"📅 *Last 6 Months (Top-1 Signal/Day):*",
        f"• Trades: *{s6['n']}* | Win Rate: *{s6['wr']}%* ({s6['wins']}W / {s6['losses']}L)",
        f"• Hits: TGT={s6['tgt']} | SL={s6['sl']} | TimeExit={s6['tm']}",
        f"• Net: *{s6['total_r']:+}R* (Avg *{s6['avg_r']:+}R*/trade) | PF: *{s6['pf']}*",
        f"• Max Losing Streak: *{s6['streak']}* | Avg Hold: *{s6['avg_days']}d*\n",
    ]

    if s3["n"] > 0:
        lines.extend([
            "⚖️ *Same Window as v5 (21 Sep – 17 Dec):*",
            f"• Trades: *{s3['n']}* | Win Rate: *{s3['wr']}%* ({s3['wins']}W / {s3['losses']}L)",
            f"• Hits: TGT={s3['tgt']} | SL={s3['sl']} | TimeExit={s3['tm']}",
            f"• Net: *{s3['total_r']:+}R* (Avg *{s3['avg_r']:+}R*/trade) | PF: *{s3['pf']}*\n",
        ])

    lines.append("🗓 *Last 8 Trades:*")
    for t in top1_6m[-8:]:
        icon = "✅" if t["r"] > 0 else ("❌" if t["r"] < 0 else "➖")
        lines.append(
            f"{icon} {t['date'].strftime('%d %b')} | *{t['symbol']} PE* | {t['outcome']} ({t['r']:+}R, {t['days']}d)"
        )

    lines.append("\n⚠️ _Spot-price backtest (brokerage/theta excluded). Same-day SL+TGT counted as SL._")
    send_telegram("\n".join(lines))


if __name__ == "__main__":
    main()
