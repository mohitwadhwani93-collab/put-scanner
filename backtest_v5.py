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


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def build_nifty_regimes() -> dict:
    out = {}
    try:
        df = normalize_df(yf.download("^NSEI", period="2y", interval="1d", progress=False, auto_adjust=True))
        if df.empty:
            return out
        df = df.copy()
        df["ym"] = [(d.year, d.month) for d in df.index]
        for ym, grp in df.groupby("ym"):
            first_o = float(grp.iloc[0]["Open"])
            last_c = float(grp.iloc[-1]["Close"])
            if first_o <= 0:
                continue
            ret = ((last_c - first_o) / first_o) * 100.0
            if ret >= 1.5:
                out[ym] = "BULL"
            elif ret <= -1.5:
                out[ym] = "BEAR"
            else:
                out[ym] = "SIDEWAYS"
    except Exception:
        pass
    return out


def sim_daily_trap(side: str, entry: float, sl: float, risk: float, df: pd.DataFrame, start_idx: int, max_hold: int = 5) -> float:
    tgt = entry + 2.5 * risk if side == "CE" else entry - 2.5 * risk
    end_idx = min(start_idx + max_hold, len(df))
    for j in range(start_idx, end_idx):
        hi = float(df.iloc[j]["High"])
        lo = float(df.iloc[j]["Low"])
        if side == "CE":
            if lo <= sl:
                return -1.0
            if hi >= tgt:
                return 2.5
        else:
            if hi >= sl:
                return -1.0
            if lo <= tgt:
                return 2.5
    last_c = float(df.iloc[end_idx - 1]["Close"])
    return round(((last_c - entry) / risk) if side == "CE" else ((entry - last_c) / risk), 2)


def stats_line(label: str, trades: list[dict]) -> str:
    n = len(trades)
    if n == 0:
        return f"• {label}: 0T"
    vals = [t["r"] for t in trades]
    wins = sum(1 for r in vals if r > 0)
    net = round(sum(vals), 2)
    avg = round(net / n, 2)
    wr = round((wins / n) * 100, 1)
    gw = sum(r for r in vals if r > 0)
    gl = abs(sum(r for r in vals if r < 0))
    pf = round(gw / gl, 2) if gl > 0 else 99.0
    return f"• *{label}:* {n}T | WR {wr}% | Net *{net:+}R* (Avg {avg:+}R) | PF {pf}"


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
    regimes = build_nifty_regimes()
    ce_by_date: dict = {}
    pe_by_date: dict = {}
    ok_cnt = err_cnt = 0

    for sym in FNO_SYMBOLS:
        try:
            df = normalize_df(yf.download(f"{sym}.NS", period="2y", interval="1d", progress=False, auto_adjust=True))
            if df.empty or len(df) < 30:
                err_cnt += 1
                continue

            dates = [d.date() for d in df.index]
            for i in range(1, len(df) - 1):
                prev_h = float(df.iloc[i - 1]["High"])
                prev_l = float(df.iloc[i - 1]["Low"])
                o = float(df.iloc[i]["Open"])
                h = float(df.iloc[i]["High"])
                l = float(df.iloc[i]["Low"])
                c = float(df.iloc[i]["Close"])
                br = h - l
                if br <= 0 or c <= 0:
                    continue
                body_pct = (abs(c - o) / br) * 100.0
                d = dates[i]
                ym = (d.year, d.month)
                reg = regimes.get(ym, "SIDEWAYS")

                if l < prev_l and c > prev_l and c > o:
                    risk = c - l
                    rp = (risk / c) * 100.0
                    if 0.50 <= rp <= 3.50:
                        wick_pct = ((min(o, c) - l) / br) * 100.0
                        sc = wick_pct + body_pct * 0.3
                        r_val = sim_daily_trap("CE", c, l, risk, df, i + 1, max_hold=5)
                        ce_by_date.setdefault(d, []).append({"symbol": sym, "r": r_val, "score": sc, "regime": reg, "year": d.year})
                elif h > prev_h and c < prev_h and c < o:
                    risk = h - c
                    rp = (risk / c) * 100.0
                    if 0.50 <= rp <= 3.50:
                        wick_pct = ((h - max(o, c)) / br) * 100.0
                        sc = wick_pct + body_pct * 0.3
                        r_val = sim_daily_trap("PE", c, h, risk, df, i + 1, max_hold=5)
                        pe_by_date.setdefault(d, []).append({"symbol": sym, "r": r_val, "score": sc, "regime": reg, "year": d.year})

            ok_cnt += 1
        except Exception:
            err_cnt += 1

    ce_top = [sorted(ce_by_date[d], key=lambda x: x["score"], reverse=True)[0] for d in sorted(ce_by_date.keys())]
    pe_top = [sorted(pe_by_date[d], key=lambda x: x["score"], reverse=True)[0] for d in sorted(pe_by_date.keys())]

    if not ce_top and not pe_top:
        send_telegram(f"📊 *2Y Regime Check* — No data ({ok_cnt}/{len(FNO_SYMBOLS)} OK)")
        return

    all_d = sorted(set(ce_by_date.keys()) | set(pe_by_date.keys()))
    sd = all_d[0].strftime("%b %Y")
    ed = all_d[-1].strftime("%b %Y")

    lines = [
        f"🌍 *2-Year Daily Trap Regime Check ({sd} – {ed})*",
        f"🔎 *Scanned:* {ok_cnt}/{len(FNO_SYMBOLS)} OK | Top-1/day | MaxHold 5d | 2.5R Target\n",
        "📈 *OVERALL (2 Years):*",
        stats_line("CE PDL Sweep", ce_top),
        stats_line("PE PDH Sweep", pe_top),
        "",
        "🟢 *CE PDL Sweep by NIFTY Regime:*",
        stats_line("BULL months", [t for t in ce_top if t["regime"] == "BULL"]),
        stats_line("SIDEWAYS months", [t for t in ce_top if t["regime"] == "SIDEWAYS"]),
        stats_line("BEAR months", [t for t in ce_top if t["regime"] == "BEAR"]),
        "",
        "🔴 *PE PDH Sweep by NIFTY Regime:*",
        stats_line("BULL months", [t for t in pe_top if t["regime"] == "BULL"]),
        stats_line("SIDEWAYS months", [t for t in pe_top if t["regime"] == "SIDEWAYS"]),
        stats_line("BEAR months", [t for t in pe_top if t["regime"] == "BEAR"]),
        "",
        "📅 *Year-by-Year (CE vs PE):*",
    ]

    years = sorted(set(t["year"] for t in ce_top + pe_top))
    for y in years:
        lines.append(stats_line(f"{y} CE", [t for t in ce_top if t["year"] == y]))
        lines.append(stats_line(f"{y} PE", [t for t in pe_top if t["year"] == y]))

    lines.append("\n⚠️ _Daily proxy test (no brokerage/theta). Same-bar SL+TGT counted as SL._")
    send_telegram("\n".join(lines))


if __name__ == "__main__":
    main()
