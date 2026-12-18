import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# ---- CONFIG ----
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN", "")
TG_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

MAX_WORKERS = 12
SL_PCT = 0.010   # Fixed 1.0% spot SL
TGT_PCT = 0.020  # Fixed 2.0% spot TGT (Strict 1:2 RR)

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

WIN_1130 = {"09:15","09:30","09:45","10:00","10:15","10:30","10:45","11:00","11:15"}
WIN_1330 = WIN_1130 | {"11:30","11:45","12:00","12:15","12:30","12:45","13:00","13:15"}
WIN_1430 = WIN_1330 | {"13:30","13:45","14:00","14:15"}

def send_telegram(text):
    if not TG_TOKEN or not TG_CHAT_ID:
        print("\n[TELEGRAM OUTPUT]\n" + text)
        return
    url = "https://" + f"api.telegram.org/bot{TG_TOKEN}/sendMessage"
    for i in range(0, len(text), 3900):
        try:
            requests.post(url, data={"chat_id": TG_CHAT_ID, "text": text[i:i+3900]}, timeout=15)
        except Exception as e:
            print("TG error:", e)

def fetch_symbol(sym):
    try:
        d15 = yf.download(f"{sym}.NS", period="60d", interval="15m", progress=False, auto_adjust=False)
        if d15 is None or d15.empty or len(d15) < 60:
            return sym, None, None
        if isinstance(d15.columns, pd.MultiIndex):
            d15.columns = d15.columns.get_level_values(0)
        d15 = d15[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        if d15.index.tz is None:
            d15.index = d15.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
        else:
            d15.index = d15.index.tz_convert("Asia/Kolkata")

        d15["Date"] = d15.index.date
        d15["HM"] = d15.index.strftime("%H:%M")
        daily = d15.groupby("Date").agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum")
        )
        # Daily 20 EMA (shifted by 1 day later so ZERO lookahead!)
        daily["EMA20"] = daily["Close"].ewm(span=20, adjust=False).mean()
        return sym, d15, daily
    except Exception:
        return sym, None, None

def sim_trade(bars_after, side, entry, be_trail=False):
    sl_dist = entry * SL_PCT
    tgt_dist = entry * TGT_PCT
    sl = (entry - sl_dist) if side == "CE" else (entry + sl_dist)
    tgt = (entry + tgt_dist) if side == "CE" else (entry - tgt_dist)
    be_trigger = (entry + sl_dist) if side == "CE" else (entry - sl_dist)
    be_active = False

    if bars_after.empty:
        return 0.0, "SKIP"

    for _, row in bars_after.iterrows():
        hi, lo = float(row["High"]), float(row["Low"])
        sl_hit = (lo <= sl) if side == "CE" else (hi >= sl)
        tgt_hit = (hi >= tgt) if side == "CE" else (lo <= tgt)

        if sl_hit:
            return (0.0, "BE") if be_active else (-1.0, "SL")
        if tgt_hit:
            return 2.0, "TGT"

        if be_trail and not be_active:
            hit_1r = (hi >= be_trigger) if side == "CE" else (lo <= be_trigger)
            if hit_1r:
                be_active = True
                sl = entry

    exit_px = float(bars_after["Close"].iloc[-1])
    move = (exit_px - entry) if side == "CE" else (entry - exit_px)
    return move / sl_dist, "EOD"

def summarize(name, trades, total_days):
    if not trades:
        return f"• {name}: 0 trades"
    df = pd.DataFrame(trades)
    n = len(df)
    wins = (df["r"] > 0).sum()
    wr = 100.0 * wins / n
    net_r = df["r"].sum()
    avg_r = df["r"].mean()
    gp = df.loc[df["r"] > 0, "r"].sum()
    gl = abs(df.loc[df["r"] <= 0, "r"].sum())
    pf = (gp / gl) if gl > 0 else 99.9
    max_ls = cur_ls = 0
    for r in df["r"]:
        if r <= 0:
            cur_ls += 1
            max_ls = max(max_ls, cur_ls)
        else:
            cur_ls = 0
    ce = (df["side"] == "CE").sum()
    pe = (df["side"] == "PE").sum()
    outs = " | ".join(f"{k}:{v}" for k, v in df["outcome"].value_counts().to_dict().items())
    return (
        f"{name}\n"
        f"  {n}T (CE:{ce}/PE:{pe} | {df['date'].nunique()}/{total_days}d) | WR:{wr:.1f}%\n"
        f"  Net: {net_r:+.2f}R (Avg {avg_r:+.2f}R) | PF:{pf:.2f} | MaxL:{max_ls}\n"
        f"  Exits: {outs}"
    )

def main():
    print(f"Fetching 60D 15m data for {len(FO_SYMBOLS)} stocks...")
    data = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(fetch_symbol, s) for s in FO_SYMBOLS]
        for f in as_completed(futs):
            sym, d15, daily = f.result()
            if d15 is not None and len(daily) >= 12:
                data[sym] = (d15, daily)

    ok_cnt = len(data)
    all_dates = sorted({d for _, daily in data.values() for d in daily.index})
    test_dates = all_dates[10:]

    cand_1130 = {}
    cand_trend = {}
    cand_1330 = {}
    cand_1430 = {}
    slot_counts = {}  # (date, hm) -> match count

    for sym, (d15, daily) in data.items():
        slot_avg = (
            d15.groupby(["HM", "Date"])["Volume"].first()
            .groupby(level=0)
            .apply(lambda s: s.rolling(10).mean().shift(1))
        )
        if isinstance(slot_avg.index, pd.MultiIndex) and slot_avg.index.nlevels == 3:
            slot_avg.index = slot_avg.index.droplevel(0)

        dates_list = list(daily.index)
        for idx in range(10, len(dates_list)):
            d = dates_list[idx]
            prev_d = dates_list[idx - 1]
            if d not in test_dates:
                continue

            prev_cl = float(daily.loc[prev_d, "Close"])
            prev_ema = float(daily.loc[prev_d, "EMA20"])

            day_bars = d15[d15["Date"] == d]
            if len(day_bars) < 6:
                continue

            got_1130 = got_trend = got_1330 = got_1430 = False

            for bi in range(1, len(day_bars) - 2):
                brow = day_bars.iloc[bi]
                hm = brow["HM"]
                if hm not in WIN_1430:
                    continue
                op, hi, lo, cl, vol = float(brow["Open"]), float(brow["High"]), float(brow["Low"]), float(brow["Close"]), float(brow["Volume"])
                rng = hi - lo
                if rng <= 0 or op <= 0 or (rng / op) < 0.007:
                    continue
                if (abs(cl - op) / rng) < 0.60:
                    continue
                av = float(slot_avg.loc[(hm, d)]) if ((hm, d) in slot_avg.index and pd.notna(slot_avg.loc[(hm, d)]) and slot_avg.loc[(hm, d)] > 0) else 0.0
                rvol = (vol / av) if av > 0 else 1.0
                if rvol < 2.0:
                    continue

                side = "CE" if cl > op else "PE"
                ba = day_bars.iloc[bi + 1:]
                rec = (hm, -rvol, sym, side, cl, ba)

                if hm in WIN_1130:
                    slot_counts[(d, hm)] = slot_counts.get((d, hm), 0) + 1
                    if not got_1130:
                        cand_1130.setdefault(d, []).append(rec)
                        got_1130 = True
                    trend_ok = (side == "CE" and prev_cl > prev_ema) or (side == "PE" and prev_cl < prev_ema)
                    if trend_ok and not got_trend:
                        cand_trend.setdefault(d, []).append(rec)
                        got_trend = True

                if hm in WIN_1330 and not got_1330:
                    cand_1330.setdefault(d, []).append(rec)
                    got_1330 = True

                if not got_1430:
                    cand_1430.setdefault(d, []).append(rec)
                    got_1430 = True

    tr_base, tr_be, tr_trend, tr_1330, tr_1430 = [], [], [], [], []
    for d in test_dates:
        if d in cand_1130:
            cand_1130[d].sort(key=lambda x: (x[0], x[1]))
            hm, _, sym, side, cl, ba = cand_1130[d][0]
            r, out = sim_trade(ba, side, cl, be_trail=False)
            tr_base.append({"date": d, "sym": sym, "side": side, "r": r, "outcome": out})
            r_b, out_b = sim_trade(ba, side, cl, be_trail=True)
            tr_be.append({"date": d, "sym": sym, "side": side, "r": r_b, "outcome": out_b})

        if d in cand_trend:
            cand_trend[d].sort(key=lambda x: (x[0], x[1]))
            hm, _, sym, side, cl, ba = cand_trend[d][0]
            r, out = sim_trade(ba, side, cl, be_trail=False)
            tr_trend.append({"date": d, "sym": sym, "side": side, "r": r, "outcome": out})

        if d in cand_1330:
            cand_1330[d].sort(key=lambda x: (x[0], x[1]))
            hm, _, sym, side, cl, ba = cand_1330[d][0]
            r, out = sim_trade(ba, side, cl, be_trail=False)
            tr_1330.append({"date": d, "sym": sym, "side": side, "r": r, "outcome": out})

        if d in cand_1430:
            cand_1430[d].sort(key=lambda x: (x[0], x[1]))
            hm, _, sym, side, cl, ba = cand_1430[d][0]
            r, out = sim_trade(ba, side, cl, be_trail=False)
            tr_1430.append({"date": d, "sym": sym, "side": side, "r": r, "outcome": out})

    # Month-wise + CE/PE breakdown for Baseline v8
    dfb = pd.DataFrame(tr_base)
    breakdown = ""
    if not dfb.empty:
        dfb["ym"] = pd.to_datetime(dfb["date"]).dt.strftime("%Y-%m")
        m_lines = []
        for ym, g in dfb.groupby("ym"):
            m_lines.append(f"  {ym}: {len(g)}T | WR {100*(g['r']>0).mean():.0f}% | {g['r'].sum():+.2f}R")
        ce_g = dfb[dfb["side"] == "CE"]
        pe_g = dfb[dfb["side"] == "PE"]
        breakdown = (
            "\n--- Base v8 Breakdown ---\n"
            + "\n".join(m_lines)
            + f"\n  CE: {len(ce_g)}T | WR {100*(ce_g['r']>0).mean() if len(ce_g) else 0:.1f}% | {ce_g['r'].sum():+.2f}R"
            + f"\n  PE: {len(pe_g)}T | WR {100*(pe_g['r']>0).mean() if len(pe_g) else 0:.1f}% | {pe_g['r'].sum():+.2f}R"
        )

    # Candidate density check
    if slot_counts:
        vals = list(slot_counts.values())
        avg_c = sum(vals) / len(vals)
        max_c = max(vals)
        slot_info = f"Avg matches/active scan: {avg_c:.1f} | Max: {max_c}"
    else:
        slot_info = "N/A"

    n_days = len(test_dates)
    dt_range = f"{test_dates[0]} to {test_dates[-1]}" if test_dates else "N/A"
    msg = (
        f"v8 Deep-Check Backtest (60D 15m)\n"
        f"{dt_range} ({n_days} days) | {ok_cnt}/{len(FO_SYMBOLS)} OK\n"
        f"Fixed 1.0% SL | 2.0% TGT (1:2 RR) | {slot_info}\n"
        f"------------------------\n"
        + summarize("A) Base v8 (9:15-11:30)", tr_base, n_days) + "\n\n"
        + summarize("B) v8 + Daily 20 EMA Trend", tr_trend, n_days) + "\n\n"
        + summarize("C) Window 9:15-1:30 PM", tr_1330, n_days) + "\n\n"
        + summarize("D) Window 9:15-2:30 PM", tr_1430, n_days) + "\n\n"
        + summarize("E) Base v8 + BE Trail @ +1R", tr_be, n_days) + "\n"
        + breakdown + "\n"
        f"------------------------\n"
        f"Note: Same-bar SL+TGT = SL. No brokerage/theta deducted."
    )
    send_telegram(msg)

if __name__ == "__main__":
    main()
