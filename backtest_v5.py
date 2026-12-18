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
RR_MULT = 2.0  # Strict 1:2 Risk-Reward (Target = 2 x SL distance)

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

        # 15m ATR(14) shifted by 1 bar (zero lookahead!)
        prev_cl = d15["Close"].shift(1)
        tr = pd.concat([
            d15["High"] - d15["Low"],
            (d15["High"] - prev_cl).abs(),
            (d15["Low"] - prev_cl).abs()
        ], axis=1).max(axis=1)
        d15["ATR14"] = tr.rolling(14).mean().shift(1)

        d15["Date"] = d15.index.date
        d15["HM"] = d15.index.strftime("%H:%M")
        daily = d15.groupby("Date").agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum")
        )
        return sym, d15, daily
    except Exception:
        return sym, None, None

def sim_rr_1to2(bars_after, side, entry, sl_dist):
    """Strict 1:2 RR from SL distance. Hold till TGT, SL, or EOD 3:15 PM. Same-bar SL+TGT = SL."""
    if sl_dist <= 0 or bars_after.empty:
        return 0.0, 0.0, "SKIP"
    if side == "CE":
        sl = entry - sl_dist
        tgt = entry + RR_MULT * sl_dist
    else:
        sl = entry + sl_dist
        tgt = entry - RR_MULT * sl_dist

    for _, row in bars_after.iterrows():
        hi, lo = float(row["High"]), float(row["Low"])
        sl_hit = (lo <= sl) if side == "CE" else (hi >= sl)
        tgt_hit = (hi >= tgt) if side == "CE" else (lo <= tgt)
        if sl_hit:
            return -1.0, -sl_dist / entry, "SL"
        if tgt_hit:
            return RR_MULT, (RR_MULT * sl_dist) / entry, "TGT"

    exit_px = float(bars_after["Close"].iloc[-1])
    move = (exit_px - entry) if side == "CE" else (entry - exit_px)
    return move / sl_dist, move / entry, "EOD"

def summarize(name, trades, total_days):
    if not trades:
        return f"• {name}: 0 trades"
    df = pd.DataFrame(trades)
    n = len(df)
    active_days = df["date"].nunique()
    wins = (df["r"] > 0).sum()
    wr = 100.0 * wins / n
    net_r = df["r"].sum()
    avg_r = df["r"].mean()
    avg_sl_pct = df["sl_pct"].mean() * 100.0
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
    ce_cnt = (df["side"] == "CE").sum()
    pe_cnt = (df["side"] == "PE").sum()
    outs = " | ".join(f"{k}:{v}" for k, v in df["outcome"].value_counts().to_dict().items())
    return (
        f"*{name}*\n"
        f"  Trades: {n} (CE:{ce_cnt}/PE:{pe_cnt} | {active_days}/{total_days} din) | WR: {wr:.1f}%\n"
        f"  Net: {net_r:+.2f}R (Avg {avg_r:+.2f}R | AvgSL: {avg_sl_pct:.2f}%) | PF: {pf:.2f} | MaxL: {max_ls}\n"
        f"  Exits: {outs}"
    )

def main():
    print(f"Fetching 60D 15m data for {len(FO_SYMBOLS)} NSE F&O stocks...")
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

    # Live Chalti-Train triggers (09:15 to 11:30 earliest burst candle: range>=0.7%, body>=60%, RVol>=2.0x)
    cand_live = {}
    # 09:30 Fast Opening Tezi (1st 15m candle body>=0.7%, body>=55%, RVol>=1.5x)
    cand_open = {}

    MORNING_HMS = {"09:15","09:30","09:45","10:00","10:15","10:30","10:45","11:00","11:15"}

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
            if d not in test_dates:
                continue
            day_bars = d15[d15["Date"] == d]
            if len(day_bars) < 6:
                continue

            # 09:30 Opening Tezi
            b0 = day_bars.iloc[0]
            if b0["HM"] == "09:15":
                op, hi, lo, cl, vol = float(b0["Open"]), float(b0["High"]), float(b0["Low"]), float(b0["Close"]), float(b0["Volume"])
                atr = float(b0["ATR14"]) if pd.notna(b0["ATR14"]) else (hi - lo)
                rng = hi - lo
                if rng > 0 and op > 0:
                    av = float(slot_avg.loc[("09:15", d)]) if (("09:15", d) in slot_avg.index and pd.notna(slot_avg.loc[("09:15", d)]) and slot_avg.loc[("09:15", d)] > 0) else 0.0
                    rvol = (vol / av) if av > 0 else 1.0
                    body = abs(cl - op)
                    if (body / op) >= 0.007 and (body / rng) >= 0.55 and rvol >= 1.5:
                        side = "CE" if cl > op else "PE"
                        score = (body / op) * 1000.0 + rvol * 20.0
                        cand_open.setdefault(d, []).append((score, sym, side, cl, atr, day_bars.iloc[1:]))

            # Live Chalti-Train (09:15 - 11:30)
            for bi in range(1, len(day_bars) - 2):
                brow = day_bars.iloc[bi]
                hm = brow["HM"]
                if hm not in MORNING_HMS:
                    continue
                op, hi, lo, cl, vol = float(brow["Open"]), float(brow["High"]), float(brow["Low"]), float(brow["Close"]), float(brow["Volume"])
                atr = float(brow["ATR14"]) if pd.notna(brow["ATR14"]) else (hi - lo)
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
                # 2-bar swing SL (gives 1 full previous candle breathing room + 0.1% buffer)
                prev_bar = day_bars.iloc[bi - 1]
                if side == "CE":
                    swing_sl = min(lo, float(prev_bar["Low"])) * 0.999
                    swing_dist = max(cl - swing_sl, cl * 0.004)
                else:
                    swing_sl = max(hi, float(prev_bar["High"])) * 1.001
                    swing_dist = max(swing_sl - cl, cl * 0.004)

                cand_live.setdefault(d, []).append((hm, -rvol, sym, side, cl, atr, swing_dist, day_bars.iloc[bi + 1:]))
                break

    tr_atr, tr_swing, tr_fix1, tr_open_atr = [], [], [], []
    for d in test_dates:
        if d in cand_live:
            cand_live[d].sort(key=lambda x: (x[0], x[1]))
            _, _, sym, side, cl, atr, swing_dist, ba = cand_live[d][0]

            # 1) 1.2x ATR(14) Breathing SL (Target = 2.4x ATR)
            sl_d1 = max(atr * 1.2, cl * 0.004)
            r1, _, o1 = sim_rr_1to2(ba, side, cl, sl_d1)
            tr_atr.append({"date": d, "sym": sym, "side": side, "r": r1, "sl_pct": sl_d1 / cl, "outcome": o1})

            # 2) 2-Candle Swing SL + 0.1% buffer
            r2, _, o2 = sim_rr_1to2(ba, side, cl, swing_dist)
            tr_swing.append({"date": d, "sym": sym, "side": side, "r": r2, "sl_pct": swing_dist / cl, "outcome": o2})

            # 3) Fixed 1.0% Spot SL -> Target 2.0% Spot
            sl_d3 = cl * 0.010
            r3, _, o3 = sim_rr_1to2(ba, side, cl, sl_d3)
            tr_fix1.append({"date": d, "sym": sym, "side": side, "r": r3, "sl_pct": 0.010, "outcome": o3})

        if d in cand_open:
            cand_open[d].sort(key=lambda x: x[0], reverse=True)
            _, sym, side, cl, atr, ba = cand_open[d][0]
            sl_d4 = max(atr * 1.2, cl * 0.004)
            r4, _, o4 = sim_rr_1to2(ba, side, cl, sl_d4)
            tr_open_atr.append({"date": d, "sym": sym, "side": side, "r": r4, "sl_pct": sl_d4 / cl, "outcome": o4})

    n_days = len(test_dates)
    dt_range = f"{test_dates[0]} to {test_dates[-1]}" if test_dates else "N/A"
    msg = (
        f"🚂 *Chalti-Train 1:2 RR SL Comparison (60D 15m)*\n"
        f"📅 {dt_range} ({n_days} days) | {ok_cnt}/{len(FO_SYMBOLS)} OK\n"
        f"🎯 Strict 1:2 RR (TGT = 2×SL) | Hold till EOD 3:15 PM\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        + summarize("1) Chalti-Train + 1.2×ATR SL", tr_atr, n_days) + "\n\n"
        + summarize("2) Chalti-Train + 2-Candle Swing SL", tr_swing, n_days) + "\n\n"
        + summarize("3) Chalti-Train + Fixed 1.0% SL (TGT 2%)", tr_fix1, n_days) + "\n\n"
        + summarize("4) 09:30 Open Tezi + 1.2×ATR SL", tr_open_atr, n_days) + "\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"⚠️ Same-bar SL+TGT = SL. No brokerage/theta deducted."
    )
    send_telegram(msg)

if __name__ == "__main__":
    main()
