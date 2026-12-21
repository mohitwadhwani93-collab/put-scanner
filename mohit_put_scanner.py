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
MIN_RANGE_PCT = 0.007
MIN_BODY_PCT = 0.60
MIN_RVOL = 2.0
SL_PCT = 0.010
TGT_PCT = 0.020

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
    if price < 100: return 2.5
    if price < 250: return 5
    if price < 500: return 10
    if price < 1000: return 20
    if price < 2500: return 50
    if price < 5000: return 100
    return 200

def round_atm_strike(price):
    step = get_strike_step(price)
    val = round(price / step) * step
    return int(val) if step >= 5 else val

def fetch_fyers_option_details(sym, side,
