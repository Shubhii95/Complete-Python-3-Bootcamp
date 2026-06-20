#!/usr/bin/env python3
"""
NSE F&O Intraday Screener
Run pre-market (before 9:15 AM IST) to surface the single best
long/short intraday setup from the NSE F&O universe.

Dependencies: pip install yfinance pandas numpy pytz
"""

import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
from typing import Optional
import pytz
import numpy as np
import pandas as pd
import yfinance as yf

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIG — edit this block freely
# ═══════════════════════════════════════════════════════════════════════════════

CAPITAL_OWN  = 20_000   # Rs. own capital
MIS_LEVERAGE = 5        # MIS intraday leverage multiplier
MAX_RISK_PCT = 0.015    # max loss as % of capital  →  1.5 % = Rs. 300
MIN_RR       = 2.0      # minimum reward : risk ratio to qualify

# Derived — do not edit
MAX_RISK_INR = int(CAPITAL_OWN * MAX_RISK_PCT)   # Rs. 300
MAX_EXPOSURE = CAPITAL_OWN * MIS_LEVERAGE         # Rs. 1,00,000

# ~50 liquid NSE F&O names.  Add/remove tickers here (without .NS suffix).
FO_STOCKS = [
    # Banks & financials
    "HDFCBANK",  "ICICIBANK",  "SBIN",        "AXISBANK",    "KOTAKBANK",
    "BAJFINANCE","BAJAJFINSV", "INDUSINDBK",   "CHOLAFIN",
    # IT
    "TCS",       "INFY",       "WIPRO",        "HCLTECH",     "TECHM",
    # Consumer / FMCG
    "HINDUNILVR","NESTLEIND",  "BRITANNIA",    "DABUR",       "PIDILITIND",
    "ASIANPAINT","HAVELLS",    "ITC",
    # Auto
    "MARUTI",    "TATAMOTORS", "EICHERMOT",    "HEROMOTOCO",
    # Pharma / Healthcare
    "SUNPHARMA", "DRREDDY",    "CIPLA",        "DIVISLAB",    "LUPIN",
    "AUROPHARMA","BIOCON",     "APOLLOHOSP",
    # Oil, Energy & Infrastructure
    "RELIANCE",  "ONGC",       "BPCL",         "IOC",         "NTPC",
    "POWERGRID", "COALINDIA",  "LT",           "ADANIPORTS",
    # Metals & Cement
    "TATASTEEL", "JSWSTEEL",   "HINDALCO",     "GRASIM",      "ULTRACEMCO",
    # Diversified
    "TITAN",
]
TICKERS = [s + ".NS" for s in FO_STOCKS]   # 50 names

# Indicator parameters
EMA_SHORT      = 20
EMA_LONG       = 50
RSI_PERIOD     = 14
ATR_PERIOD     = 14
ATR_STOP_MULT  = 1.5    # stop placed ATR_STOP_MULT × ATR from entry
VOL_MA_PERIOD  = 20
MIN_SCORE      = 4      # composite score threshold  (max possible: 7)

IST = pytz.timezone("Asia/Kolkata")

# ═══════════════════════════════════════════════════════════════════════════════
#  INDICATOR HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    pc = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - pc).abs(),
        (df["Low"]  - pc).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def calc_vwap(df: pd.DataFrame) -> pd.Series:
    tp  = (df["High"] + df["Low"] + df["Close"]) / 3
    vol = df["Volume"].replace(0, np.nan)
    return (tp * vol).cumsum() / vol.cumsum()

# ═══════════════════════════════════════════════════════════════════════════════
#  DATA FETCHING
# ═══════════════════════════════════════════════════════════════════════════════

def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise yfinance column names (handles multi-level or tuple columns)."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(lvl[0]) for lvl in df.columns]
    else:
        df.columns = [str(c).split(",")[0].strip().strip("('\"") for c in df.columns]
    return df


def fetch_data(ticker: str):
    """Return (daily_df, intraday_df).  Raises ValueError on bad/missing data."""
    now     = datetime.now(IST)
    d_end   = now.strftime("%Y-%m-%d")
    d_start = (now - timedelta(days=110)).strftime("%Y-%m-%d")   # ~80 trading days
    i_start = (now - timedelta(days=8)).strftime("%Y-%m-%d")     # 5+ trading days of 15-min

    daily    = yf.download(ticker, start=d_start, end=d_end,
                           interval="1d",  progress=False, auto_adjust=True)
    intraday = yf.download(ticker, start=i_start, end=d_end,
                           interval="15m", progress=False, auto_adjust=True)

    daily    = _flatten(daily)
    intraday = _flatten(intraday)

    needed = {"Open", "High", "Low", "Close", "Volume"}
    for label, df in [("daily", daily), ("intraday", intraday)]:
        if df.empty:
            raise ValueError(f"empty {label} response")
        missing = needed - set(df.columns)
        if missing:
            raise ValueError(f"missing columns in {label}: {missing}")

    if len(daily) < 30:
        raise ValueError(f"only {len(daily)} daily rows (need >=30)")

    return daily, intraday

# ═══════════════════════════════════════════════════════════════════════════════
#  ANALYSIS  (returns setup dict or None)
# ═══════════════════════════════════════════════════════════════════════════════

def analyze(ticker: str, daily: pd.DataFrame, intraday: pd.DataFrame) -> Optional[dict]:

    # ── Build daily indicators ──────────────────────────────────────────────
    d = daily.copy()
    d["EMA20"] = d["Close"].ewm(span=EMA_SHORT, adjust=False).mean()
    d["EMA50"] = d["Close"].ewm(span=EMA_LONG,  adjust=False).mean()
    d["RSI"]   = calc_rsi(d["Close"], RSI_PERIOD)
    d["ATR"]   = calc_atr(d, ATR_PERIOD)
    d["VolMA"] = d["Volume"].rolling(VOL_MA_PERIOD).mean()
    d = d.dropna(subset=["EMA50", "RSI", "ATR", "VolMA"])

    if len(d) < 5:
        return None

    # When run pre-market, iloc[-1] == yesterday's complete daily candle
    last = d.iloc[-1]
    ref    = float(last["Close"])   # prior-day close — entry price anchor
    ema20  = float(last["EMA20"])
    ema50  = float(last["EMA50"])
    rsi_v  = float(last["RSI"])
    atr_v  = float(last["ATR"])
    vol_y  = float(last["Volume"])
    vol_a  = float(last["VolMA"])
    pd_hi  = float(last["High"])    # prior-day high
    pd_lo  = float(last["Low"])     # prior-day low

    if np.isnan(atr_v) or atr_v <= 0 or np.isnan(rsi_v):
        return None

    # Swing high/low over last 20 daily bars
    tail20 = d.tail(20)
    sw_hi  = float(tail20["High"].max())
    sw_lo  = float(tail20["Low"].min())

    # Prior-day VWAP from 15-min intraday data
    if intraday.index.tz is None:
        intraday = intraday.copy()
        intraday.index = intraday.index.tz_localize("UTC")
    intra_ist = intraday.copy()
    intra_ist.index = intra_ist.index.tz_convert(IST)

    today_d   = datetime.now(IST).date()
    prev_vwap = ref   # fallback to prior close
    for back in range(1, 6):
        cand_date = today_d - timedelta(days=back)
        mask = intra_ist.index.date == cand_date
        if mask.any():
            pv_series = calc_vwap(intra_ist[mask])
            if not pv_series.empty and not np.isnan(pv_series.iloc[-1]):
                prev_vwap = float(pv_series.iloc[-1])
            break

    # ── Score both directions ───────────────────────────────────────────────
    def _score(is_long: bool):
        s       = 0
        reasons = []

        # 1. EMA alignment  (0-2 pts)
        if is_long and ema20 > ema50:
            s += 2; reasons.append("EMA20 > EMA50 (bullish trend)")
        elif not is_long and ema20 < ema50:
            s += 2; reasons.append("EMA20 < EMA50 (bearish trend)")
        elif abs(ema20 - ema50) / ema50 < 0.003:
            s += 1; reasons.append("EMA20 ~= EMA50 converging")

        # 2. Price vs prior-day VWAP  (0-1 pt)
        if is_long and ref > prev_vwap:
            s += 1; reasons.append(f"price above prev-VWAP Rs.{prev_vwap:.2f}")
        elif not is_long and ref < prev_vwap:
            s += 1; reasons.append(f"price below prev-VWAP Rs.{prev_vwap:.2f}")

        # 3. RSI momentum  (0-1 pt; extreme values are hard gate)
        if is_long:
            if rsi_v > 70:
                return -99, []           # overbought — disqualify
            if 40 <= rsi_v <= 65:
                s += 1; reasons.append(f"RSI {rsi_v:.1f} (momentum, room upside)")
        else:
            if rsi_v < 30:
                return -99, []           # oversold — disqualify
            if 35 <= rsi_v <= 60:
                s += 1; reasons.append(f"RSI {rsi_v:.1f} (momentum, room downside)")

        # 4. Volume confirmation  (0-1 pt)
        if vol_y >= vol_a * 0.90:
            s += 1; reasons.append("above-average volume")

        # 5. Near key support / resistance level  (0-1 pt)
        if is_long:
            if pd_lo > 0 and (ref - pd_lo) / pd_lo <= 0.015:
                s += 1; reasons.append("near prior-day low (support)")
            elif sw_lo > 0 and (ref - sw_lo) / sw_lo <= 0.020:
                s += 1; reasons.append("near swing low (support)")
        else:
            if ref > 0 and (pd_hi - ref) / ref <= 0.015:
                s += 1; reasons.append("near prior-day high (resistance)")
            elif ref > 0 and (sw_hi - ref) / ref <= 0.020:
                s += 1; reasons.append("near swing high (resistance)")

        # 6. Price vs EMA20  (0-1 pt — extra trend confirmation)
        if is_long and ref > ema20:
            s += 1; reasons.append("price > EMA20")
        elif not is_long and ref < ema20:
            s += 1; reasons.append("price < EMA20")

        return s, reasons

    long_sc,  long_r  = _score(True)
    short_sc, short_r = _score(False)

    if long_sc >= short_sc and long_sc >= MIN_SCORE:
        direction, score, reasons = "LONG",  long_sc,  long_r
    elif short_sc > long_sc and short_sc >= MIN_SCORE:
        direction, score, reasons = "SHORT", short_sc, short_r
    else:
        return None

    # ── Entry / stop / target ───────────────────────────────────────────────
    reason_str = " ".join(reasons)

    if direction == "LONG":
        within_pdhigh = (pd_hi - ref) / ref <= 0.005 if ref > 0 else False
        if within_pdhigh:
            entry     = round(pd_hi * 1.002, 2)
            stop      = round(pd_hi - atr_v, 2)
            setup_tag = "Prior-day high breakout"
        else:
            entry     = round(ref, 2)
            stop      = round(max(pd_lo * 0.999, entry - ATR_STOP_MULT * atr_v), 2)
            setup_tag = ("EMA pullback to support"
                         if "near prior-day low" in reason_str or "near swing low" in reason_str
                         else "EMA bullish trend")
        # Safety: stop must be strictly below entry
        stop        = min(stop, round(entry * 0.995, 2))
        target      = round(entry + (entry - stop) * MIN_RR, 2)
        risk_ps     = entry - stop
        reward_ps   = target - entry
        inv_cond    = (f"price breaks below stop Rs.{stop:.2f} "
                       f"or prior-day low Rs.{pd_lo:.2f}")

    else:  # SHORT
        within_pdlow = (ref - pd_lo) / pd_lo <= 0.005 if pd_lo > 0 else False
        if within_pdlow:
            entry     = round(pd_lo * 0.998, 2)
            stop      = round(pd_lo + atr_v, 2)
            setup_tag = "Prior-day low breakdown"
        else:
            entry     = round(ref, 2)
            stop      = round(min(pd_hi * 1.001, entry + ATR_STOP_MULT * atr_v), 2)
            setup_tag = ("EMA rejection at resistance"
                         if "near prior-day high" in reason_str or "near swing high" in reason_str
                         else "EMA bearish trend")
        # Safety: stop must be strictly above entry
        stop        = max(stop, round(entry * 1.005, 2))
        target      = round(entry - (stop - entry) * MIN_RR, 2)
        risk_ps     = stop - entry
        reward_ps   = entry - target
        inv_cond    = (f"price reclaims above stop Rs.{stop:.2f} "
                       f"or prior-day high Rs.{pd_hi:.2f}")

    # Sanity gates
    if risk_ps <= 0 or reward_ps <= 0:
        return None
    if risk_ps > atr_v * 4:          # stop unreasonably wide
        return None

    actual_rr = reward_ps / risk_ps
    if actual_rr < MIN_RR:
        return None

    # ── Position sizing ─────────────────────────────────────────────────────
    qty = int(MAX_RISK_INR / risk_ps)
    if qty < 1:
        return None

    # Cap by max exposure
    if qty * entry > MAX_EXPOSURE:
        qty = max(1, int(MAX_EXPOSURE / entry))

    max_loss      = qty * risk_ps
    expected_gain = qty * reward_ps
    exposure      = qty * entry

    # Hard cap: actual Rs. loss must not exceed limit
    if max_loss > MAX_RISK_INR:
        return None

    if "above-average volume" in reason_str:
        setup_name = f"{setup_tag} + volume"
    else:
        setup_name = setup_tag

    return {
        "ticker":        ticker,
        "sym":           ticker.replace(".NS", ""),
        "direction":     direction,
        "setup_name":    setup_name,
        "reasons":       reasons,
        "score":         score,
        "entry":         entry,
        "stop":          stop,
        "target":        target,
        "rr":            actual_rr,
        "qty":           qty,
        "exposure":      exposure,
        "max_loss":      max_loss,
        "expected_gain": expected_gain,
        "atr":           atr_v,
        "rsi":           rsi_v,
        "pd_hi":         pd_hi,
        "pd_lo":         pd_lo,
        "prev_vwap":     prev_vwap,
        "inv_cond":      inv_cond,
    }

# ═══════════════════════════════════════════════════════════════════════════════
#  OUTPUT
# ═══════════════════════════════════════════════════════════════════════════════

SEP = "=" * 66
BAR = "-" * 66


def print_header(now: datetime) -> None:
    print(SEP)
    print("  NSE F&O INTRADAY SCREENER")
    print(f"  {now.strftime('%A, %d %b %Y   %H:%M IST')}")
    print(f"  Universe  : {len(TICKERS)} stocks")
    print(f"  Capital   : Rs.{CAPITAL_OWN:,}  |  MIS {MIS_LEVERAGE}x  |  "
          f"Max exposure Rs.{MAX_EXPOSURE:,}")
    print(f"  Risk cap  : Rs.{MAX_RISK_INR}  |  Min R:R  {MIN_RR}:1  |  "
          f"Min score  {MIN_SCORE}/7")
    print(SEP)
    print()


def print_no_trade() -> None:
    print()
    print(SEP)
    print()
    print("      *** NO TRADE TODAY ***")
    print()
    print(f"  No setup passed:  score >= {MIN_SCORE}  AND  R:R >= {MIN_RR}:1")
    print()
    print("  Sit on hands.  Wait for a cleaner day.")
    print()
    print(SEP)
    print()


def print_pick(b: dict, runners_up: list, skipped: list, now: datetime) -> None:
    print()
    print(SEP)
    print(f"  >> BEST SETUP :  {b['sym']}  --  {b['direction']}")
    print(SEP)
    print()

    print(f"  Ticker       : {b['ticker']}")
    print(f"  Direction    : {b['direction']}")
    print(f"  Setup        : {b['setup_name']}")

    # Wrap signals over two lines if long
    sigs = b["reasons"]
    if sum(len(r) for r in sigs) + 3 * len(sigs) > 50:
        mid = max(1, len(sigs) // 2)
        print(f"  Signals      : {' | '.join(sigs[:mid])}")
        print(f"               : {' | '.join(sigs[mid:])}")
    else:
        print(f"  Signals      : {' | '.join(sigs)}")

    print()
    print(f"  Entry zone   : Rs.{b['entry']:.2f}   (limit order, +/-0.2% tolerance)")
    print(f"  Stop loss    : Rs.{b['stop']:.2f}   (hard stop -- do NOT widen)")
    print(f"  Target       : Rs.{b['target']:.2f}")
    print(f"  R : R        : {b['rr']:.2f} : 1")
    print()
    print(f"  Qty          : {b['qty']} shares")
    print(f"  Exposure     : Rs.{b['exposure']:>10,.0f}  "
          f"(of Rs.{MAX_EXPOSURE:,} MIS limit)")
    print(f"  Max loss     : Rs.{b['max_loss']:>10,.0f}  "
          f"(of Rs.{MAX_RISK_INR:,} cap)")
    print(f"  Expected Rs. : Rs.{b['expected_gain']:>10,.0f}  at target")
    print()
    print(f"  RSI(14)      : {b['rsi']:.1f}")
    print(f"  ATR(14)      : Rs.{b['atr']:.2f}")
    print(f"  Prev VWAP    : Rs.{b['prev_vwap']:.2f}")
    print(f"  PD High      : Rs.{b['pd_hi']:.2f}   PD Low : Rs.{b['pd_lo']:.2f}")
    print()
    print(f"  Invalidation : Exit immediately if {b['inv_cond']}.")
    print()

    if runners_up:
        print("  Runners-up (did not select):")
        for c in runners_up[:3]:
            print(f"    {c['sym']:<14} {c['direction']:<5}  "
                  f"score={c['score']}  R:R={c['rr']:.1f}  "
                  f"entry=Rs.{c['entry']:.2f}")
        print()

    if skipped:
        names = ", ".join(s for s, _ in skipped[:8])
        more  = f"  (+{len(skipped) - 8} more)" if len(skipped) > 8 else ""
        print(f"  Skipped      : {names}{more}  [data unavailable]")
        print()

    print(BAR)
    print(f"  Generated    : {now.strftime('%Y-%m-%d %H:%M:%S IST')}")
    print("  DATA NOTE    : yfinance EOD prices; may lag 15-20 min intraday.")
    print("  WARNING      : This is a pre-market SCREEN, not a live signal.")
    print("  !! ACTION    : CONFIRM SETUP ON LIVE CHART BEFORE ANY ORDER !!")
    print(BAR)

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    now = datetime.now(IST)
    print_header(now)
    print(f"  Scanning {len(TICKERS)} tickers ...")
    print()

    candidates: list  = []
    skipped:    list  = []

    for ticker in TICKERS:
        sym = ticker.replace(".NS", "")
        try:
            daily, intraday = fetch_data(ticker)
            result = analyze(ticker, daily, intraday)
            if result:
                candidates.append(result)
                print(f"  OK  {sym:<14}  score={result['score']}  "
                      f"{result['direction']:<5}  R:R={result['rr']:.1f}  "
                      f"entry=Rs.{result['entry']:.2f}")
            else:
                print(f"  --  {sym:<14}  no qualifying setup")
        except Exception as exc:
            skipped.append((sym, str(exc)))
            short_err = str(exc)[:55]
            print(f"  !!  {sym:<14}  SKIP: {short_err}")

    print()

    if not candidates:
        print_no_trade()
        if skipped:
            print(f"  Note: {len(skipped)} ticker(s) had data issues and were excluded.\n")
        return

    ranked     = sorted(candidates, key=lambda x: (x["score"], x["rr"]), reverse=True)
    best       = ranked[0]
    runners_up = ranked[1:]

    print_pick(best, runners_up, skipped, now)


if __name__ == "__main__":
    main()
