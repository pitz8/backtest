"""
bot_exporter.py
Generates a self-contained Python trading bot from a StrategyConfig.

The exported bot:
  - Connects to Binance via ccxt
  - Fetches live candles on both timeframes
  - Computes all indicators (RSI, MACD, BB, EMA, StochRSI, ADX, OBV, Golden/Death Cross)
  - Scores signals identically to the backtester
  - Opens LONG / SHORT positions via market orders
  - Monitors open positions every candle and closes at TP / SL (or partial TP)
  - Logs every action to a timestamped log file
  - Runs in a continuous loop (configurable interval)
"""

from __future__ import annotations
from dataclasses import dataclass
from backtest import StrategyConfig, DirectionConfig
from data import HTF_MAP
from datetime import datetime


# ─────────────────────────────────────────────────────────────────────────────
# Main export entry-point
# ─────────────────────────────────────────────────────────────────────────────
def export_bot(
    cfg: StrategyConfig,
    symbol: str,
    primary_tf: str,
    filename: str | None = None,
) -> str:
    """
    Render the bot source code as a string.
    If filename is given, also writes it to disk.
    Returns the source code string.
    """
    code = _render_bot(cfg, symbol, primary_tf)
    if filename:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(code)
    return code


# ─────────────────────────────────────────────────────────────────────────────
# Code renderer
# ─────────────────────────────────────────────────────────────────────────────
def _render_bot(cfg: StrategyConfig, symbol: str, primary_tf: str) -> str:
    htf = HTF_MAP.get(primary_tf, "4h")
    asset_short = symbol.split("/")[0]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    L = cfg.long
    S = cfg.short

    def _tp_sl_comment(d: DirectionConfig, label: str) -> str:
        if d.use_atr_for_tp_sl:
            return (f"# {label}: TP = {d.atr_tp_multiplier}x ATR, "
                    f"SL = {d.atr_sl_multiplier}x ATR")
        return (f"# {label}: TP = {d.fixed_tp_pct}%, SL = {d.fixed_sl_pct}%")

    code = f'''\
#!/usr/bin/env python3
"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  AUTO-GENERATED TRADING BOT
  Symbol    : {symbol}
  Primary TF: {primary_tf}   Confirmation TF: {htf}
  Generated : {now}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

DISCLAIMER:
  This bot was auto-generated from a backtester config.
  NEVER run with real funds without thorough testing.
  Always use a testnet / paper trading account first.

REQUIREMENTS:
  pip install ccxt pandas numpy

USAGE:
  1. Set your API keys in the CONFIG section below.
  2. Set DRY_RUN = True for paper trading (no real orders).
  3. Run: python {asset_short.lower()}_bot.py
"""

import ccxt
import pandas as pd
import numpy as np
import time
import logging
import json
import os
from datetime import datetime, timezone
from typing import Optional

# ─────────────────────────────────────────────────────
# CONFIG  ← Edit this section
# ─────────────────────────────────────────────────────
API_KEY    = "YOUR_API_KEY_HERE"
API_SECRET = "YOUR_API_SECRET_HERE"
SYMBOL     = "{symbol}"
PRIMARY_TF = "{primary_tf}"
CONFIRM_TF = "{htf}"

DRY_RUN    = True          # True = no real orders placed
LEVERAGE   = 1             # Set > 1 for futures margin
TRADE_SIZE = {cfg.trade_size_eth}   # {asset_short} per trade
MAX_CONCURRENT = {cfg.max_concurrent_trades}

# State file — persists open positions across restarts
STATE_FILE = "bot_state.json"

# How many candles to fetch for indicator warmup
WARMUP_CANDLES = 300

# ─────────────────────────────────────────────────────
# STRATEGY PARAMETERS
# ─────────────────────────────────────────────────────

# ── Shared indicator settings ──────────────────────
MACD_FAST      = {cfg.macd_fast}
MACD_SLOW      = {cfg.macd_slow}
MACD_SIGNAL    = {cfg.macd_signal}
BB_PERIOD      = {cfg.bb_period}
BB_STD         = {cfg.bb_std}
EMA_FAST       = {cfg.ema_fast}
EMA_SLOW       = {cfg.ema_slow}
CROSS_EMA_FAST = {cfg.cross_ema_fast}   # Golden/Death cross EMA fast
CROSS_EMA_SLOW = {cfg.cross_ema_slow}   # Golden/Death cross EMA slow
ATR_PERIOD     = {cfg.atr_period}
VOLUME_MULT    = {cfg.volume_multiplier}
REQUIRE_VOL    = {cfg.require_volume_spike}

# ── LONG parameters ────────────────────────────────
{_tp_sl_comment(L, "LONG")}
LONG_RSI_P_THRESHOLD   = {L.rsi_primary_threshold}   # RSI primary TF < this → bullish
LONG_RSI_H_THRESHOLD   = {L.rsi_htf_threshold}   # RSI confirm TF < this → bullish
LONG_SRSI_THRESHOLD    = {L.stoch_rsi_threshold}   # Stoch RSI < this → bullish
LONG_ADX_MIN           = {L.adx_min}
LONG_MIN_SCORE         = {L.min_signal_score}
LONG_USE_ATR           = {L.use_atr_for_tp_sl}
LONG_ATR_TP            = {L.atr_tp_multiplier}
LONG_ATR_SL            = {L.atr_sl_multiplier}
LONG_FIXED_TP_PCT      = {L.fixed_tp_pct}
LONG_FIXED_SL_PCT      = {L.fixed_sl_pct}
LONG_USE_PARTIAL_TP    = {L.use_partial_tp}
LONG_PARTIAL_PCT       = {L.partial_tp_pct}
LONG_PARTIAL_ATR_MULT  = {L.partial_tp_multiplier}
LONG_MOVE_SL_TO_ENTRY  = {L.move_sl_to_entry}
LONG_REQ_GOLDEN_CROSS  = {L.require_golden_cross}
LONG_CROSS_LOOKBACK    = {L.cross_lookback}

# ── SHORT parameters ───────────────────────────────
{_tp_sl_comment(S, "SHORT")}
SHORT_RSI_P_THRESHOLD  = {S.rsi_primary_threshold}   # RSI primary TF > this → bearish
SHORT_RSI_H_THRESHOLD  = {S.rsi_htf_threshold}   # RSI confirm TF > this → bearish
SHORT_SRSI_THRESHOLD   = {S.stoch_rsi_threshold}   # Stoch RSI > this → bearish
SHORT_ADX_MIN          = {S.adx_min}
SHORT_MIN_SCORE        = {S.min_signal_score}
SHORT_USE_ATR          = {S.use_atr_for_tp_sl}
SHORT_ATR_TP           = {S.atr_tp_multiplier}
SHORT_ATR_SL           = {S.atr_sl_multiplier}
SHORT_FIXED_TP_PCT     = {S.fixed_tp_pct}
SHORT_FIXED_SL_PCT     = {S.fixed_sl_pct}
SHORT_USE_PARTIAL_TP   = {S.use_partial_tp}
SHORT_PARTIAL_PCT      = {S.partial_tp_pct}
SHORT_PARTIAL_ATR_MULT = {S.partial_tp_multiplier}
SHORT_MOVE_SL_TO_ENTRY = {S.move_sl_to_entry}
SHORT_REQ_DEATH_CROSS  = {S.require_death_cross}
SHORT_CROSS_LOOKBACK   = {S.cross_lookback}


# ─────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────
log_file = f"bot_{{datetime.now().strftime('%Y%m%d_%H%M%S')}}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("TradingBot")


# ─────────────────────────────────────────────────────
# STATE  (open positions)
# ─────────────────────────────────────────────────────
def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    return {{"open_positions": []}}

def save_state(state: dict):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


# ─────────────────────────────────────────────────────
# EXCHANGE
# ─────────────────────────────────────────────────────
def make_exchange() -> ccxt.Exchange:
    ex = ccxt.binance({{
        "apiKey":    API_KEY,
        "secret":    API_SECRET,
        "enableRateLimit": True,
        "options":   {{"defaultType": "spot"}},  # Change to "future" for perpetuals
    }})
    ex.load_markets()
    return ex


# ─────────────────────────────────────────────────────
# DATA FETCHING
# ─────────────────────────────────────────────────────
def fetch_ohlcv(ex: ccxt.Exchange, symbol: str, tf: str, limit: int = 300) -> pd.DataFrame:
    raw = ex.fetch_ohlcv(symbol, tf, limit=limit)
    df  = pd.DataFrame(raw, columns=["timestamp","open","high","low","close","volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.sort_values("timestamp").reset_index(drop=True)


# ─────────────────────────────────────────────────────
# INDICATORS  (matches backtester exactly)
# ─────────────────────────────────────────────────────
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]

    # RSI
    delta    = close.diff()
    avg_gain = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(com=13, adjust=False).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # MACD
    ef = close.ewm(span=MACD_FAST,   adjust=False).mean()
    es = close.ewm(span=MACD_SLOW,   adjust=False).mean()
    df["macd"]        = ef - es
    df["macd_signal"] = df["macd"].ewm(span=MACD_SIGNAL, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    # Bollinger Bands
    df["bb_mid"]   = close.rolling(BB_PERIOD).mean()
    bb_s           = close.rolling(BB_PERIOD).std()
    df["bb_upper"] = df["bb_mid"] + BB_STD * bb_s
    df["bb_lower"] = df["bb_mid"] - BB_STD * bb_s
    df["bb_pct"]   = (close - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])

    # EMAs
    df["ema_fast"]       = close.ewm(span=EMA_FAST,       adjust=False).mean()
    df["ema_slow"]       = close.ewm(span=EMA_SLOW,       adjust=False).mean()
    df["cross_ema_fast"] = close.ewm(span=CROSS_EMA_FAST, adjust=False).mean()
    df["cross_ema_slow"] = close.ewm(span=CROSS_EMA_SLOW, adjust=False).mean()

    # Golden / Death Cross regime
    pf = df["cross_ema_fast"].shift(1)
    ps = df["cross_ema_slow"].shift(1)
    df["golden_cross_event"] = (pf <= ps) & (df["cross_ema_fast"] > df["cross_ema_slow"])
    df["death_cross_event"]  = (pf >= ps) & (df["cross_ema_fast"] < df["cross_ema_slow"])

    regime, current, candles_g, candles_d, cg, cd = [], 0, [], [], np.nan, np.nan
    for i in range(len(df)):
        if df["golden_cross_event"].iloc[i]:
            current = 1; cg = 0
        elif df["death_cross_event"].iloc[i]:
            current = -1; cd = 0
        regime.append(current)
        candles_g.append(cg if not np.isnan(cg) else np.nan)
        candles_d.append(cd if not np.isnan(cd) else np.nan)
        if not np.isnan(cg): cg += 1
        if not np.isnan(cd): cd += 1
    df["cross_regime"]         = regime
    df["candles_since_golden"] = candles_g
    df["candles_since_death"]  = candles_d

    # ATR
    tr = pd.concat([high-low,(high-close.shift()).abs(),(low-close.shift()).abs()],axis=1).max(axis=1)
    df["atr"] = tr.rolling(ATR_PERIOD).mean()

    # Volume
    df["volume_ma"]    = volume.rolling(20).mean()
    df["volume_spike"] = volume > (df["volume_ma"] * VOLUME_MULT)

    # Stochastic RSI
    rsi = df["rsi"]
    df["stoch_rsi"] = ((rsi - rsi.rolling(14).min()) /
                       (rsi.rolling(14).max() - rsi.rolling(14).min()).replace(0,np.nan)) * 100

    # ADX
    plus_dm  = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    pm = plus_dm < minus_dm;   plus_dm[pm]  = 0
    mm = minus_dm <= plus_dm;  minus_dm[mm] = 0
    atr_adx = tr.ewm(span=14,adjust=False).mean()
    pdi = 100 * plus_dm.ewm(span=14,adjust=False).mean() / atr_adx
    mdi = 100 * minus_dm.ewm(span=14,adjust=False).mean() / atr_adx
    dx  = (abs(pdi - mdi) / (pdi + mdi).replace(0,np.nan)) * 100
    df["adx"] = dx.ewm(span=14,adjust=False).mean()

    # OBV
    obv_d = np.where(close>close.shift(),1,np.where(close<close.shift(),-1,0))
    df["obv"]     = (volume * obv_d).cumsum()
    df["obv_ema"] = df["obv"].ewm(span=20,adjust=False).mean()

    return df


# ─────────────────────────────────────────────────────
# SIGNAL SCORING  (mirrors backtester score_signal)
# ─────────────────────────────────────────────────────
def score_signal(row_p: pd.Series, row_h: pd.Series) -> tuple[float, float, str]:
    long_score = short_score = 0.0
    signals = []

    def na(v): return pd.isna(v) if not isinstance(v, bool) else False

    rsi_p = row_p.get("rsi")
    if not na(rsi_p):
        if rsi_p < LONG_RSI_P_THRESHOLD:
            long_score  += 2.0; signals.append(f"RSI_P oversold({{rsi_p:.1f}})")
        if rsi_p > SHORT_RSI_P_THRESHOLD:
            short_score += 2.0; signals.append(f"RSI_P overbought({{rsi_p:.1f}})")

    rsi_h = row_h.get("rsi")
    if not na(rsi_h):
        if rsi_h < LONG_RSI_H_THRESHOLD:
            long_score  += 2.0; signals.append(f"RSI_H oversold({{rsi_h:.1f}})")
        if rsi_h > SHORT_RSI_H_THRESHOLD:
            short_score += 2.0; signals.append(f"RSI_H overbought({{rsi_h:.1f}})")

    hist_p = row_p.get("macd_hist")
    if not na(hist_p):
        if hist_p > 0 and row_p.get("macd",0) > row_p.get("macd_signal",0):
            long_score  += 1.5; signals.append("MACD_P bullish")
        elif hist_p < 0 and row_p.get("macd",0) < row_p.get("macd_signal",0):
            short_score += 1.5; signals.append("MACD_P bearish")

    hist_h = row_h.get("macd_hist")
    if not na(hist_h):
        if hist_h > 0:
            long_score  += 1.5; signals.append("MACD_H bullish")
        elif hist_h < 0:
            short_score += 1.5; signals.append("MACD_H bearish")

    bbp = row_p.get("bb_pct")
    if not na(bbp):
        if bbp < 0.2:
            long_score  += 1.0; signals.append("BB lower band")
        elif bbp > 0.8:
            short_score += 1.0; signals.append("BB upper band")

    ef, es = row_p.get("ema_fast"), row_p.get("ema_slow")
    if not na(ef) and not na(es):
        if ef > es:
            long_score  += 1.0; signals.append("EMA signal bullish")
        else:
            short_score += 1.0; signals.append("EMA signal bearish")

    srsi = row_p.get("stoch_rsi")
    if not na(srsi):
        if srsi < LONG_SRSI_THRESHOLD:
            long_score  += 1.0; signals.append(f"StochRSI oversold({{srsi:.1f}})")
        if srsi > SHORT_SRSI_THRESHOLD:
            short_score += 1.0; signals.append(f"StochRSI overbought({{srsi:.1f}})")

    obv, obv_e = row_p.get("obv"), row_p.get("obv_ema")
    if not na(obv) and not na(obv_e):
        if obv > obv_e:
            long_score  += 0.5; signals.append("OBV bullish")
        else:
            short_score += 0.5; signals.append("OBV bearish")

    if REQUIRE_VOL and row_p.get("volume_spike", False):
        long_score += 0.5; short_score += 0.5; signals.append("Volume spike")

    adx = row_p.get("adx")
    if not na(adx):
        if adx < LONG_ADX_MIN:  long_score  *= 0.5
        if adx < SHORT_ADX_MIN: short_score *= 0.5

    # Golden / Death Cross
    regime = row_p.get("cross_regime", 0)
    csg    = row_p.get("candles_since_golden", np.nan)
    csd    = row_p.get("candles_since_death",  np.nan)

    if regime == 1:
        long_score += 2.0
        label = "Golden Cross regime"
        if not na(csg) and csg <= LONG_CROSS_LOOKBACK:
            long_score += 1.0; label = f"Golden Cross FRESH({{int(csg)}}c)"
        signals.append(label)
    elif regime == -1:
        short_score += 2.0
        label = "Death Cross regime"
        if not na(csd) and csd <= SHORT_CROSS_LOOKBACK:
            short_score += 1.0; label = f"Death Cross FRESH({{int(csd)}}c)"
        signals.append(label)

    regime_h = row_h.get("cross_regime", 0)
    if regime_h == 1:
        long_score  += 1.0; signals.append("HTF Golden Cross")
    elif regime_h == -1:
        short_score += 1.0; signals.append("HTF Death Cross")

    if LONG_REQ_GOLDEN_CROSS  and regime != 1:  long_score  = 0.0
    if SHORT_REQ_DEATH_CROSS  and regime != -1: short_score = 0.0

    return long_score, short_score, " | ".join(signals)


# ─────────────────────────────────────────────────────
# TP / SL CALCULATION
# ─────────────────────────────────────────────────────
def calc_levels(entry: float, direction: str, atr: float) -> tuple[float, float, Optional[float]]:
    if direction == "LONG":
        if LONG_USE_ATR:
            tp_d  = atr * LONG_ATR_TP
            sl_d  = atr * LONG_ATR_SL
            ptp_d = atr * LONG_PARTIAL_ATR_MULT
        else:
            tp_d  = entry * LONG_FIXED_TP_PCT  / 100
            sl_d  = entry * LONG_FIXED_SL_PCT  / 100
            ptp_d = entry * LONG_FIXED_TP_PCT  / 200
        tp  = entry + tp_d
        sl  = entry - sl_d
        ptp = (entry + ptp_d) if LONG_USE_PARTIAL_TP else None
    else:
        if SHORT_USE_ATR:
            tp_d  = atr * SHORT_ATR_TP
            sl_d  = atr * SHORT_ATR_SL
            ptp_d = atr * SHORT_PARTIAL_ATR_MULT
        else:
            tp_d  = entry * SHORT_FIXED_TP_PCT  / 100
            sl_d  = entry * SHORT_FIXED_SL_PCT  / 100
            ptp_d = entry * SHORT_FIXED_TP_PCT  / 200
        tp  = entry - tp_d
        sl  = entry + sl_d
        ptp = (entry - ptp_d) if SHORT_USE_PARTIAL_TP else None
    return tp, sl, ptp


# ─────────────────────────────────────────────────────
# ORDER HELPERS
# ─────────────────────────────────────────────────────
def place_order(ex, symbol, side, size, dry_run=DRY_RUN):
    if dry_run:
        log.info(f"[DRY RUN] {{side.upper()}} {{size}} {{symbol}}")
        return {{"id": f"dry_{{int(time.time())}}", "price": None, "status": "dry_run"}}
    try:
        order = ex.create_market_order(symbol, side, size)
        log.info(f"Order placed: {{side}} {{size}} {{symbol}} — id={{order['id']}}")
        return order
    except Exception as e:
        log.error(f"Order failed: {{e}}")
        return None


# ─────────────────────────────────────────────────────
# POSITION MONITOR  (called every loop tick)
# ─────────────────────────────────────────────────────
def monitor_positions(state: dict, latest_candle: pd.Series, ex) -> dict:
    """
    Check open positions against the latest closed candle.
    Uses high/low to detect TP/SL hits — same logic as backtester.
    """
    high  = latest_candle["high"]
    low   = latest_candle["low"]
    close = latest_candle["close"]
    ts    = str(latest_candle["timestamp"])

    still_open = []
    for pos in state["open_positions"]:
        direction = pos["direction"]
        tp        = pos["tp"]
        sl        = pos["sl"]
        ptp       = pos.get("partial_tp")
        entry     = pos["entry_price"]
        size      = pos["remaining_size"]
        ptp_done  = pos.get("partial_tp_executed", False)

        # ── Partial TP ──────────────────────────────────────────────────────
        if not ptp_done and ptp is not None:
            ptp_hit = (direction=="LONG" and high >= ptp) or (direction=="SHORT" and low <= ptp)
            if ptp_hit:
                partial_size = pos["size"] * (
                    LONG_PARTIAL_PCT if direction=="LONG" else SHORT_PARTIAL_PCT) / 100
                log.info(f"Partial TP hit @ {{ptp:.4f}} — closing {{partial_size:.4f}} {{SYMBOL}}")
                place_order(ex, SYMBOL, "sell" if direction=="LONG" else "buy", partial_size)
                pos["partial_tp_executed"] = True
                pos["remaining_size"]      = pos["size"] - partial_size
                if (LONG_MOVE_SL_TO_ENTRY if direction=="LONG" else SHORT_MOVE_SL_TO_ENTRY):
                    pos["sl"] = entry
                    sl = entry
                    log.info(f"SL moved to entry: {{entry:.4f}}")
                size = pos["remaining_size"]

        # ── Re-read SL (may have moved to entry above) ───────────────────────
        sl    = pos["sl"]
        sl_hit = (direction=="LONG" and low <= sl) or (direction=="SHORT" and high >= sl)
        tp_hit = (direction=="LONG" and high >= tp) or (direction=="SHORT" and low <= tp)

        if sl_hit and tp_hit:
            # Conservative: assume SL hit first
            pnl = (sl - entry) * size if direction=="LONG" else (entry - sl) * size
            log.warning(f"SL+TP both hit (SL priority): {{direction}} closed @ {{sl:.4f}}  PnL={{pnl:+.4f}} USD")
            place_order(ex, SYMBOL, "sell" if direction=="LONG" else "buy", size)
            pos["status"] = "closed_sl"; pos["exit"] = sl; pos["exit_time"] = ts
        elif sl_hit:
            pnl = (sl - entry) * size if direction=="LONG" else (entry - sl) * size
            log.warning(f"SL hit: {{direction}} closed @ {{sl:.4f}}  PnL={{pnl:+.4f}} USD")
            place_order(ex, SYMBOL, "sell" if direction=="LONG" else "buy", size)
            pos["status"] = "closed_sl"; pos["exit"] = sl; pos["exit_time"] = ts
        elif tp_hit:
            pnl = (tp - entry) * size if direction=="LONG" else (entry - tp) * size
            log.info(f"TP hit: {{direction}} closed @ {{tp:.4f}}  PnL={{pnl:+.4f}} USD")
            place_order(ex, SYMBOL, "sell" if direction=="LONG" else "buy", size)
            pos["status"] = "closed_tp"; pos["exit"] = tp; pos["exit_time"] = ts
        else:
            unreal = (close - entry)*size if direction=="LONG" else (entry - close)*size
            log.debug(f"Position open: {{direction}} entry={{entry:.4f}} "
                       f"TP={{tp:.4f}} SL={{sl:.4f}} unrealised={{unreal:+.4f}}")
            still_open.append(pos)

    state["open_positions"] = still_open
    return state


# ─────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────
def run():
    log.info("━" * 52)
    log.info(f"  Bot starting  —  {{SYMBOL}}  {{PRIMARY_TF}}/{{CONFIRM_TF}}")
    log.info(f"  DRY_RUN = {{DRY_RUN}}")
    log.info("━" * 52)

    ex    = make_exchange()
    state = load_state()

    # Seconds per primary candle (approximate — bot waits for candle close)
    tf_seconds = {{"1m":60,"3m":180,"5m":300,"15m":900,"30m":1800,
                   "1h":3600,"2h":7200,"4h":14400,"6h":21600,"1d":86400}}
    sleep_secs = tf_seconds.get(PRIMARY_TF, 3600)

    while True:
        try:
            log.info("── Fetching candles ──────────────────────────────")
            df_p = fetch_ohlcv(ex, SYMBOL, PRIMARY_TF, limit=WARMUP_CANDLES)
            df_h = fetch_ohlcv(ex, SYMBOL, CONFIRM_TF, limit=WARMUP_CANDLES)
            df_p = compute_indicators(df_p)
            df_h = compute_indicators(df_h)

            # Latest CLOSED candle (second-to-last row to avoid incomplete candle)
            row_p = df_p.iloc[-2]
            # Match confirm TF candle
            ts_p  = row_p["timestamp"]
            row_h = df_h[df_h["timestamp"] <= ts_p].iloc[-1]

            log.info(f"Candle: {{row_p['timestamp']}}  close={{row_p['close']:.4f}}")

            # ── Monitor existing positions ────────────────────────────────────
            state = monitor_positions(state, row_p, ex)
            save_state(state)

            n_open = len(state["open_positions"])
            log.info(f"Open positions: {{n_open}} / {{MAX_CONCURRENT}}")

            # ── Evaluate new signals ──────────────────────────────────────────
            if n_open < MAX_CONCURRENT:
                long_score, short_score, signals_desc = score_signal(row_p, row_h)
                log.info(f"Signal scores — LONG: {{long_score:.1f}}  SHORT: {{short_score:.1f}}")
                log.info(f"Signals: {{signals_desc}}")

                current_price = row_p["close"]
                atr = row_p.get("atr", current_price * 0.01)
                if pd.isna(atr) or atr == 0:
                    atr = current_price * 0.01

                if long_score >= LONG_MIN_SCORE and long_score > short_score:
                    tp, sl, ptp = calc_levels(current_price, "LONG", atr)
                    log.info(f"LONG signal — entry={{current_price:.4f}} TP={{tp:.4f}} SL={{sl:.4f}}")
                    order = place_order(ex, SYMBOL, "buy", TRADE_SIZE)
                    if order:
                        pos = {{
                            "id": order.get("id"), "direction": "LONG",
                            "entry_price": current_price, "entry_time": str(row_p["timestamp"]),
                            "size": TRADE_SIZE, "remaining_size": TRADE_SIZE,
                            "tp": tp, "sl": sl, "partial_tp": ptp,
                            "partial_tp_executed": False, "signal_score": round(long_score, 2),
                            "signals": signals_desc, "status": "open",
                        }}
                        state["open_positions"].append(pos)
                        save_state(state)

                elif short_score >= SHORT_MIN_SCORE and short_score > long_score:
                    tp, sl, ptp = calc_levels(current_price, "SHORT", atr)
                    log.info(f"SHORT signal — entry={{current_price:.4f}} TP={{tp:.4f}} SL={{sl:.4f}}")
                    order = place_order(ex, SYMBOL, "sell", TRADE_SIZE)
                    if order:
                        pos = {{
                            "id": order.get("id"), "direction": "SHORT",
                            "entry_price": current_price, "entry_time": str(row_p["timestamp"]),
                            "size": TRADE_SIZE, "remaining_size": TRADE_SIZE,
                            "tp": tp, "sl": sl, "partial_tp": ptp,
                            "partial_tp_executed": False, "signal_score": round(short_score, 2),
                            "signals": signals_desc, "status": "open",
                        }}
                        state["open_positions"].append(pos)
                        save_state(state)
                else:
                    log.info("No entry signal this candle.")

        except KeyboardInterrupt:
            log.info("Bot stopped by user.")
            save_state(state)
            break
        except Exception as e:
            log.error(f"Unexpected error: {{e}}", exc_info=True)

        log.info(f"Sleeping {{sleep_secs}}s until next candle…")
        time.sleep(sleep_secs)


if __name__ == "__main__":
    run()
'''
    return code
