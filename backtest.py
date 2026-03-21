"""
Crypto Strategy Backtester — Core Engine
- Fully split LONG vs SHORT configuration (TP/SL, signal thresholds, partial TP)
- Golden Cross / Death Cross detection (primary & higher TF, 50/200 and fast/slow EMA)
- All original signals preserved
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from enum import Enum
import warnings
warnings.filterwarnings('ignore')


class TradeDirection(Enum):
    LONG  = "LONG"
    SHORT = "SHORT"


class TradeStatus(Enum):
    OPEN             = "OPEN"
    CLOSED_TP        = "TP"
    CLOSED_SL        = "SL"
    CLOSED_PARTIAL_TP = "PARTIAL_TP"
    CLOSED_MANUAL    = "MANUAL"


# ─────────────────────────────────────────────────────────────────────────────
# Per-direction sub-config
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class DirectionConfig:
    """All parameters that differ between LONG and SHORT trades."""

    # ── Entry signal thresholds ──────────────────────────────────────────────
    # RSI primary TF
    rsi_primary_threshold: float = 35.0   # < this for LONG, > for SHORT
    # RSI higher TF
    rsi_htf_threshold: float = 40.0       # < this for LONG, > for SHORT

    # Stochastic RSI primary TF
    stoch_rsi_threshold: float = 20.0     # < this for LONG, > for SHORT

    # Minimum signal score required to open this direction
    min_signal_score: float = 4.0

    # ── TP / SL ──────────────────────────────────────────────────────────────
    use_atr_for_tp_sl: bool = True

    # ATR-based
    atr_tp_multiplier: float = 2.0
    atr_sl_multiplier: float = 1.0

    # Fixed %
    fixed_tp_pct: float = 3.0
    fixed_sl_pct: float = 1.5

    # ── Partial TP ───────────────────────────────────────────────────────────
    use_partial_tp: bool = True
    partial_tp_pct: float = 50.0          # % of position to close
    partial_tp_multiplier: float = 1.0    # ATR multiplier for partial TP level
    move_sl_to_entry: bool = True

    # ── Cross filters ────────────────────────────────────────────────────────
    # Golden Cross required to LONG (50 EMA crosses above 200 EMA)
    require_golden_cross: bool = False
    # Death Cross required to SHORT
    require_death_cross: bool = False
    # Require fresh cross (within N candles)
    cross_lookback: int = 50

    # ── ADX ──────────────────────────────────────────────────────────────────
    adx_min: float = 20.0


@dataclass
class StrategyConfig:
    # Trade sizing
    trade_size_eth: float = 1.0

    # ── Per-direction configs ─────────────────────────────────────────────────
    long:  DirectionConfig = field(default_factory=lambda: DirectionConfig(
        rsi_primary_threshold=35.0,
        rsi_htf_threshold=40.0,
        stoch_rsi_threshold=20.0,
        min_signal_score=4.0,
        atr_tp_multiplier=2.0,
        atr_sl_multiplier=1.0,
        fixed_tp_pct=3.0,
        fixed_sl_pct=1.5,
        use_partial_tp=True,
        partial_tp_pct=50.0,
        partial_tp_multiplier=1.0,
        move_sl_to_entry=True,
        require_golden_cross=False,
        require_death_cross=False,
        cross_lookback=50,
        adx_min=20.0,
    ))
    short: DirectionConfig = field(default_factory=lambda: DirectionConfig(
        rsi_primary_threshold=65.0,
        rsi_htf_threshold=60.0,
        stoch_rsi_threshold=80.0,
        min_signal_score=4.0,
        atr_tp_multiplier=1.8,
        atr_sl_multiplier=1.0,
        fixed_tp_pct=2.5,
        fixed_sl_pct=1.5,
        use_partial_tp=True,
        partial_tp_pct=50.0,
        partial_tp_multiplier=1.0,
        move_sl_to_entry=True,
        require_golden_cross=False,
        require_death_cross=False,
        cross_lookback=50,
        adx_min=20.0,
    ))

    # ── Shared indicator settings ─────────────────────────────────────────────
    macd_fast:   int = 12
    macd_slow:   int = 26
    macd_signal: int = 9

    bb_period: int   = 20
    bb_std:    float = 2.0

    # Fast/Slow EMAs for signal scoring (and cross detection)
    ema_fast: int = 9
    ema_slow: int = 21

    # Cross EMAs (Golden/Death cross)
    cross_ema_fast: int = 50    # Golden = fast crosses above slow
    cross_ema_slow: int = 200

    volume_multiplier: float = 1.5
    require_volume_spike: bool = False

    atr_period: int = 14

    stoch_rsi_period: int = 14
    adx_period:       int = 14

    max_concurrent_trades: int = 3


# ─────────────────────────────────────────────────────────────────────────────
# Trade object
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Trade:
    id: int
    direction: TradeDirection
    entry_price: float
    entry_time: pd.Timestamp
    size_eth: float
    tp_price: float
    sl_price: float
    partial_tp_price: Optional[float] = None
    partial_tp_pct:   float = 0.0
    move_sl_to_entry: bool  = False

    exit_price: Optional[float]      = None
    exit_time:  Optional[pd.Timestamp] = None
    status: TradeStatus = TradeStatus.OPEN

    partial_tp_executed:  bool = False
    partial_exit_price:   Optional[float]      = None
    partial_exit_time:    Optional[pd.Timestamp] = None

    pnl_usd:  float = 0.0
    pnl_pct:  float = 0.0
    signal_score:      float = 0.0
    signals_triggered: str   = ""
    duration_hours:    float = 0.0
    remaining_size_eth: float = 0.0

    def __post_init__(self):
        self.remaining_size_eth = self.size_eth

    def calculate_pnl(self, price: float, size: float = None) -> float:
        if size is None:
            size = self.size_eth
        if self.direction == TradeDirection.LONG:
            return (price - self.entry_price) * size
        return (self.entry_price - price) * size

    def close(self, price: float, time: pd.Timestamp, status: TradeStatus):
        self.exit_price = price
        self.exit_time  = time
        self.status     = status
        self.duration_hours = (time - self.entry_time).total_seconds() / 3600

        partial_pnl = 0.0
        if self.partial_tp_executed and self.partial_exit_price:
            partial_size = self.size_eth * (self.partial_tp_pct / 100)
            partial_pnl  = self.calculate_pnl(self.partial_exit_price, partial_size)

        self.pnl_usd = partial_pnl + self.calculate_pnl(price, self.remaining_size_eth)
        self.pnl_pct = (self.pnl_usd / (self.entry_price * self.size_eth)) * 100


# ─────────────────────────────────────────────────────────────────────────────
# Indicator computation
# ─────────────────────────────────────────────────────────────────────────────
def compute_indicators(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    close  = df['close']
    high   = df['high']
    low    = df['low']
    volume = df['volume']

    # ── RSI ──────────────────────────────────────────────────────────────────
    delta    = close.diff()
    avg_gain = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(com=13, adjust=False).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))

    # ── MACD ─────────────────────────────────────────────────────────────────
    ema_f = close.ewm(span=cfg.macd_fast,   adjust=False).mean()
    ema_s = close.ewm(span=cfg.macd_slow,   adjust=False).mean()
    df['macd']        = ema_f - ema_s
    df['macd_signal'] = df['macd'].ewm(span=cfg.macd_signal, adjust=False).mean()
    df['macd_hist']   = df['macd'] - df['macd_signal']

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    df['bb_mid']   = close.rolling(cfg.bb_period).mean()
    bb_std         = close.rolling(cfg.bb_period).std()
    df['bb_upper'] = df['bb_mid'] + cfg.bb_std * bb_std
    df['bb_lower'] = df['bb_mid'] - cfg.bb_std * bb_std
    df['bb_pct']   = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

    # ── Signal EMAs (fast/slow) ───────────────────────────────────────────────
    df['ema_fast'] = close.ewm(span=cfg.ema_fast, adjust=False).mean()
    df['ema_slow'] = close.ewm(span=cfg.ema_slow, adjust=False).mean()

    # ── Cross EMAs (50/200 or user-configured) ────────────────────────────────
    df['cross_ema_fast'] = close.ewm(span=cfg.cross_ema_fast, adjust=False).mean()
    df['cross_ema_slow'] = close.ewm(span=cfg.cross_ema_slow, adjust=False).mean()

    # Golden Cross:  cross_ema_fast crosses ABOVE cross_ema_slow  (bullish)
    # Death  Cross:  cross_ema_fast crosses BELOW cross_ema_slow  (bearish)
    prev_fast = df['cross_ema_fast'].shift(1)
    prev_slow = df['cross_ema_slow'].shift(1)
    df['golden_cross_event'] = (prev_fast <= prev_slow) & (df['cross_ema_fast'] > df['cross_ema_slow'])
    df['death_cross_event']  = (prev_fast >= prev_slow) & (df['cross_ema_fast'] < df['cross_ema_slow'])

    # Rolling flag: are we currently in a golden/death cross regime?
    # True from the cross event forward until the opposite cross occurs.
    cross_regime = np.zeros(len(df), dtype=int)   # 1 = golden, -1 = death, 0 = neutral
    current = 0
    for i in range(len(df)):
        if df['golden_cross_event'].iloc[i]:
            current = 1
        elif df['death_cross_event'].iloc[i]:
            current = -1
        cross_regime[i] = current
    df['cross_regime'] = cross_regime  # 1 = bullish regime, -1 = bearish, 0 = undefined

    # Also store whether a golden/death cross happened recently (within lookback)
    # — used for the "fresh cross" bonus
    df['candles_since_golden'] = _candles_since(df['golden_cross_event'])
    df['candles_since_death']  = _candles_since(df['death_cross_event'])

    # Higher-TF (htf) cross indicators computed the same way — passed via df_htf later,
    # but we label the columns consistently so score_signal can read either TF's row.

    # ── ATR ───────────────────────────────────────────────────────────────────
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    df['atr'] = tr.rolling(cfg.atr_period).mean()

    # ── Volume ────────────────────────────────────────────────────────────────
    df['volume_ma']    = volume.rolling(20).mean()
    df['volume_spike'] = volume > (df['volume_ma'] * cfg.volume_multiplier)

    # ── Stochastic RSI ────────────────────────────────────────────────────────
    rsi     = df['rsi']
    rsi_min = rsi.rolling(14).min()
    rsi_max = rsi.rolling(14).max()
    df['stoch_rsi'] = ((rsi - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan)) * 100

    # ── ADX ───────────────────────────────────────────────────────────────────
    plus_dm  = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    mask = plus_dm < minus_dm;  plus_dm[mask]  = 0
    mask = minus_dm <= plus_dm; minus_dm[mask] = 0
    atr_adx  = tr.ewm(span=cfg.adx_period, adjust=False).mean()
    plus_di  = 100 * plus_dm.ewm(span=cfg.adx_period,  adjust=False).mean() / atr_adx
    minus_di = 100 * minus_dm.ewm(span=cfg.adx_period, adjust=False).mean() / atr_adx
    dx       = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    df['adx']      = dx.ewm(span=cfg.adx_period, adjust=False).mean()
    df['plus_di']  = plus_di
    df['minus_di'] = minus_di

    # ── OBV ───────────────────────────────────────────────────────────────────
    obv_dir  = np.where(close > close.shift(), 1, np.where(close < close.shift(), -1, 0))
    df['obv']     = (volume * obv_dir).cumsum()
    df['obv_ema'] = df['obv'].ewm(span=20, adjust=False).mean()

    return df


def _candles_since(event_series: pd.Series) -> pd.Series:
    """Returns how many candles ago the last True event happened (NaN if never)."""
    out  = np.full(len(event_series), np.nan)
    last = np.nan
    for i, v in enumerate(event_series):
        if v:
            last = 0
        elif not np.isnan(last):
            last += 1
        out[i] = last
    return pd.Series(out, index=event_series.index)


# ─────────────────────────────────────────────────────────────────────────────
# Signal scoring  (per-direction thresholds)
# ─────────────────────────────────────────────────────────────────────────────
def score_signal(
    row_p: pd.Series,    # primary TF row (all indicators computed)
    row_h: pd.Series,    # higher  TF row
    cfg:   StrategyConfig,
) -> Tuple[float, float, str]:
    """
    Returns (long_score, short_score, signals_description).

    Scoring scheme (max theoretical ~15):
      RSI primary     2 pts  (direction-specific threshold)
      RSI htf         2 pts
      MACD primary    1.5 pts
      MACD htf        1.5 pts
      Bollinger Bands 1 pt
      EMA fast/slow   1 pt
      Stoch RSI       1 pt
      OBV             0.5 pts
      Volume spike    0.5 pts (optional)
      Golden Cross    2 pts LONG  (regime bonus)
      Death  Cross    2 pts SHORT (regime bonus)
      Fresh cross     +1 bonus (within lookback window)
    """
    lcfg = cfg.long
    scfg = cfg.short
    long_score  = 0.0
    short_score = 0.0
    signals: List[str] = []

    def _na(val): return pd.isna(val) if not isinstance(val, bool) else False

    # ── RSI primary TF ───────────────────────────────────────────────────────
    rsi_p = row_p.get('rsi')
    if not _na(rsi_p):
        if rsi_p < lcfg.rsi_primary_threshold:
            long_score += 2.0
            signals.append(f"RSI_P oversold({rsi_p:.1f}<{lcfg.rsi_primary_threshold})")
        if rsi_p > scfg.rsi_primary_threshold:
            short_score += 2.0
            signals.append(f"RSI_P overbought({rsi_p:.1f}>{scfg.rsi_primary_threshold})")

    # ── RSI higher TF ────────────────────────────────────────────────────────
    rsi_h = row_h.get('rsi')
    if not _na(rsi_h):
        if rsi_h < lcfg.rsi_htf_threshold:
            long_score += 2.0
            signals.append(f"RSI_H oversold({rsi_h:.1f}<{lcfg.rsi_htf_threshold})")
        if rsi_h > scfg.rsi_htf_threshold:
            short_score += 2.0
            signals.append(f"RSI_H overbought({rsi_h:.1f}>{scfg.rsi_htf_threshold})")

    # ── MACD primary ─────────────────────────────────────────────────────────
    hist_p = row_p.get('macd_hist')
    if not _na(hist_p):
        if hist_p > 0 and row_p.get('macd', 0) > row_p.get('macd_signal', 0):
            long_score  += 1.5
            signals.append("MACD_P bullish")
        elif hist_p < 0 and row_p.get('macd', 0) < row_p.get('macd_signal', 0):
            short_score += 1.5
            signals.append("MACD_P bearish")

    # ── MACD higher TF ───────────────────────────────────────────────────────
    hist_h = row_h.get('macd_hist')
    if not _na(hist_h):
        if hist_h > 0:
            long_score  += 1.5
            signals.append("MACD_H bullish")
        elif hist_h < 0:
            short_score += 1.5
            signals.append("MACD_H bearish")

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    bbp = row_p.get('bb_pct')
    if not _na(bbp):
        if bbp < 0.2:
            long_score  += 1.0
            signals.append("BB lower band")
        elif bbp > 0.8:
            short_score += 1.0
            signals.append("BB upper band")

    # ── EMA fast vs slow (signal EMA) ────────────────────────────────────────
    ef, es = row_p.get('ema_fast'), row_p.get('ema_slow')
    if not _na(ef) and not _na(es):
        if ef > es:
            long_score  += 1.0
            signals.append("EMA signal bullish")
        else:
            short_score += 1.0
            signals.append("EMA signal bearish")

    # ── Stochastic RSI ───────────────────────────────────────────────────────
    srsi = row_p.get('stoch_rsi')
    if not _na(srsi):
        if srsi < lcfg.stoch_rsi_threshold:
            long_score  += 1.0
            signals.append(f"StochRSI oversold({srsi:.1f}<{lcfg.stoch_rsi_threshold})")
        if srsi > scfg.stoch_rsi_threshold:
            short_score += 1.0
            signals.append(f"StochRSI overbought({srsi:.1f}>{scfg.stoch_rsi_threshold})")

    # ── OBV alignment ────────────────────────────────────────────────────────
    obv, obv_e = row_p.get('obv'), row_p.get('obv_ema')
    if not _na(obv) and not _na(obv_e):
        if obv > obv_e:
            long_score  += 0.5
            signals.append("OBV bullish")
        else:
            short_score += 0.5
            signals.append("OBV bearish")

    # ── Volume spike (optional) ───────────────────────────────────────────────
    if cfg.require_volume_spike and row_p.get('volume_spike', False):
        long_score  += 0.5
        short_score += 0.5
        signals.append("Volume spike")

    # ── ADX penalty ──────────────────────────────────────────────────────────
    adx = row_p.get('adx')
    if not _na(adx):
        long_adx_ok  = adx >= lcfg.adx_min
        short_adx_ok = adx >= scfg.adx_min
        if not long_adx_ok:
            long_score  *= 0.5
        if not short_adx_ok:
            short_score *= 0.5

    # ── Golden / Death Cross ─────────────────────────────────────────────────
    # regime: 1 = golden (bullish), -1 = death (bearish), 0 = undefined
    regime = row_p.get('cross_regime', 0)
    csg    = row_p.get('candles_since_golden', np.nan)
    csd    = row_p.get('candles_since_death',  np.nan)

    cross_signals_long  = []
    cross_signals_short = []

    if regime == 1:
        long_score  += 2.0
        label = "Golden Cross regime"
        if not _na(csg) and csg <= lcfg.cross_lookback:
            long_score += 1.0
            label = f"Golden Cross FRESH({int(csg)}c ago)"
        cross_signals_long.append(label)
    elif regime == -1:
        short_score += 2.0
        label = "Death Cross regime"
        if not _na(csd) and csd <= scfg.cross_lookback:
            short_score += 1.0
            label = f"Death Cross FRESH({int(csd)}c ago)"
        cross_signals_short.append(label)

    # Also check HTF cross regime
    regime_h = row_h.get('cross_regime', 0)
    if regime_h == 1:
        long_score  += 1.0
        cross_signals_long.append("HTF Golden Cross")
    elif regime_h == -1:
        short_score += 1.0
        cross_signals_short.append("HTF Death Cross")

    signals.extend(cross_signals_long)
    signals.extend(cross_signals_short)

    # ── Cross requirement gate ────────────────────────────────────────────────
    # If the user requires a golden cross to go long and we're NOT in one → zero score
    if lcfg.require_golden_cross and regime != 1:
        long_score = 0.0
    if scfg.require_death_cross  and regime != -1:
        short_score = 0.0

    return long_score, short_score, " | ".join(signals)


# ─────────────────────────────────────────────────────────────────────────────
# TP / SL computation (direction-aware)
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Intra-candle hit helpers
# ─────────────────────────────────────────────────────────────────────────────
def _sl_hit(trade: "Trade", high: float, low: float) -> bool:
    """True if the candle's high/low range touched the SL level."""
    if trade.direction == TradeDirection.LONG:
        return low <= trade.sl_price
    return high >= trade.sl_price


def _tp_hit(trade: "Trade", high: float, low: float) -> bool:
    """True if the candle's high/low range touched the TP level."""
    if trade.direction == TradeDirection.LONG:
        return high >= trade.tp_price
    return low <= trade.tp_price


def _ptp_hit(trade: "Trade", high: float, low: float) -> bool:
    """True if the candle's high/low range touched the partial TP level."""
    if trade.partial_tp_price is None:
        return False
    if trade.direction == TradeDirection.LONG:
        return high >= trade.partial_tp_price
    return low <= trade.partial_tp_price


def compute_tp_sl(
    entry: float,
    direction: TradeDirection,
    atr: float,
    dcfg: DirectionConfig,   # long or short DirectionConfig
) -> Tuple[float, float, Optional[float]]:
    if dcfg.use_atr_for_tp_sl:
        tp_dist      = atr * dcfg.atr_tp_multiplier
        sl_dist      = atr * dcfg.atr_sl_multiplier
        partial_dist = atr * dcfg.partial_tp_multiplier
    else:
        tp_dist      = entry * (dcfg.fixed_tp_pct  / 100)
        sl_dist      = entry * (dcfg.fixed_sl_pct  / 100)
        partial_dist = entry * (dcfg.fixed_tp_pct  / 200)

    if direction == TradeDirection.LONG:
        tp       = entry + tp_dist
        sl       = entry - sl_dist
        partial  = entry + partial_dist if dcfg.use_partial_tp else None
    else:
        tp       = entry - tp_dist
        sl       = entry + sl_dist
        partial  = entry - partial_dist if dcfg.use_partial_tp else None

    return tp, sl, partial


# ─────────────────────────────────────────────────────────────────────────────
# Backtest engine
# ─────────────────────────────────────────────────────────────────────────────
def run_backtest(
    df_primary: pd.DataFrame,
    df_htf:     pd.DataFrame,
    cfg:        StrategyConfig,
) -> Tuple[List[Trade], pd.DataFrame]:

    df_primary = compute_indicators(df_primary.copy(), cfg)
    df_htf     = compute_indicators(df_htf.copy(),     cfg)

    trades:      List[Trade] = []
    open_trades: List[Trade] = []
    trade_id = 0

    df_htf_idx = df_htf.set_index('timestamp')
    equity_curve: List[dict] = []
    cumulative_pnl = 0.0

    for _, row in df_primary.iterrows():
        ts            = row['timestamp']
        current_price = row['close']
        high          = row['high']
        low           = row['low']

        try:
            row_h = df_htf_idx.loc[:ts].iloc[-1]
        except (KeyError, IndexError):
            equity_curve.append({'timestamp': ts, 'cumulative_pnl': cumulative_pnl,
                                  'open_trades': len(open_trades)})
            continue

        # ── Manage open trades ──────────────────────────────────────────────
        # Uses candle HIGH and LOW to determine if TP/SL was touched intra-candle.
        # Both high and low are checked — price is considered to have traversed
        # the full high→low range within the candle.
        still_open: List[Trade] = []
        for trade in open_trades:
            closed = False

            # ── Step 1: check partial TP ─────────────────────────────────────
            # Partial TP level is always closer to entry than full TP, so it
            # can only be hit before (or instead of) the full TP.
            if not trade.partial_tp_executed and _ptp_hit(trade, high, low):
                partial_size = trade.size_eth * (trade.partial_tp_pct / 100)
                trade.partial_tp_executed = True
                trade.partial_exit_price  = trade.partial_tp_price
                trade.partial_exit_time   = ts
                trade.remaining_size_eth  = trade.size_eth - partial_size
                if trade.move_sl_to_entry:
                    # Move SL to breakeven — then re-check SL with new level
                    trade.sl_price = trade.entry_price

            sl_hit = _sl_hit(trade, high, low)
            tp_hit = _tp_hit(trade, high, low)

            # ── Step 2: intra-candle SL vs TP ordering ───────────────────────
            # When a single candle touches both SL and TP we cannot know which
            # happened first without tick data. We use the conservative approach:
            #   • Assume adverse move happens before the favourable move.
            #   • For LONG: low hit before high  → SL takes priority.
            #   • For SHORT: high hit before low → SL takes priority.
            # This avoids look-ahead optimism in backtests.
            if sl_hit and tp_hit:
                trade.close(trade.sl_price, ts, TradeStatus.CLOSED_SL)
                cumulative_pnl += trade.pnl_usd
                trades.append(trade)
                closed = True
            elif sl_hit:
                trade.close(trade.sl_price, ts, TradeStatus.CLOSED_SL)
                cumulative_pnl += trade.pnl_usd
                trades.append(trade)
                closed = True
            elif tp_hit:
                status = (TradeStatus.CLOSED_PARTIAL_TP
                          if trade.partial_tp_executed else TradeStatus.CLOSED_TP)
                trade.close(trade.tp_price, ts, status)
                cumulative_pnl += trade.pnl_usd
                trades.append(trade)
                closed = True

            if not closed:
                still_open.append(trade)

        open_trades = still_open

        # ── Signal evaluation ───────────────────────────────────────────────
        if len(open_trades) < cfg.max_concurrent_trades:
            long_score, short_score, signals_desc = score_signal(row, row_h, cfg)

            atr = row.get('atr', current_price * 0.01)
            if pd.isna(atr) or atr == 0:
                atr = current_price * 0.01

            # ── LONG entry ──────────────────────────────────────────────────
            if long_score >= cfg.long.min_signal_score and long_score > short_score:
                existing = [t for t in open_trades if t.direction == TradeDirection.LONG]
                if (len(existing) == 0 or
                        abs(existing[-1].entry_price - current_price) / current_price > 0.005):
                    tp, sl, ptp = compute_tp_sl(current_price, TradeDirection.LONG, atr, cfg.long)
                    trade = Trade(
                        id=trade_id, direction=TradeDirection.LONG,
                        entry_price=current_price, entry_time=ts,
                        size_eth=cfg.trade_size_eth,
                        tp_price=tp, sl_price=sl, partial_tp_price=ptp,
                        partial_tp_pct=cfg.long.partial_tp_pct,
                        move_sl_to_entry=cfg.long.move_sl_to_entry,
                        signal_score=round(long_score, 2),
                        signals_triggered=signals_desc,
                    )
                    open_trades.append(trade)
                    trade_id += 1

            # ── SHORT entry ─────────────────────────────────────────────────
            elif short_score >= cfg.short.min_signal_score and short_score > long_score:
                existing = [t for t in open_trades if t.direction == TradeDirection.SHORT]
                if (len(existing) == 0 or
                        abs(existing[-1].entry_price - current_price) / current_price > 0.005):
                    tp, sl, ptp = compute_tp_sl(current_price, TradeDirection.SHORT, atr, cfg.short)
                    trade = Trade(
                        id=trade_id, direction=TradeDirection.SHORT,
                        entry_price=current_price, entry_time=ts,
                        size_eth=cfg.trade_size_eth,
                        tp_price=tp, sl_price=sl, partial_tp_price=ptp,
                        partial_tp_pct=cfg.short.partial_tp_pct,
                        move_sl_to_entry=cfg.short.move_sl_to_entry,
                        signal_score=round(short_score, 2),
                        signals_triggered=signals_desc,
                    )
                    open_trades.append(trade)
                    trade_id += 1

        equity_curve.append({'timestamp': ts, 'cumulative_pnl': cumulative_pnl,
                              'open_trades': len(open_trades)})

    # Close remaining at last price
    last_price = df_primary.iloc[-1]['close']
    last_time  = df_primary.iloc[-1]['timestamp']
    for trade in open_trades:
        trade.close(last_price, last_time, TradeStatus.CLOSED_MANUAL)
        cumulative_pnl += trade.pnl_usd
        trades.append(trade)

    return trades, pd.DataFrame(equity_curve)


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────
def compute_stats(trades: List[Trade]) -> dict:
    closed = [t for t in trades if t.status != TradeStatus.OPEN]
    if not closed:
        return {}

    pnls    = [t.pnl_usd for t in closed]
    winners = [t for t in closed if t.pnl_usd > 0]
    losers  = [t for t in closed if t.pnl_usd <= 0]
    longs   = [t for t in closed if t.direction == TradeDirection.LONG]
    shorts  = [t for t in closed if t.direction == TradeDirection.SHORT]

    total_gross_win  = sum(t.pnl_usd for t in winners)
    total_gross_loss = sum(t.pnl_usd for t in losers)
    profit_factor    = (abs(total_gross_win / total_gross_loss)
                        if total_gross_loss != 0 else float('inf'))

    cumulative  = np.cumsum(pnls)
    running_max = np.maximum.accumulate(cumulative)
    drawdown    = cumulative - running_max
    max_dd      = abs(min(drawdown)) if len(drawdown) else 0

    sharpe = ((np.mean(pnls) / np.std(pnls)) * np.sqrt(len(pnls))
              if len(pnls) > 1 and np.std(pnls) != 0 else 0)

    tp_trades      = [t for t in closed if t.status in (TradeStatus.CLOSED_TP, TradeStatus.CLOSED_PARTIAL_TP)]
    sl_trades      = [t for t in closed if t.status == TradeStatus.CLOSED_SL]
    partial_trades = [t for t in closed if t.partial_tp_executed]

    return {
        'total_trades':        len(closed),
        'winning_trades':      len(winners),
        'losing_trades':       len(losers),
        'win_rate':            len(winners) / len(closed) * 100,
        'total_pnl_usd':       sum(pnls),
        'avg_win_usd':         np.mean([t.pnl_usd for t in winners]) if winners else 0,
        'avg_loss_usd':        np.mean([t.pnl_usd for t in losers])  if losers  else 0,
        'profit_factor':       profit_factor,
        'max_drawdown_usd':    max_dd,
        'sharpe_ratio':        sharpe,
        'avg_duration_hours':  np.mean([t.duration_hours for t in closed]),
        'tp_exits':            len(tp_trades),
        'sl_exits':            len(sl_trades),
        'partial_tp_exits':    len(partial_trades),
        'long_trades':         len(longs),
        'short_trades':        len(shorts),
        'long_win_rate':       len([t for t in longs  if t.pnl_usd > 0]) / len(longs)  * 100 if longs  else 0,
        'short_win_rate':      len([t for t in shorts if t.pnl_usd > 0]) / len(shorts) * 100 if shorts else 0,
        'best_trade_usd':      max(pnls),
        'worst_trade_usd':     min(pnls),
        'avg_signal_score':    np.mean([t.signal_score for t in closed]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# DataFrame export
# ─────────────────────────────────────────────────────────────────────────────
def trades_to_dataframe(trades: List[Trade]) -> pd.DataFrame:
    rows = []
    for t in trades:
        rows.append({
            'ID':            t.id,
            'Direction':     t.direction.value,
            'Entry Time':    t.entry_time,
            'Exit Time':     t.exit_time,
            'Entry Price':   round(t.entry_price, 2),
            'Exit Price':    round(t.exit_price, 2) if t.exit_price else None,
            'TP Price':      round(t.tp_price, 2),
            'SL Price':      round(t.sl_price, 2),
            'Partial TP':    round(t.partial_tp_price, 2) if t.partial_tp_price else None,
            'Partial TP Hit': t.partial_tp_executed,
            'Size (ETH)':    t.size_eth,
            'P&L (USD)':     round(t.pnl_usd, 2),
            'P&L (%)':       round(t.pnl_pct, 3),
            'Status':        t.status.value,
            'Duration (h)':  round(t.duration_hours, 1),
            'Signal Score':  t.signal_score,
            'Signals':       t.signals_triggered,
        })
    return pd.DataFrame(rows)
