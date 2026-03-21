"""
Data fetching for BTC/ETH/SOL — uses ccxt (Binance) or generates synthetic data for testing.
Supports primary timeframe selection (1h or 4h) and date range filtering.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time

# Per-asset synthetic starting prices & volatility profiles
ASSET_PROFILES = {
    "ETH/USDT": {"start_price": 2000.0, "vol": 0.65, "floor": 100.0,  "seed_offset": 0},
    "BTC/USDT": {"start_price": 42000.0, "vol": 0.55, "floor": 5000.0, "seed_offset": 7},
    "SOL/USDT": {"start_price": 100.0,  "vol": 0.85, "floor": 5.0,   "seed_offset": 13},
}

# Higher timeframe mapping:
#   15m → 4h  (user requested: 15m charts always confirm against 4h)
#   1h  → 4h
#   4h  → 1d
HTF_MAP = {"15m": "4h", "1h": "4h", "4h": "1d"}
RESAMPLE_RULE = {"4h": "4h", "1d": "1D"}


def fetch_data(symbol: str = "ETH/USDT",
               primary_tf: str = "1h",
               date_from: datetime = None,
               date_to: datetime = None,
               use_synthetic: bool = False) -> tuple:
    """
    Fetch primary + higher-timeframe OHLCV data for any supported symbol.
    Returns (df_primary, df_htf).
    """
    if date_from is None:
        date_from = datetime.now() - timedelta(days=365)
    if date_to is None:
        date_to = datetime.now()

    days = max(10, (date_to - date_from).days + 1)
    htf = HTF_MAP.get(primary_tf, "4h")

    if not use_synthetic:
        try:
            import ccxt
            exchange = ccxt.binance({'enableRateLimit': True})
            since_ms = int(date_from.timestamp() * 1000)

            def _fetch_tf(tf):
                all_ohlcv = []
                cursor = since_ms
                while True:
                    ohlcv = exchange.fetch_ohlcv(symbol, tf, since=cursor, limit=1000)
                    if not ohlcv:
                        break
                    all_ohlcv.extend(ohlcv)
                    cursor = ohlcv[-1][0] + 1
                    if len(ohlcv) < 1000:
                        break
                    time.sleep(0.3)
                df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df = df.drop_duplicates('timestamp').sort_values('timestamp').reset_index(drop=True)
                # Apply date filter
                df = df[(df['timestamp'] >= pd.Timestamp(date_from)) &
                        (df['timestamp'] <= pd.Timestamp(date_to))].reset_index(drop=True)
                return df

            df_primary = _fetch_tf(primary_tf)
            df_htf = _fetch_tf(htf)
            print(f"✅ Fetched {len(df_primary)} {primary_tf} + {len(df_htf)} {htf} candles from Binance [{symbol}]")
            return df_primary, df_htf

        except ImportError:
            print("⚠️  ccxt not installed — using synthetic data. Run: pip install ccxt")
        except Exception as e:
            print(f"⚠️  Binance fetch failed ({e}) — falling back to synthetic data")

    return generate_synthetic(symbol=symbol, primary_tf=primary_tf,
                              date_from=date_from, date_to=date_to)


def generate_synthetic(symbol: str = "ETH/USDT",
                        primary_tf: str = "1h",
                        date_from: datetime = None,
                        date_to: datetime = None) -> tuple:
    """
    Generate realistic OHLCV synthetic data using GBM + regime switching.
    Returns (df_primary, df_htf).
    """
    profile = ASSET_PROFILES.get(symbol, ASSET_PROFILES["ETH/USDT"])
    seed = 42 + profile["seed_offset"]
    np.random.seed(seed)

    if date_from is None:
        date_from = datetime.now() - timedelta(days=365)
    if date_to is None:
        date_to = datetime.now()

    days = max(10, (date_to - date_from).days + 1)
    freq_map = {"15m": 0.25, "1h": 1, "4h": 4, "1d": 24}
    hours_per_candle = freq_map.get(primary_tf, 1)
    n_candles = int((days * 24) / hours_per_candle)

    dt = hours_per_candle / (24 * 365)
    base_vol = profile["vol"]
    start_price = profile["start_price"]
    floor = profile["floor"]

    regime_probs  = [0.4, 0.3, 0.3]
    regime_drifts = [0.8, -0.5, 0.05]
    regime_vols   = [base_vol, base_vol * 1.2, base_vol * 0.65]

    prices = [start_price]
    regime = 0
    regime_duration = 0
    vol_cluster = 1.0

    for _ in range(n_candles - 1):
        if regime_duration > 50 and np.random.random() < 0.002:
            regime = np.random.choice([0, 1, 2], p=regime_probs)
            regime_duration = 0
        regime_duration += 1
        vol_cluster = 0.94 * vol_cluster + 0.06 * abs(np.random.randn())
        vol = regime_vols[regime] * vol_cluster
        drift = regime_drifts[regime]
        ret = (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * np.random.randn()
        prices.append(max(floor, prices[-1] * np.exp(ret)))

    timestamps = [date_from + timedelta(minutes=int(hours_per_candle * 60 * i)) for i in range(n_candles)]
    rows = []
    for i, (ts, close) in enumerate(zip(timestamps, prices)):
        nf = np.random.uniform(0.003, 0.012)
        open_p = prices[i - 1] if i > 0 else close * (1 + np.random.normal(0, 0.002))
        high = max(open_p, close) * (1 + abs(np.random.normal(0, nf)))
        low  = min(open_p, close) * (1 - abs(np.random.normal(0, nf)))
        base_v = 1000 + abs(close - open_p) / open_p * 50000
        rows.append({
            'timestamp': ts,
            'open':   round(open_p, 2),
            'high':   round(high, 2),
            'low':    round(low, 2),
            'close':  round(close, 2),
            'volume': round(max(100, base_v * np.random.lognormal(0, 0.5)), 2),
        })

    df_primary = pd.DataFrame(rows)

    # Resample to HTF
    htf = HTF_MAP.get(primary_tf, "4h")
    rule = RESAMPLE_RULE.get(htf, "4h")
    df_htf = _resample(df_primary, rule)

    print(f"✅ Generated {len(df_primary)} synthetic {primary_tf} + {len(df_htf)} {htf} candles [{symbol}]")
    return df_primary, df_htf


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample a df to a higher timeframe rule string (e.g. '4h', '1D')."""
    out = df.set_index('timestamp').sort_index().resample(rule).agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna().reset_index()
    return out


# Legacy shim — keeps backtest.py happy
def resample_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    return _resample(df_1h, "4h")

