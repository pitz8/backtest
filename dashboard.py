"""
Crypto Strategy Backtester — Streamlit Dashboard
Split LONG / SHORT configuration  |  Golden & Death Cross  |  ETH / BTC / SOL
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, date, timedelta
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from backtest import (
    StrategyConfig, DirectionConfig,
    run_backtest, compute_stats, trades_to_dataframe,
    TradeDirection, TradeStatus,
)
from data import fetch_data, HTF_MAP
from bot_exporter import export_bot

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crypto Strategy Backtester",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0a0d14; color: #e2e8f0; }
h1,h2,h3 { font-family: 'Space Mono', monospace; color: #f0f4ff; }
[data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #1e2535; }
[data-testid="metric-container"] {
    background: #111827; border: 1px solid #1e293b; border-radius: 8px; padding: 12px;
}
[data-testid="stMetricValue"] { font-family: 'Space Mono', monospace; font-size: 1.35rem !important; }
.stButton>button {
    background: linear-gradient(135deg, #3b82f6, #6366f1); color: white; border: none;
    border-radius: 6px; font-family: 'Space Mono', monospace; font-weight: 700;
    letter-spacing: 1px; padding: 0.6rem 2rem; width: 100%;
}
.stButton>button:hover { background: linear-gradient(135deg,#2563eb,#4f46e5); transform:translateY(-1px); }
.stTabs [data-baseweb="tab-list"] {
    background: #111827; border-radius: 8px; border: 1px solid #1e293b; gap: 4px; padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'Space Mono', monospace; font-size: 0.7rem; letter-spacing: 1px;
    border-radius: 6px; color: #94a3b8;
}
.stTabs [aria-selected="true"] { background: #1e293b !important; color: #60a5fa !important; }
.stDataFrame { border: 1px solid #1e293b; border-radius: 8px; }
hr { border-color: #1e293b; }

/* Section headers */
.sh { font-family:'Space Mono',monospace; font-size:0.66rem; letter-spacing:3px; color:#6366f1;
      text-transform:uppercase; margin-bottom:8px; padding-bottom:4px; border-bottom:1px solid #1e293b; }
.sh-long  { color:#22c55e !important; border-bottom-color:#1a3a27 !important; }
.sh-short { color:#ef4444 !important; border-bottom-color:#3a1a1a !important; }
.sh-cross { color:#f59e0b !important; border-bottom-color:#3a2e0a !important; }

/* Direction tabs within sidebar */
.dir-panel-long  { background:#0d1f15; border:1px solid #1a3a27; border-radius:8px; padding:12px; margin-bottom:8px; }
.dir-panel-short { background:#1f0d0d; border:1px solid #3a1a1a; border-radius:8px; padding:12px; margin-bottom:8px; }
.dir-panel-cross { background:#1f1a0d; border:1px solid #3a300a; border-radius:8px; padding:12px; margin-bottom:8px; }

.hero-title {
    font-family:'Space Mono',monospace; font-size:1.9rem; font-weight:700;
    background:linear-gradient(135deg,#60a5fa,#818cf8,#a78bfa);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; letter-spacing:-1px;
}
.asset-pill { display:inline-block; padding:3px 12px; border-radius:20px;
    font-family:'Space Mono',monospace; font-size:0.75rem; font-weight:700; margin-right:6px; }
.pill-eth { background:rgba(99,102,241,0.2); color:#818cf8; border:1px solid rgba(99,102,241,0.4); }
.pill-btc { background:rgba(245,158,11,0.2);  color:#f59e0b; border:1px solid rgba(245,158,11,0.4); }
.pill-sol { background:rgba(20,184,166,0.2);  color:#2dd4bf; border:1px solid rgba(20,184,166,0.4); }

.export-box { background:#0d1117; border:1px solid #1e293b; border-radius:10px; padding:20px; }
.long-badge  { background:rgba(34,197,94,0.12); color:#22c55e; border:1px solid rgba(34,197,94,0.3);
               padding:2px 10px; border-radius:20px; font-family:'Space Mono',monospace; font-size:0.72rem; }
.short-badge { background:rgba(239,68,68,0.12); color:#ef4444; border:1px solid rgba(239,68,68,0.3);
               padding:2px 10px; border-radius:20px; font-family:'Space Mono',monospace; font-size:0.72rem; }
.cross-badge { background:rgba(245,158,11,0.12); color:#f59e0b; border:1px solid rgba(245,158,11,0.3);
               padding:2px 10px; border-radius:20px; font-family:'Space Mono',monospace; font-size:0.72rem; }
</style>
""", unsafe_allow_html=True)

# ─── Constants ────────────────────────────────────────────────────────────────
ASSET_LABELS = {"ETH/USDT": "ETH", "BTC/USDT": "BTC", "SOL/USDT": "SOL"}
ASSET_COLORS = {"ETH/USDT": "#818cf8", "BTC/USDT": "#f59e0b", "SOL/USDT": "#2dd4bf"}
ASSET_PILL   = {"ETH/USDT": "pill-eth", "BTC/USDT": "pill-btc", "SOL/USDT": "pill-sol"}

# ─── Setup TXT builder ───────────────────────────────────────────────────────
def build_setup_txt(cfg, stats, symbol, primary_tf, date_from, date_to):
    htf   = HTF_MAP.get(primary_tf, "4h")
    asset = ASSET_LABELS.get(symbol, "COIN")

    def dir_block(label, d: DirectionConfig):
        method = "ATR-based" if d.use_atr_for_tp_sl else "Fixed %"
        lines = [
            f"   ── {label} ──",
            f"   Min signal score       : {d.min_signal_score}",
            f"   RSI primary threshold  : {d.rsi_primary_threshold}",
            f"   RSI HTF threshold      : {d.rsi_htf_threshold}",
            f"   Stoch RSI threshold    : {d.stoch_rsi_threshold}",
            f"   ADX min                : {d.adx_min}",
            f"   TP/SL method           : {method}",
        ]
        if d.use_atr_for_tp_sl:
            lines += [f"   TP ATR multiplier      : {d.atr_tp_multiplier}x",
                      f"   SL ATR multiplier      : {d.atr_sl_multiplier}x"]
        else:
            lines += [f"   Fixed TP %             : {d.fixed_tp_pct}%",
                      f"   Fixed SL %             : {d.fixed_sl_pct}%"]
        lines += [
            f"   Partial TP enabled     : {'Yes' if d.use_partial_tp else 'No'}",
        ]
        if d.use_partial_tp:
            lines += [f"   Close at partial TP    : {d.partial_tp_pct}% of position",
                      f"   Partial TP ATR mult    : {d.partial_tp_multiplier}x",
                      f"   Move SL to entry       : {'Yes' if d.move_sl_to_entry else 'No'}"]
        req_cross = "Golden Cross" if label == "LONG" else "Death Cross"
        req_val   = d.require_golden_cross if label == "LONG" else d.require_death_cross
        lines += [f"   Require {req_cross:<13}: {'Yes' if req_val else 'No'}",
                  f"   Cross lookback (candles): {d.cross_lookback}"]
        return "\n".join(lines)

    L = [
        "=" * 64,
        "   CRYPTO STRATEGY BACKTESTER — SETUP EXPORT",
        "=" * 64,
        f"   Generated   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"   Asset       : {symbol}",
        f"   Primary TF  : {primary_tf}   Confirmation TF : {htf}",
        f"   Date From   : {date_from}",
        f"   Date To     : {date_to}",
        "",
        "─" * 64,
        "   TRADE SIZING",
        "─" * 64,
        f"   Trade size  : {cfg.trade_size_eth} {asset}",
        f"   Max concurrent trades : {cfg.max_concurrent_trades}",
        "",
        "─" * 64,
        "   LONG TRADE SETTINGS",
        "─" * 64,
        dir_block("LONG", cfg.long),
        "",
        "─" * 64,
        "   SHORT TRADE SETTINGS",
        "─" * 64,
        dir_block("SHORT", cfg.short),
        "",
        "─" * 64,
        "   SHARED INDICATOR SETTINGS",
        "─" * 64,
        f"   MACD fast/slow/signal  : {cfg.macd_fast}/{cfg.macd_slow}/{cfg.macd_signal}",
        f"   BB period / std        : {cfg.bb_period} / {cfg.bb_std}",
        f"   EMA signal fast/slow   : {cfg.ema_fast}/{cfg.ema_slow}",
        f"   Cross EMA fast/slow    : {cfg.cross_ema_fast}/{cfg.cross_ema_slow}  (Golden/Death Cross)",
        f"   ATR period             : {cfg.atr_period}",
        f"   Volume multiplier      : {cfg.volume_multiplier}x",
        f"   Require volume spike   : {'Yes' if cfg.require_volume_spike else 'No'}",
        "",
        "─" * 64,
        "   BACKTEST RESULTS SUMMARY",
        "─" * 64,
    ]
    if stats:
        L += [
            f"   Total trades           : {stats.get('total_trades',0)}",
            f"   Win rate               : {stats.get('win_rate',0):.2f}%",
            f"   Total P&L              : ${stats.get('total_pnl_usd',0):+,.2f}",
            f"   Profit factor          : {stats.get('profit_factor',0):.3f}",
            f"   Max drawdown           : ${stats.get('max_drawdown_usd',0):,.2f}",
            f"   Sharpe ratio           : {stats.get('sharpe_ratio',0):.3f}",
            f"   Avg trade duration     : {stats.get('avg_duration_hours',0):.1f}h",
            f"   Long trades            : {stats.get('long_trades',0)}  WR: {stats.get('long_win_rate',0):.1f}%",
            f"   Short trades           : {stats.get('short_trades',0)}  WR: {stats.get('short_win_rate',0):.1f}%",
            f"   TP / SL / Partial exits: {stats.get('tp_exits',0)} / {stats.get('sl_exits',0)} / {stats.get('partial_tp_exits',0)}",
            f"   Best trade             : ${stats.get('best_trade_usd',0):+,.2f}",
            f"   Worst trade            : ${stats.get('worst_trade_usd',0):+,.2f}",
        ]
    L += ["", "=" * 64, "   END OF SETUP EXPORT", "=" * 64]
    return "\n".join(L)


# ─── Sidebar ─────────────────────────────────────────────────────────────────
def sh(label, extra=""):
    st.markdown(f'<div class="sh {extra}" style="margin-top:14px">{label}</div>', unsafe_allow_html=True)

with st.sidebar:
    sh("ASSET & TIMEFRAME")
    symbol     = st.selectbox("Asset", ["ETH/USDT","BTC/USDT","SOL/USDT"],
                               format_func=lambda x: f"{ASSET_LABELS[x]}  ({x})")
    primary_tf = st.selectbox("Primary timeframe", ["15m", "1h","4h"])
    htf_label  = HTF_MAP.get(primary_tf, "4h")
    st.caption(f"Confirmation TF: **{htf_label}**")

    sh("DATE RANGE")
    c1, c2 = st.columns(2)
    with c1: date_from = st.date_input("From", value=date(2026,3,1),
                                        max_value=date.today()-timedelta(days=1))
    with c2: date_to   = st.date_input("To",   value=date(2026,3,20), max_value=date.today())
    if date_from >= date_to:
        st.error("'From' must be before 'To'")
    use_synthetic = st.checkbox("Use synthetic data (no API)", value=False)

    sh("TRADE SIZING")
    trade_size     = st.number_input(f"Size ({ASSET_LABELS.get(symbol,'COIN')})",
                                      min_value=0.001, max_value=1000.0, value=1.0, step=0.1)
    max_concurrent = st.slider("Max concurrent trades", 1, 5, 3)

    # ─────────────────────────────────────────────────────────────────────────
    # GOLDEN / DEATH CROSS (shared settings)
    # ─────────────────────────────────────────────────────────────────────────
    sh("GOLDEN / DEATH CROSS", "sh-cross")
    st.markdown('<div class="dir-panel-cross">', unsafe_allow_html=True)
    st.caption("Cross EMAs used for regime detection on both timeframes")
    cross_ema_fast = st.slider("Cross EMA fast (e.g. 50)",  10, 100, 50, 5)
    cross_ema_slow = st.slider("Cross EMA slow (e.g. 200)", 50, 500, 200, 10)

    col_gc, col_dc = st.columns(2)
    with col_gc:
        st.markdown("**🟡 Golden Cross**")
        gc_score_info = st.empty()
        gc_score_info.caption(f"+2 pts LONG (regime)\n+1 if fresh")
    with col_dc:
        st.markdown("**💀 Death Cross**")
        dc_score_info = st.empty()
        dc_score_info.caption("+2 pts SHORT (regime)\n+1 if fresh")

    gc_lookback = st.slider("Fresh cross lookback (candles)", 5, 200, 50, 5,
                             help="Cross is 'fresh' if it happened within N candles")
    st.markdown('</div>', unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # LONG settings
    # ─────────────────────────────────────────────────────────────────────────
    sh("🟢  LONG SETTINGS", "sh-long")
    st.markdown('<div class="dir-panel-long">', unsafe_allow_html=True)

    long_min_score  = st.slider("Min signal score (LONG)",  1.0, 12.0, 7.5, 0.5, key="l_ms")
    long_rsi_p      = st.slider(f"RSI {primary_tf} oversold <",  10, 50, 35, key="l_rsi_p")
    long_rsi_h      = st.slider(f"RSI {htf_label} oversold <",   15, 55, 40, key="l_rsi_h")
    long_srsi       = st.slider("StochRSI oversold <",  5, 45, 20, key="l_srsi")
    long_adx        = st.slider("Min ADX (LONG)", 0, 50, 20, key="l_adx")

    st.markdown("**TP / SL**")
    long_use_atr    = st.checkbox("ATR-based TP/SL", value=False, key="l_atr")
    if long_use_atr:
        long_atr_tp = st.slider("TP ATR mult", 0.5, 6.0, 2.0, 0.1, key="l_tp")
        long_atr_sl = st.slider("SL ATR mult", 0.3, 3.0, 1.0, 0.1, key="l_sl")
        long_ftp = long_fsl = 0.0
    else:
        long_ftp    = st.slider("TP %", 0.1, 15.0, 1.2, 0.1, key="l_ftp")
        long_fsl    = st.slider("SL %", 0.1,  8.0, 3.0, 0.1, key="l_fsl")
        long_atr_tp = long_atr_sl = 0.0

    st.markdown("**Partial TP**")
    long_use_ptp    = st.checkbox("Enable partial TP (LONG)", value=True, key="l_ptp")
    if long_use_ptp:
        long_ptp_pct  = st.slider("Close % at partial TP", 10, 90, 50, 5, key="l_ptp_pct")
        long_ptp_mult = st.slider("Partial TP ATR mult", 0.3, 3.0, 1.0, 0.1, key="l_ptp_m")
        long_move_sl  = st.checkbox("Move SL to entry after partial TP", value=True, key="l_msl")
    else:
        long_ptp_pct = 50; long_ptp_mult = 1.0; long_move_sl = False

    st.markdown("**Cross requirement**")
    long_req_gc     = st.checkbox("Require Golden Cross to open LONG", value=True, key="l_req_gc",
                                   help="If checked, LONGs only open when in a Golden Cross regime")
    st.markdown('</div>', unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # SHORT settings
    # ─────────────────────────────────────────────────────────────────────────
    sh("🔴  SHORT SETTINGS", "sh-short")
    st.markdown('<div class="dir-panel-short">', unsafe_allow_html=True)

    short_min_score = st.slider("Min signal score (SHORT)", 1.0, 12.0, 7.5, 0.5, key="s_ms")
    short_rsi_p     = st.slider(f"RSI {primary_tf} overbought >", 50, 90, 65, key="s_rsi_p")
    short_rsi_h     = st.slider(f"RSI {htf_label} overbought >",  45, 85, 60, key="s_rsi_h")
    short_srsi      = st.slider("StochRSI overbought >", 55, 95, 80, key="s_srsi")
    short_adx       = st.slider("Min ADX (SHORT)", 0, 50, 20, key="s_adx")

    st.markdown("**TP / SL**")
    short_use_atr   = st.checkbox("ATR-based TP/SL", value=False, key="s_atr")
    if short_use_atr:
        short_atr_tp = st.slider("TP ATR mult", 0.5, 6.0, 1.8, 0.1, key="s_tp")
        short_atr_sl = st.slider("SL ATR mult", 0.3, 3.0, 1.0, 0.1, key="s_sl")
        short_ftp = short_fsl = 0.0
    else:
        short_ftp    = st.slider("TP %", 0.1, 15.0, 1.2, 0.1, key="s_ftp")
        short_fsl    = st.slider("SL %", 0.1,  8.0, 3.0, 0.1, key="s_fsl")
        short_atr_tp = short_atr_sl = 0.0

    st.markdown("**Partial TP**")
    short_use_ptp   = st.checkbox("Enable partial TP (SHORT)", value=True, key="s_ptp")
    if short_use_ptp:
        short_ptp_pct  = st.slider("Close % at partial TP", 10, 90, 50, 5, key="s_ptp_pct")
        short_ptp_mult = st.slider("Partial TP ATR mult", 0.3, 3.0, 1.0, 0.1, key="s_ptp_m")
        short_move_sl  = st.checkbox("Move SL to entry after partial TP", value=True, key="s_msl")
    else:
        short_ptp_pct = 50; short_ptp_mult = 1.0; short_move_sl = False

    st.markdown("**Cross requirement**")
    short_req_dc    = st.checkbox("Require Death Cross to open SHORT", value=True, key="s_req_dc",
                                   help="If checked, SHORTs only open when in a Death Cross regime")
    st.markdown('</div>', unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Shared
    # ─────────────────────────────────────────────────────────────────────────
    sh("SHARED FILTERS")
    require_vol = st.checkbox("Require volume spike to enter", value=False)

    st.markdown("---")
    run_btn = st.button("▶  RUN BACKTEST", use_container_width=True)


# ─── Session state ────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

# ─── Build config & run ──────────────────────────────────────────────────────
if run_btn and date_from < date_to:
    long_cfg = DirectionConfig(
        rsi_primary_threshold = long_rsi_p,
        rsi_htf_threshold     = long_rsi_h,
        stoch_rsi_threshold   = long_srsi,
        min_signal_score      = long_min_score,
        use_atr_for_tp_sl     = long_use_atr,
        atr_tp_multiplier     = long_atr_tp,
        atr_sl_multiplier     = long_atr_sl,
        fixed_tp_pct          = long_ftp,
        fixed_sl_pct          = long_fsl,
        use_partial_tp        = long_use_ptp,
        partial_tp_pct        = long_ptp_pct,
        partial_tp_multiplier = long_ptp_mult,
        move_sl_to_entry      = long_move_sl,
        require_golden_cross  = long_req_gc,
        require_death_cross   = False,
        cross_lookback        = gc_lookback,
        adx_min               = long_adx,
    )
    short_cfg = DirectionConfig(
        rsi_primary_threshold = short_rsi_p,
        rsi_htf_threshold     = short_rsi_h,
        stoch_rsi_threshold   = short_srsi,
        min_signal_score      = short_min_score,
        use_atr_for_tp_sl     = short_use_atr,
        atr_tp_multiplier     = short_atr_tp,
        atr_sl_multiplier     = short_atr_sl,
        fixed_tp_pct          = short_ftp,
        fixed_sl_pct          = short_fsl,
        use_partial_tp        = short_use_ptp,
        partial_tp_pct        = short_ptp_pct,
        partial_tp_multiplier = short_ptp_mult,
        move_sl_to_entry      = short_move_sl,
        require_golden_cross  = False,
        require_death_cross   = short_req_dc,
        cross_lookback        = gc_lookback,
        adx_min               = short_adx,
    )
    cfg = StrategyConfig(
        trade_size_eth        = trade_size,
        long                  = long_cfg,
        short                 = short_cfg,
        cross_ema_fast        = cross_ema_fast,
        cross_ema_slow        = cross_ema_slow,
        require_volume_spike  = require_vol,
        max_concurrent_trades = max_concurrent,
    )

    with st.spinner(f"Fetching {ASSET_LABELS[symbol]} data & running backtest…"):
        df_primary, df_htf = fetch_data(
            symbol        = symbol,
            primary_tf    = primary_tf,
            date_from     = datetime.combine(date_from, datetime.min.time()),
            date_to       = datetime.combine(date_to,   datetime.min.time()),
            use_synthetic = use_synthetic,
        )
        trades, equity_df = run_backtest(df_primary, df_htf, cfg)
        stats             = compute_stats(trades)
        trades_df         = trades_to_dataframe(trades)

    st.session_state.results = dict(
        trades=trades, trades_df=trades_df, equity_df=equity_df,
        stats=stats, df_primary=df_primary, cfg=cfg,
        symbol=symbol, primary_tf=primary_tf,
        date_from=date_from, date_to=date_to,
    )
    st.success(f"✅ Done — {len(trades)} trades  |  {len(df_primary)} {primary_tf} candles  "
               f"|  {date_from} → {date_to}")

# ─── Header ──────────────────────────────────────────────────────────────────
res     = st.session_state.results
sym_now = res["symbol"] if res else symbol
tf_now  = res["primary_tf"] if res else primary_tf
acol    = ASSET_COLORS.get(sym_now, "#818cf8")

st.markdown(
    f'<div class="hero-title">⚡ CRYPTO STRATEGY BACKTESTER</div>'
    f'<p style="color:#64748b;font-size:0.85rem;margin-top:-4px;">'
    f'<span class="asset-pill {ASSET_PILL.get(sym_now,"pill-eth")}">'
    f'{ASSET_LABELS.get(sym_now,sym_now)}</span>'
    f'<span class="long-badge">LONG</span>&nbsp;'
    f'<span class="short-badge">SHORT</span>&nbsp;'
    f'<span class="cross-badge">Golden/Death Cross</span>&nbsp;'
    f'{tf_now} + {HTF_MAP.get(tf_now,"4h")} · Split config · Partial TP</p>',
    unsafe_allow_html=True,
)

# ─── Layout helpers ───────────────────────────────────────────────────────────
_base = dict(
    template="plotly_dark", paper_bgcolor="#0a0d14", plot_bgcolor="#0d1117",
    font=dict(family="DM Sans", color="#94a3b8"), margin=dict(l=0,r=0,t=40,b=0),
)

# ─── Results ─────────────────────────────────────────────────────────────────
if res:
    stats     = res["stats"]
    trades_df = res["trades_df"]
    equity_df = res["equity_df"]
    df_primary= res["df_primary"]
    trades    = res["trades"]
    cfg       = res["cfg"]
    rsym      = res["symbol"]
    rtf       = res["primary_tf"]
    rhtf      = HTF_MAP.get(rtf,"4h")
    rdfrom    = res["date_from"]
    rdto      = res["date_to"]

    # KPI row
    st.markdown("---")
    kc = st.columns(8)
    kc[0].metric("Total P&L",     f"${stats.get('total_pnl_usd',0):+,.2f}")
    kc[1].metric("Win Rate",      f"{stats.get('win_rate',0):.1f}%",
                 delta=f"{stats.get('win_rate',0)-50:+.1f}%")
    kc[2].metric("Profit Factor", f"{stats.get('profit_factor',0):.2f}")
    kc[3].metric("Total Trades",  str(stats.get('total_trades',0)))
    kc[4].metric("Long WR",       f"{stats.get('long_win_rate',0):.1f}%")
    kc[5].metric("Short WR",      f"{stats.get('short_win_rate',0):.1f}%")
    kc[6].metric("Max Drawdown",  f"${stats.get('max_drawdown_usd',0):,.2f}")
    kc[7].metric("Sharpe",        f"{stats.get('sharpe_ratio',0):.2f}")
    st.markdown("---")

    tab1,tab2,tab3,tab4,tab5,tab6 = st.tabs([
        "📈  EQUITY CURVE",
        "📋  TRADE TABLE",
        "📊  ANALYTICS",
        "🕯️  PRICE CHART",
        "🔬  SIGNAL ANALYSIS",
        "⬇️  EXPORT",
    ])

    # ── Tab 1: Equity ─────────────────────────────────────────────────────────
    with tab1:
        if not equity_df.empty:
            hex_c  = acol.lstrip("#")
            rgb    = tuple(int(hex_c[i:i+2],16) for i in (0,2,4))
            fill_c = f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.08)"

            fig = make_subplots(rows=2,cols=1,shared_xaxes=True,
                                row_heights=[0.75,0.25],vertical_spacing=0.06)
            fig.add_trace(go.Scatter(
                x=equity_df["timestamp"], y=equity_df["cumulative_pnl"],
                mode="lines", name="P&L (USD)",
                line=dict(color=acol,width=2), fill="tozeroy", fillcolor=fill_c,
            ),row=1,col=1)

            eq_idx = equity_df.set_index("timestamp")["cumulative_pnl"]
            def get_eq(ts):
                try: return eq_idx.asof(ts)
                except: return 0

            cdf = trades_df[trades_df["Exit Time"].notna()]
            for label,mask,cm,sm in [("Win",cdf["P&L (USD)"]>0,"#22c55e","circle"),
                                      ("Loss",cdf["P&L (USD)"]<=0,"#ef4444","x")]:
                sub = cdf[mask]
                if not sub.empty:
                    fig.add_trace(go.Scatter(
                        x=sub["Exit Time"], y=[get_eq(t) for t in sub["Exit Time"]],
                        mode="markers", name=label, marker=dict(color=cm,size=7,symbol=sm),
                    ),row=1,col=1)

            fig.add_trace(go.Bar(x=equity_df["timestamp"],y=equity_df["open_trades"],
                name="Open Trades",marker_color="rgba(99,102,241,0.4)"),row=2,col=1)

            fig.update_layout(**{**_base,"legend":dict(orientation="h",y=1.05),
                "hovermode":"x unified","height":500,"margin":dict(l=0,r=0,t=20,b=0)})
            fig.update_xaxes(gridcolor="#1e293b"); fig.update_yaxes(gridcolor="#1e293b")
            st.plotly_chart(fig,use_container_width=True)

            # Cross regime overlay info
            if "cross_regime" in df_primary.columns:
                st.markdown("##### Cross Regime Periods")
                regime_col = df_primary["cross_regime"]
                golden_pct = (regime_col == 1).mean() * 100
                death_pct  = (regime_col == -1).mean() * 100
                neutral_pct= (regime_col == 0).mean() * 100
                rc1,rc2,rc3 = st.columns(3)
                rc1.metric("🟡 Golden Cross regime", f"{golden_pct:.1f}% of candles")
                rc2.metric("💀 Death Cross regime",  f"{death_pct:.1f}% of candles")
                rc3.metric("⬜ Neutral / undefined",  f"{neutral_pct:.1f}% of candles")

    # ── Tab 2: Trade table ────────────────────────────────────────────────────
    with tab2:
        if not trades_df.empty:
            fc1,fc2,fc3 = st.columns(3)
            with fc1: dir_f   = st.multiselect("Direction",["LONG","SHORT"],default=["LONG","SHORT"])
            with fc2: stat_f  = st.multiselect("Status",["TP","SL","PARTIAL_TP","MANUAL"],
                                                default=["TP","SL","PARTIAL_TP","MANUAL"])
            with fc3: score_f = st.slider("Min signal score shown",0.0,15.0,0.0,0.5)

            filt = trades_df[
                trades_df["Direction"].isin(dir_f) &
                trades_df["Status"].isin(stat_f) &
                (trades_df["Signal Score"]>=score_f)
            ].copy()
            st.markdown(f"**{len(filt)} trades** | P&L: **${filt['P&L (USD)'].sum():+,.2f}**")

            def hl(v):
                try:
                    f=float(v)
                    if f>0: return "color:#22c55e"
                    if f<0: return "color:#ef4444"
                except: pass
                return ""

            dcols=["ID","Direction","Entry Time","Exit Time","Entry Price","Exit Price",
                   "TP Price","SL Price","Partial TP","Partial TP Hit","Size (ETH)",
                   "P&L (USD)","P&L (%)","Status","Duration (h)","Signal Score","Signals"]
            st.dataframe(
                filt[dcols].style.applymap(hl,subset=["P&L (USD)","P&L (%)"]).format(
                    {"Entry Price":"${:,.2f}","Exit Price":"${:,.2f}",
                     "TP Price":"${:,.2f}","SL Price":"${:,.2f}","Partial TP":"${:,.2f}",
                     "P&L (USD)":"${:+,.2f}","P&L (%)":"{:+.2f}%",
                     "Signal Score":"{:.1f}"},na_rep="-"),
                use_container_width=True,height=520)

    # ── Tab 3: Analytics ──────────────────────────────────────────────────────
    with tab3:
        # Direction comparison — split stats side by side
        st.markdown("### Long vs Short Comparison")
        lc, mc_col, sc = st.columns(3)
        for col_w, label, mask_fn, color_val in [
            (lc, "LONG",  lambda d: d[d["Direction"]=="LONG"],  "#22c55e"),
            (sc, "SHORT", lambda d: d[d["Direction"]=="SHORT"], "#ef4444"),
        ]:
            sub = mask_fn(trades_df)
            wins = (sub["P&L (USD)"]>0).sum() if len(sub) else 0
            wr   = wins/len(sub)*100 if len(sub) else 0
            pnl  = sub["P&L (USD)"].sum() if len(sub) else 0
            with col_w:
                st.markdown(
                    f'<div style="background:#111827;border:1px solid {"#1a3a27" if label=="LONG" else "#3a1a1a"};'
                    f'border-radius:10px;padding:16px;">'
                    f'<div style="font-family:Space Mono,monospace;font-size:0.8rem;color:{color_val};'
                    f'letter-spacing:2px;text-transform:uppercase;">{label}</div>'
                    f'<div style="font-size:1.5rem;font-family:Space Mono,monospace;margin:8px 0;color:#f0f4ff">'
                    f'{wr:.1f}% WR</div>'
                    f'<div style="font-family:Space Mono,monospace;color:{"#22c55e" if pnl>=0 else "#ef4444"}">'
                    f'${pnl:+,.2f}</div>'
                    f'<div style="color:#64748b;font-size:0.8rem;margin-top:4px">{len(sub)} trades · '
                    f'{wins} wins</div>'
                    f'</div>',
                    unsafe_allow_html=True)

        with mc_col:
            # Cross regime win rates
            if "Signals" in trades_df.columns:
                gc_trades = trades_df[trades_df["Signals"].str.contains("Golden Cross", na=False)]
                dc_trades = trades_df[trades_df["Signals"].str.contains("Death Cross",  na=False)]
                gc_wr = (gc_trades["P&L (USD)"]>0).mean()*100 if len(gc_trades) else 0
                dc_wr = (dc_trades["P&L (USD)"]>0).mean()*100 if len(dc_trades) else 0
                st.markdown(
                    f'<div style="background:#111827;border:1px solid #3a300a;border-radius:10px;padding:16px;">'
                    f'<div style="font-family:Space Mono,monospace;font-size:0.8rem;color:#f59e0b;'
                    f'letter-spacing:2px;text-transform:uppercase;">CROSS TRADES</div>'
                    f'<div style="font-size:0.9rem;margin-top:10px;color:#f0f4ff">'
                    f'🟡 Golden: <b>{len(gc_trades)}</b> trades · <b>{gc_wr:.1f}%</b> WR</div>'
                    f'<div style="font-size:0.9rem;color:#f0f4ff;margin-top:4px">'
                    f'💀 Death: <b>{len(dc_trades)}</b> trades · <b>{dc_wr:.1f}%</b> WR</div>'
                    f'</div>',
                    unsafe_allow_html=True)

        st.markdown("---")
        ca,cb = st.columns(2)
        with ca:
            pnls = trades_df["P&L (USD)"].dropna()
            fig_h = go.Figure(go.Histogram(x=pnls,nbinsx=40,
                marker_color=[acol if v>0 else "#ef4444" for v in pnls]))
            fig_h.update_layout(**{**_base,"title":"P&L Distribution","height":270})
            st.plotly_chart(fig_h,use_container_width=True)

        with cb:
            dd = [{"Direction":d,
                    "Win Rate":(trades_df[trades_df["Direction"]==d]["P&L (USD)"]>0).mean()*100}
                   for d in ["LONG","SHORT"] if len(trades_df[trades_df["Direction"]==d])>0]
            if dd:
                ddf=pd.DataFrame(dd)
                fig_d=go.Figure(go.Bar(x=ddf["Direction"],y=ddf["Win Rate"],
                    marker_color=["#22c55e","#ef4444"],
                    text=[f"{v:.1f}%" for v in ddf["Win Rate"]],textposition="auto"))
                fig_d.update_layout(**{**_base,"title":"Win Rate by Direction",
                    "yaxis_title":"Win Rate %","height":270})
                st.plotly_chart(fig_d,use_container_width=True)

        cc,cd = st.columns(2)
        with cc:
            sc2=trades_df["Status"].value_counts()
            fig_p=go.Figure(go.Pie(labels=sc2.index,values=sc2.values,hole=0.5,
                marker=dict(colors=["#22c55e","#ef4444","#f59e0b","#6366f1"])))
            fig_p.update_layout(**{**_base,"title":"Exit Types","height":270,
                "plot_bgcolor":"#0a0d14"})
            st.plotly_chart(fig_p,use_container_width=True)

        with cd:
            if trades_df["Exit Time"].notna().any():
                mdf=trades_df.dropna(subset=["Exit Time"]).copy()
                mdf["Month"]=pd.to_datetime(mdf["Exit Time"]).dt.to_period("M").astype(str)
                mp=mdf.groupby("Month")["P&L (USD)"].sum().reset_index()
                fig_m=go.Figure(go.Bar(x=mp["Month"],y=mp["P&L (USD)"],
                    marker_color=["#22c55e" if v>=0 else "#ef4444" for v in mp["P&L (USD)"]]))
                fig_m.update_layout(**{**_base,"title":"Monthly P&L","height":270})
                st.plotly_chart(fig_m,use_container_width=True)

        # Full stats grid
        st.markdown("### Full Statistics")
        si=[
            ("Total Trades",    stats.get("total_trades",0),        ""),
            ("Winning",         stats.get("winning_trades",0),      "positive"),
            ("Losing",          stats.get("losing_trades",0),       "negative"),
            ("Win Rate",        f"{stats.get('win_rate',0):.2f}%",  "positive" if stats.get("win_rate",0)>50 else "negative"),
            ("Total P&L",       f"${stats.get('total_pnl_usd',0):+,.2f}", "positive" if stats.get("total_pnl_usd",0)>0 else "negative"),
            ("Avg Win",         f"${stats.get('avg_win_usd',0):,.2f}",  "positive"),
            ("Avg Loss",        f"${stats.get('avg_loss_usd',0):,.2f}", "negative"),
            ("Profit Factor",   f"{stats.get('profit_factor',0):.3f}",  "positive" if stats.get("profit_factor",0)>1 else "negative"),
            ("Max Drawdown",    f"${stats.get('max_drawdown_usd',0):,.2f}","negative"),
            ("Sharpe Ratio",    f"{stats.get('sharpe_ratio',0):.3f}",   "positive" if stats.get("sharpe_ratio",0)>0 else "negative"),
            ("Avg Duration",    f"{stats.get('avg_duration_hours',0):.1f}h",""),
            ("TP Exits",        stats.get("tp_exits",0),             "positive"),
            ("SL Exits",        stats.get("sl_exits",0),             "negative"),
            ("Partial TP",      stats.get("partial_tp_exits",0),     ""),
            ("Long Trades",     stats.get("long_trades",0),          ""),
            ("Short Trades",    stats.get("short_trades",0),         ""),
            ("Long Win Rate",   f"{stats.get('long_win_rate',0):.1f}%", ""),
            ("Short Win Rate",  f"{stats.get('short_win_rate',0):.1f}%",""),
            ("Best Trade",      f"${stats.get('best_trade_usd',0):+,.2f}","positive"),
            ("Worst Trade",     f"${stats.get('worst_trade_usd',0):+,.2f}","negative"),
            ("Avg Score",       f"{stats.get('avg_signal_score',0):.2f}",""),
        ]
        g4=st.columns(4)
        for idx,(label,value,sent) in enumerate(si):
            col={"positive":"#22c55e","negative":"#ef4444"}.get(sent,"#94a3b8")
            with g4[idx%4]:
                st.markdown(
                    f'<div style="background:#111827;border:1px solid #1e293b;border-radius:8px;'
                    f'padding:12px 14px;margin-bottom:8px">'
                    f'<div style="font-size:0.68rem;color:#64748b;letter-spacing:1px;text-transform:uppercase">{label}</div>'
                    f'<div style="font-family:Space Mono,monospace;font-size:1.05rem;color:{col};margin-top:4px">{value}</div>'
                    f'</div>',unsafe_allow_html=True)

    # ── Tab 4: Price chart ────────────────────────────────────────────────────
    with tab4:
        if not df_primary.empty:
            n_c   = st.slider("Candles to display",100,min(2000,len(df_primary)),500)
            df_plt= df_primary.tail(n_c).copy()

            fig_px=make_subplots(rows=3,cols=1,shared_xaxes=True,
                                  row_heights=[0.6,0.2,0.2],vertical_spacing=0.04)
            fig_px.add_trace(go.Candlestick(
                x=df_plt["timestamp"],open=df_plt["open"],high=df_plt["high"],
                low=df_plt["low"],close=df_plt["close"],name=rsym,
                increasing_line_color="#22c55e",decreasing_line_color="#ef4444",
            ),row=1,col=1)

            # Signal EMAs
            for cn,cc2,cn2 in [("ema_fast","#6366f1","EMA sig fast"),
                                ("ema_slow","#a78bfa","EMA sig slow")]:
                if cn in df_plt:
                    fig_px.add_trace(go.Scatter(x=df_plt["timestamp"],y=df_plt[cn],
                        line=dict(color=cc2,width=1),name=cn2),row=1,col=1)

            # Cross EMAs (50/200)
            for cn,cc2,cn2 in [("cross_ema_fast","#f59e0b","EMA cross fast"),
                                ("cross_ema_slow","#ef4444","EMA cross slow")]:
                if cn in df_plt:
                    fig_px.add_trace(go.Scatter(x=df_plt["timestamp"],y=df_plt[cn],
                        line=dict(color=cc2,width=1.5,dash="dot"),name=cn2),row=1,col=1)

            # Bollinger Bands
            if "bb_upper" in df_plt:
                fig_px.add_trace(go.Scatter(x=df_plt["timestamp"],y=df_plt["bb_upper"],
                    line=dict(color="rgba(148,163,184,0.25)",width=1,dash="dot"),name="BB Upper"),row=1,col=1)
                fig_px.add_trace(go.Scatter(x=df_plt["timestamp"],y=df_plt["bb_lower"],
                    line=dict(color="rgba(148,163,184,0.25)",width=1,dash="dot"),
                    fill="tonexty",fillcolor="rgba(148,163,184,0.03)",name="BB Lower"),row=1,col=1)

            # Golden/Death cross markers
            if "golden_cross_event" in df_plt:
                gc_rows = df_plt[df_plt["golden_cross_event"]]
                if not gc_rows.empty:
                    fig_px.add_trace(go.Scatter(
                        x=gc_rows["timestamp"],
                        y=gc_rows["cross_ema_fast"],
                        mode="markers",name="Golden Cross",
                        marker=dict(symbol="star",color="#f59e0b",size=14,
                                    line=dict(color="#fbbf24",width=1)),
                    ),row=1,col=1)
            if "death_cross_event" in df_plt:
                dc_rows = df_plt[df_plt["death_cross_event"]]
                if not dc_rows.empty:
                    fig_px.add_trace(go.Scatter(
                        x=dc_rows["timestamp"],
                        y=dc_rows["cross_ema_fast"],
                        mode="markers",name="Death Cross",
                        marker=dict(symbol="x",color="#ef4444",size=14,
                                    line=dict(color="#f87171",width=2)),
                    ),row=1,col=1)

            # Trade entry markers
            ps,pe=df_plt["timestamp"].min(),df_plt["timestamp"].max()
            vt=[t for t in trades if t.entry_time>=ps and (t.exit_time is None or t.exit_time<=pe)]
            for entries,direction,cm,sym_m in [
                ([t for t in vt if t.direction==TradeDirection.LONG],"LONG","#22c55e","triangle-up"),
                ([t for t in vt if t.direction==TradeDirection.SHORT],"SHORT","#ef4444","triangle-down"),
            ]:
                if entries:
                    fig_px.add_trace(go.Scatter(
                        x=[t.entry_time for t in entries],y=[t.entry_price for t in entries],
                        mode="markers",name=f"{direction} Entry",
                        marker=dict(symbol=sym_m,color=cm,size=9),
                    ),row=1,col=1)

            if "rsi" in df_plt:
                fig_px.add_trace(go.Scatter(x=df_plt["timestamp"],y=df_plt["rsi"],
                    line=dict(color="#a78bfa",width=1.5),name="RSI"),row=2,col=1)
                fig_px.add_hline(y=70,line_dash="dot",line_color="#ef4444",opacity=0.4,row=2,col=1)
                fig_px.add_hline(y=30,line_dash="dot",line_color="#22c55e",opacity=0.4,row=2,col=1)

            fig_px.add_trace(go.Bar(x=df_plt["timestamp"],y=df_plt["volume"],
                marker_color="rgba(99,102,241,0.35)",name="Volume"),row=3,col=1)

            fig_px.update_layout(**{**_base,"height":720,
                "xaxis_rangeslider_visible":False,
                "legend":dict(orientation="h",y=1.02),
                "margin":dict(l=0,r=0,t=20,b=0)})
            fig_px.update_xaxes(gridcolor="#1e293b"); fig_px.update_yaxes(gridcolor="#1e293b")
            st.plotly_chart(fig_px,use_container_width=True)
            st.caption("⭐ Golden Cross event  ✕ Death Cross event  ▲ Long entry  ▼ Short entry  "
                       "— — EMA cross fast/slow (dashed)  — EMA signal fast/slow (solid)")

    # ── Tab 5: Signal analysis ────────────────────────────────────────────────
    with tab5:
        if not trades_df.empty:
            fig_sc=px.scatter(trades_df.dropna(subset=["Signal Score","P&L (USD)"]),
                x="Signal Score",y="P&L (USD)",color="Direction",
                color_discrete_map={"LONG":"#22c55e","SHORT":"#ef4444"},
                size="Duration (h)",hover_data=["Entry Time","Status","Signals"],
                template="plotly_dark",title="Signal Score vs P&L")
            fig_sc.update_layout(**{**_base,"height":380,"margin":dict(l=0,r=0,t=40,b=0)})
            fig_sc.add_hline(y=0,line_dash="dot",line_color="#64748b",opacity=0.5)
            st.plotly_chart(fig_sc,use_container_width=True)

            def cnt(s):
                from collections import Counter
                a=[]
                for r in s: a.extend([x.strip() for x in str(r).split("|") if x.strip()])
                return Counter(a)

            ws=cnt(trades_df[trades_df["P&L (USD)"]>0]["Signals"].dropna())
            ls=cnt(trades_df[trades_df["P&L (USD)"]<=0]["Signals"].dropna())

            cs1,cs2=st.columns(2)
            for col_s,sigs,cc2,lb in [(cs1,ws,"#22c55e","✅ Winning"),(cs2,ls,"#ef4444","❌ Losing")]:
                with col_s:
                    st.markdown(f"**{lb} signals**")
                    if sigs:
                        sdf=pd.DataFrame(sigs.most_common(12),columns=["Signal","Count"])
                        fig_s=px.bar(sdf,x="Count",y="Signal",orientation="h",
                            color_discrete_sequence=[cc2],template="plotly_dark")
                        fig_s.update_layout(**{**_base,"height":320,"margin":dict(l=0,r=0,t=20,b=0)})
                        st.plotly_chart(fig_s,use_container_width=True)

            # Cross signal performance breakdown
            st.markdown("### Cross Signal Performance")
            cross_rows = []
            for ctype in ["Golden Cross regime","Golden Cross FRESH","Death Cross regime","Death Cross FRESH",
                          "HTF Golden Cross","HTF Death Cross"]:
                sub = trades_df[trades_df["Signals"].str.contains(ctype.split("(")[0], na=False)]
                if len(sub) > 0:
                    cross_rows.append({
                        "Signal": ctype, "Trades": len(sub),
                        "Win Rate": f"{(sub['P&L (USD)']>0).mean()*100:.1f}%",
                        "Total P&L": f"${sub['P&L (USD)'].sum():+,.2f}",
                        "Avg P&L": f"${sub['P&L (USD)'].mean():+,.2f}",
                    })
            if cross_rows:
                st.dataframe(pd.DataFrame(cross_rows),use_container_width=True,hide_index=True)
            else:
                st.caption("No cross signal trades in this backtest period.")

            fig_score=go.Figure()
            for outcome,cc2 in [("Win","#22c55e"),("Loss","#ef4444")]:
                sub=trades_df[trades_df["P&L (USD)"]>0] if outcome=="Win" else trades_df[trades_df["P&L (USD)"]<=0]
                fig_score.add_trace(go.Histogram(x=sub["Signal Score"],name=outcome,
                    marker_color=cc2,opacity=0.7,nbinsx=20))
            fig_score.update_layout(**{**_base,"barmode":"overlay",
                "title":"Score Distribution by Outcome","height":270,
                "margin":dict(l=0,r=0,t=40,b=0)})
            st.plotly_chart(fig_score,use_container_width=True)

    # ── Tab 6: Export ─────────────────────────────────────────────────────────
    with tab6:
        st.markdown("### ⬇️ Export Options")
        st.markdown("---")

        # ── Row 1: setup TXT + trades CSV ─────────────────────────────────────
        ec1,ec2=st.columns(2)

        with ec1:
            st.markdown('<div class="export-box">', unsafe_allow_html=True)
            st.markdown("#### 📄 Strategy Setup — TXT")
            st.markdown("Full split LONG/SHORT config + cross settings + backtest summary.")
            setup_txt = build_setup_txt(cfg, stats, rsym, rtf, rdfrom, rdto)
            fname_txt = f"setup_{rsym.replace('/','_')}_{rtf}_{rdfrom}_{rdto}.txt"
            st.download_button("⬇ Download setup.txt", data=setup_txt,
                               file_name=fname_txt, mime="text/plain",
                               use_container_width=True)
            with st.expander("Preview setup.txt"):
                st.code(setup_txt, language=None)
            st.markdown('</div>', unsafe_allow_html=True)

        with ec2:
            st.markdown('<div class="export-box">', unsafe_allow_html=True)
            st.markdown("#### 📊 All Trades — CSV")
            st.markdown(f"Complete trade log.  **{len(trades_df)} trades** ready to export.")
            csv_df = trades_df.copy()
            csv_df.insert(0,"Asset",  rsym)
            csv_df.insert(1,"Primary TF", rtf)
            csv_df.insert(2,"Confirm TF", rhtf)
            csv_df.insert(3,"Date From",  str(rdfrom))
            csv_df.insert(4,"Date To",    str(rdto))
            fname_csv = f"trades_{rsym.replace('/','_')}_{rtf}_{rdfrom}_{rdto}.csv"
            st.download_button("⬇ Download trades.csv",
                               data=csv_df.to_csv(index=False).encode("utf-8"),
                               file_name=fname_csv, mime="text/csv",
                               use_container_width=True)
            preview=["ID","Direction","Entry Time","Exit Time",
                     "Entry Price","Exit Price","P&L (USD)","Status","Signal Score"]
            st.dataframe(trades_df[preview].head(10).style.format(
                {"Entry Price":"${:,.2f}","Exit Price":"${:,.2f}",
                 "P&L (USD)":"${:+,.2f}"},na_rep="-"),
                use_container_width=True,height=270)
            st.caption(f"First 10 of {len(trades_df)} trades")
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")

        # ── Row 2: summary stats CSV ───────────────────────────────────────────
        st.markdown("#### 📈 Summary Statistics — CSV")
        sdf=pd.DataFrame([{"Asset":rsym,"Primary TF":rtf,"Confirm TF":rhtf,
            "Date From":str(rdfrom),"Date To":str(rdto),
            **{k:round(v,4) if isinstance(v,float) else v for k,v in stats.items()}}])
        st.download_button("⬇ Download summary_stats.csv",
                           data=sdf.to_csv(index=False).encode("utf-8"),
                           file_name=f"stats_{rsym.replace('/','_')}_{rtf}_{rdfrom}_{rdto}.csv",
                           mime="text/csv")

        st.markdown("---")

        # ── Row 3: Trading Bot export ──────────────────────────────────────────
        st.markdown("#### 🤖 Export as Trading Bot (Python)")
        st.markdown(
            '<div class="export-box">',
            unsafe_allow_html=True,
        )

        bot_cols = st.columns([2, 1])
        with bot_cols[0]:
            st.markdown(
                "Generates a **self-contained Python trading bot** with your exact strategy "
                "baked in. The bot connects to Binance via `ccxt`, fetches live candles, "
                "computes all indicators identically to the backtester, scores signals, "
                "and manages positions — including partial TP, SL-to-entry, and intra-candle "
                "high/low TP/SL detection."
            )
            st.markdown(
                "**Features of the exported bot:**\n"
                "- ✅ Exact indicator logic (RSI · MACD · BB · EMA · StochRSI · ADX · OBV · Golden/Death Cross)\n"
                "- ✅ Split LONG/SHORT config with independent TP/SL & partial TP\n"
                "- ✅ Intra-candle high/low TP & SL detection (same as backtester)\n"
                "- ✅ Conservative SL priority when both SL & TP touched on same candle\n"
                "- ✅ State persisted to `bot_state.json` (survives restarts)\n"
                "- ✅ `DRY_RUN = True` mode (no real orders) for safe testing\n"
                "- ✅ Timestamped log file + console output\n"
                "- ✅ Runs in a loop, sleeps until next candle close"
            )

        with bot_cols[1]:
            st.markdown("**Quick start:**")
            asset_lower = rsym.split("/")[0].lower()
            bot_fname   = f"{asset_lower}_bot_{rtf}.py"
            st.code(
                f"pip install ccxt pandas numpy\n"
                f"# Edit API keys in {bot_fname}\n"
                f"# Set DRY_RUN = True first!\n"
                f"python {bot_fname}",
                language="bash",
            )
            st.markdown(
                '<div style="background:#1f1a0d;border:1px solid #3a300a;border-radius:6px;'
                'padding:10px 14px;margin-top:8px;font-size:0.8rem;color:#f59e0b;">'
                '⚠️ <strong>Always test with DRY_RUN = True</strong> and on a '
                'testnet before using real funds. Past backtest results do not '
                'guarantee live performance.'
                '</div>',
                unsafe_allow_html=True,
            )

        # Generate bot code
        bot_code = export_bot(cfg, rsym, rtf)
        st.download_button(
            label=f"⬇ Download {bot_fname}",
            data=bot_code.encode("utf-8"),
            file_name=bot_fname,
            mime="text/x-python",
            use_container_width=True,
        )

        with st.expander(f"Preview {bot_fname}  ({len(bot_code.splitlines())} lines)"):
            st.code(bot_code, language="python")

        st.markdown('</div>', unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align:center;padding:80px 40px;background:#0d1117;border:1px solid #1e293b;
                border-radius:12px;margin-top:40px">
        <div style="font-size:3rem">⚡</div>
        <div style="font-family:'Space Mono',monospace;font-size:1.3rem;color:#f0f4ff;margin:16px 0">
            Configure & Run Your Backtest
        </div>
        <div style="color:#64748b;max-width:580px;margin:0 auto;line-height:1.7;font-size:0.95rem">
            Each direction — <span style="color:#22c55e;font-weight:600">LONG</span> and
            <span style="color:#ef4444;font-weight:600">SHORT</span> — has its own independent
            TP/SL, signal thresholds, partial TP, and ADX settings.
            <br><br>
            <span style="color:#f59e0b;font-weight:600">Golden Cross</span> and
            <span style="color:#ef4444;font-weight:600">Death Cross</span> are detected automatically
            and score as bonus signals — or can be made a hard requirement to enter a trade.
            <br><br>
            Works with <code style="background:#1e293b;padding:2px 6px;border-radius:4px">synthetic data</code>
            out of the box, or install <code style="background:#1e293b;padding:2px 6px;border-radius:4px">
            pip install ccxt</code> for live Binance data.
        </div>
    </div>
    """, unsafe_allow_html=True)
