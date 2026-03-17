"""
dashboard/app.py — Stock Price Predictor
Safe version: all API calls wrapped, no crash on startup
"""

import os, sys
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import plotly.graph_objects as go
import requests
import streamlit as st

# ── Safe imports with user-friendly error ─────────────────────────────────────
try:
    from utils.stock_universe import UNIVERSE, search_symbols, get_display_name
except Exception as e:
    st.error(f"❌ Could not load stock_universe.py: {e}")
    st.stop()

try:
    from utils.daily_refresh import last_refresh_date
except Exception as e:
    # Not critical — define a fallback
    def last_refresh_date(s): return "unknown"

API_BASE  = os.getenv("API_BASE", "http://localhost:8001")
PLOTS_DIR = ROOT / "data" / "plots"

st.set_page_config(page_title="Stock Predictor", page_icon="📈", layout="wide")


# ── API helper — never crashes the app ────────────────────────────────────────
def api_get(path, params=None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=300)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        return None          # silent — show banner below
    except Exception:
        return None


# ── Page header ───────────────────────────────────────────────────────────────
st.title("📈 Stock Price Predictor")
st.caption(f"LSTM · Live Data · {datetime.now().strftime('%d %b %Y  %H:%M')}")

# API status badge — non-blocking
health = api_get("/health")
if health:
    st.success("✅ API Online")
else:
    st.warning("⚠️ API offline — start it with:  `uvicorn api.main:app --port 8001 --reload`")

st.divider()

# ── Search + Category ──────────────────────────────────────────────────────────
st.subheader("🔍 Select a Stock")
sc, cc = st.columns([2, 1])

with sc:
    query = st.text_input("Search by name or symbol", placeholder="e.g. Reliance, BTC, EUR, AAPL")

with cc:
    cat_labels = {k: v["label"] for k, v in UNIVERSE.items()}
    selected_label = st.selectbox("Category", list(cat_labels.values()))
    cat_key = next(k for k, v in cat_labels.items() if v == selected_label)

# ── Ticker selection ───────────────────────────────────────────────────────────
if "ticker" not in st.session_state:
    st.session_state["ticker"] = "AAPL"

if query and len(query) >= 2:
    results = search_symbols(query)
    if results:
        opts = {f"{r['name']}  ({r['symbol']})  [{r['category']}]": r["symbol"] for r in results}
        chosen = st.selectbox(f"Found {len(results)} result(s)", list(opts.keys()))
        st.session_state["ticker"] = opts[chosen]
    else:
        st.info("No matches found. Try a different term.")
else:
    stocks = UNIVERSE[cat_key]["stocks"]
    st.write(f"**{selected_label}**")

    # 5-column grid buttons
    for i in range(0, len(stocks), 5):
        row = stocks[i:i+5]
        cols = st.columns(5)
        for col, s in zip(cols, row):
            if col.button(s["symbol"], key=f"g_{s['symbol']}", help=s["name"],
                          use_container_width=True):
                st.session_state["ticker"] = s["symbol"]

    # Dropdown
    sym_map = {f"{s['name']}  ({s['symbol']})": s["symbol"] for s in stocks}
    current = st.session_state["ticker"]
    default_label = next((k for k, v in sym_map.items() if v == current),
                         list(sym_map.keys())[0])
    chosen = st.selectbox("Or select from dropdown",
                          list(sym_map.keys()),
                          index=list(sym_map.keys()).index(default_label))
    # Only update from dropdown if no grid button was pressed this run
    if chosen:
        st.session_state["ticker"] = sym_map[chosen]

ticker = st.session_state["ticker"]
name   = get_display_name(ticker)

st.divider()

# ── Live price banner ──────────────────────────────────────────────────────────
st.subheader(f"{name}  `{ticker}`")

hist5 = api_get("/history", params={"ticker": ticker, "period": "5d"})
if hist5 and hist5.get("close") and len(hist5["close"]) >= 2:
    closes = hist5["close"]
    last, prev = closes[-1], closes[-2]
    chg = (last - prev) / prev * 100 if prev else 0
    highs = hist5.get("high", [last])
    lows  = hist5.get("low",  [last])
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Last Price",  f"{last:.4f}")
    b2.metric("Change",      f"{chg:+.2f}%", delta=f"{chg:+.2f}%")
    b3.metric("5-Day High",  f"{max(highs):.4f}")
    b4.metric("5-Day Low",   f"{min(lows):.4f}")
elif hist5 is None:
    st.info("Start the API to see live prices.")

st.divider()

# ── Model controls ─────────────────────────────────────────────────────────────
st.subheader("⚙️ Train & Predict")

mc1, mc2, mc3 = st.columns(3)
with mc1:
    epochs = st.slider("Epochs", 10, 100, 30, step=5)
with mc2:
    seq_len = st.slider("Look-back (days)", 10, 90, 30, step=5)
with mc3:
    train_period = st.selectbox("Training period", ["3mo", "6mo", "1y", "2y"], index=1)

t1, t2 = st.columns(2)

with t1:
    if st.button("🚀 Train Model", use_container_width=True, type="primary"):
        if not health:
            st.error("API is offline. Cannot train.")
        else:
            with st.spinner(f"Training {ticker} · {epochs} epochs…"):
                res = api_get("/train", params={
                    "ticker": ticker, "epochs": epochs, "seq_len": seq_len
                })
            if res:
                st.success("✅ Training complete!")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("RMSE",           f"{res['rmse']:.4f}")
                m2.metric("MAE",            f"{res['mae']:.4f}")
                m3.metric("Trend Accuracy", f"{res['trend_accuracy']*100:.1f}%")
                m4.metric("Epochs",         res["epochs_trained"])

with t2:
    if st.button("🔮 Predict Next Day", use_container_width=True):
        if not health:
            st.error("API is offline. Cannot predict.")
        else:
            with st.spinner(f"Predicting {ticker}…"):
                pred = api_get("/predict", params={"ticker": ticker, "seq_len": seq_len})
            if pred:
                st.success("Prediction ready!")
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Last Close",  f"{pred['last_close']:.4f}")
                p2.metric("Predicted",   f"{pred['predicted_price']:.4f}",
                          delta=f"{pred['predicted_change']:+.2f}%")
                p3.metric("Trend",       "🟢 UP" if pred["trend"] == "UP" else "🔴 DOWN")
                p4.metric("Confidence",  f"{pred['confidence']*100:.0f}%")

st.divider()

# ── Price chart ────────────────────────────────────────────────────────────────
st.subheader(f"📊 {ticker} Price Chart")

period = st.radio("Chart period", ["5d", "1mo", "3mo", "6mo", "1y"],
                  horizontal=True, index=1)
hist = api_get("/history", params={"ticker": ticker, "period": period})

if hist and hist.get("dates"):
    tab1, tab2 = st.tabs(["🕯 Candlestick", "📈 Line"])

    with tab1:
        fig = go.Figure(go.Candlestick(
            x=hist["dates"],
            open=hist["open"], high=hist["high"],
            low=hist["low"],   close=hist["close"],
            increasing_line_color="#00c853",
            decreasing_line_color="#ff1744",
        ))
        fig.update_layout(height=420, margin=dict(l=0,r=0,t=10,b=0),
                          xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig2 = go.Figure(go.Scatter(
            x=hist["dates"], y=hist["close"],
            mode="lines", fill="tozeroy",
            line=dict(color="#2196F3", width=2),
            fillcolor="rgba(33,150,243,0.07)",
        ))
        fig2.update_layout(height=420, margin=dict(l=0,r=0,t=10,b=0),
                           showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Volume
    fig3 = go.Figure(go.Bar(
        x=hist["dates"], y=hist["volume"], marker_color="#90caf9"
    ))
    fig3.update_layout(height=140, margin=dict(l=0,r=0,t=0,b=0),
                       showlegend=False, yaxis_title="Volume")
    st.plotly_chart(fig3, use_container_width=True)

elif health:
    st.info("No chart data yet.")

st.divider()

# ── Training plots ─────────────────────────────────────────────────────────────
with st.expander("📉 Training Plots (last run)"):
    i1 = PLOTS_DIR / f"{ticker}_predictions.png"
    i2 = PLOTS_DIR / f"{ticker}_loss_curve.png"
    i3 = PLOTS_DIR / f"{ticker}_trend.png"
    if any(p.exists() for p in [i1, i2, i3]):
        cc1, cc2, cc3 = st.columns(3)
        if i1.exists(): cc1.image(str(i1), caption="Actual vs Predicted",  use_column_width=True)
        if i2.exists(): cc2.image(str(i2), caption="Loss Curve",           use_column_width=True)
        if i3.exists(): cc3.image(str(i3), caption="Trend",                use_column_width=True)
    else:
        st.info("No plots yet. Train the model first.")

with st.expander("📋 Last Training Metrics"):
    m = api_get("/metrics", params={"ticker": ticker})
    if m:
        st.json(m)
    else:
        st.info("No metrics yet. Train the model first.")

st.caption("Stock Predictor · LSTM · PyTorch · FastAPI · Streamlit")