import streamlit as st
import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timezone

st.set_page_config(page_title="BTC Prediction Lab", page_icon="₿", layout="wide")
st.title("₿ BTC Prediction Lab")
st.caption("Mobile-friendly research dashboard • No trading execution • No BRTI feed")

st.warning(
    "This version uses exchange BTC prices as predictive proxies, not the official "
    "Polymarket US settlement benchmark. Scores are heuristic, not probabilities."
)

@st.cache_data(ttl=10)
def load_market():
    errors = []
    # Binance can be unavailable from some cloud-hosting regions.
    # Try alternate public exchanges automatically.
    candidates = [
        ("coinbase", "BTC/USD"),
        ("kraken", "BTC/USD"),
        ("binance", "BTC/USDT"),
    ]
    for exchange_id, symbol in candidates:
        try:
            ex_class = getattr(ccxt, exchange_id)
            ex = ex_class({"enableRateLimit": True, "timeout": 12000})
            candles = ex.fetch_ohlcv(symbol, timeframe="1m", limit=180)
            book = ex.fetch_order_book(symbol, limit=20)
            trades = ex.fetch_trades(symbol, limit=200)
            if not candles or len(candles) < 55:
                raise RuntimeError("Insufficient candle history")
            df = pd.DataFrame(candles, columns=["timestamp","open","high","low","close","volume"])
            return df, book, trades, exchange_id, symbol
        except Exception as exc:
            errors.append(f"{exchange_id}: {str(exc)[:180]}")
    raise RuntimeError("All public exchange connections failed. " + " | ".join(errors))

def score_market(df, book, trades):
    c = df["close"]
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = (100 - 100/(1+rs)).fillna(50)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([
        df.high-df.low,
        (df.high-df.close.shift()).abs(),
        (df.low-df.close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    vol_avg = df.volume.rolling(30).mean().iloc[-1]
    vol_ratio = float(df.volume.iloc[-1] / vol_avg) if vol_avg and vol_avg > 0 else 1.0
    trend = (0.5 if ema9.iloc[-1] > ema21.iloc[-1] else -0.5) + (0.5 if ema21.iloc[-1] > ema50.iloc[-1] else -0.5)
    momentum = float(np.clip((rsi.iloc[-1]-50)/15, -1, 1))
    macd_n = float(np.clip(((macd-macd_sig).iloc[-1] / max(float(atr.iloc[-1]), 1e-9))*8, -1, 1))
    vwap_proxy = (df.close*df.volume).tail(30).sum()/max(df.volume.tail(30).sum(), 1e-9)
    vwap = 1 if c.iloc[-1] > vwap_proxy else -1
    vol_dir = float(np.sign(df.close.iloc[-1]-df.open.iloc[-1])*np.clip((vol_ratio-1)/2, 0, 1))
    hi, lo = float(df.high.iloc[-21:-1].max()), float(df.low.iloc[-21:-1].min())
    pos = (float(c.iloc[-1])-lo)/max(hi-lo, 1e-9)
    structure = .7 if pos > .75 else -.7 if pos < .25 else float((pos-.5)*1.2)
    bids, asks = book.get("bids", [])[:10], book.get("asks", [])[:10]
    bq = sum(float(x[1]) for x in bids)
    aq = sum(float(x[1]) for x in asks)
    book_imb = (bq-aq)/max(bq+aq, 1e-9)
    buy = sum(float(t.get("amount") or 0) for t in trades if t.get("side") == "buy")
    sell = sum(float(t.get("amount") or 0) for t in trades if t.get("side") == "sell")
    trade_imb = (buy-sell)/max(buy+sell, 1e-9)
    tech = 100*(.25*trend + .20*momentum + .15*macd_n + .15*vwap + .10*vol_dir + .15*structure)
    flow = 50*book_imb + 50*trade_imb
    scalp = float(np.clip(.65*(.8*tech+.2*flow)+.35*flow, -100, 100))
    settle = float(np.clip(.8*tech+.2*flow, -100, 100))
    return {
        "price": float(c.iloc[-1]), "rsi": float(rsi.iloc[-1]),
        "volume_ratio": vol_ratio, "atr": float(atr.iloc[-1]),
        "technical": tech, "orderflow": flow,
        "scalp": scalp, "settlement": settle,
        "swing_high": hi, "swing_low": lo,
        "book_imbalance": book_imb, "trade_imbalance": trade_imb,
        "ema9": float(ema9.iloc[-1]), "ema21": float(ema21.iloc[-1]),
        "ema50": float(ema50.iloc[-1])
    }

def label(score):
    return "UP BIAS" if score >= 18 else "DOWN BIAS" if score <= -18 else "NEUTRAL"

try:
    df, book, trades, exchange_name, symbol = load_market()
    f = score_market(df, book, trades)
    st.success(f"Market data connected: {exchange_name.upper()} • {symbol}")
    st.caption("Last refreshed: " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    a,b,c = st.columns(3)
    a.metric("BTC price", f"${f['price']:,.2f}")
    b.metric("RSI (14)", f"{f['rsi']:.1f}")
    c.metric("Volume vs 30m avg", f"{f['volume_ratio']:.2f}x")
    st.subheader("Directional assessments")
    x,y = st.columns(2)
    x.metric("30–90 sec scalp score", f"{f['scalp']:+.1f}/100", label(f["scalp"]))
    y.metric("5-minute settlement bias", f"{f['settlement']:+.1f}/100", label(f["settlement"]))
    st.caption("Uncalibrated heuristic scores, not win probabilities or trade instructions.")
    st.subheader("Market structure")
    z1,z2,z3 = st.columns(3)
    z1.metric("EMA 9 / 21", "Above" if f["ema9"] > f["ema21"] else "Below")
    z2.metric("EMA 21 / 50", "Above" if f["ema21"] > f["ema50"] else "Below")
    z3.metric("ATR (1m)", f"${f['atr']:,.2f}")
    z4,z5 = st.columns(2)
    z4.metric("Prior swing high", f"${f['swing_high']:,.2f}")
    z5.metric("Prior swing low", f"${f['swing_low']:,.2f}")
    chart = df.copy()
    chart.index = pd.to_datetime(chart.timestamp, unit="ms", utc=True)
    st.line_chart(chart["close"].tail(90))
    st.subheader("Polymarket contract notes")
    st.info("This starter does not automatically fetch Polymarket US quotes yet. Enter the current market quotes for comparison. These are not settlement benchmark values.")
    p1,p2,p3 = st.columns(3)
    up = p1.number_input("UP price (¢)", min_value=0.0, max_value=100.0, value=50.0, step=1.0)
    down = p2.number_input("DOWN price (¢)", min_value=0.0, max_value=100.0, value=50.0, step=1.0)
    ref = p3.number_input("Opening reference ($)", min_value=0.0, value=0.0, step=10.0)
    st.write(f"UP: {up:.0f}¢ • DOWN: {down:.0f}¢ • Opening reference: ${ref:,.2f}")
    st.caption("Market quotes are affected by spread, liquidity, fees and trader expectations.")
    st.subheader("Signal components")
    comp = pd.DataFrame({
        "Component": ["Technical composite","Order-flow composite","Book imbalance","Trade imbalance"],
        "Score": [f["technical"],f["orderflow"],100*f["book_imbalance"],100*f["trade_imbalance"]]
    }).set_index("Component")
    st.bar_chart(comp)
    if st.button("Refresh market data"):
        st.cache_data.clear()
        st.rerun()
except Exception as e:
    st.error("Could not retrieve public BTC market data from the supported exchanges.")
    st.code(str(e))
    st.info("The app tries Coinbase, Kraken, then Binance. If all are unavailable, try refreshing later.")
