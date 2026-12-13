"""AURUM Signal Desk - single-file Streamlit app (no folders needed)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import yfinance as yf
except Exception:
    yf = None



# ========== SETTINGS ==========
APP_NAME = "AURUM Signal Desk"
APP_TAGLINE = "Indicator-based market analysis for Quotex & Pocket Option"

PLATFORMS = ["Quotex", "Pocket Option"]

# Display name -> Yahoo Finance symbol
PAIRS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "USDCAD=X",
    "USD/CHF": "USDCHF=X",
    "NZD/USD": "NZDUSD=X",
    "EUR/JPY": "EURJPY=X",
    "GBP/JPY": "GBPJPY=X",
    "EUR/GBP": "EURGBP=X",
    "Gold (XAU/USD)": "GC=F",
    "Bitcoin (BTC/USD)": "BTC-USD",
    "Ethereum (ETH/USD)": "ETH-USD",
}

# Display name -> yfinance interval
TIMEFRAMES = {
    "1 Minute": "1m",
    "5 Minutes": "5m",
    "15 Minutes": "15m",
}

INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15}
EXPIRY_TEXT = {"1m": "1 minute", "5m": "5 minutes", "15m": "15 minutes"}

TIMEZONES = [
    "UTC",
    "Asia/Karachi",
    "Asia/Kolkata",
    "Asia/Dubai",
    "Asia/Dhaka",
    "Europe/London",
    "America/New_York",
]

MIN_CANDLES = 60          # minimum candles needed for indicators
SIGNAL_THRESHOLD = 0.20   # |score| below this => NO TRADE
STALE_MINUTES = 20        # warn if last candle is older than this
HISTORY_LIMIT = 25



# ========== INDICATORS ==========
def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    avg_up = up.ewm(alpha=1 / n, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / n, adjust=False).mean()
    rs = avg_up / avg_down.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = np.where(avg_down == 0, np.where(avg_up > 0, 100.0, 50.0), out)
    return pd.Series(out, index=close.index).fillna(50.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = close.rolling(n).mean()
    std = close.rolling(n).std(ddof=0)
    return mid + k * std, mid, mid - k * std


def stochastic(high, low, close, n: int = 14, d: int = 3):
    lowest = low.rolling(n).min()
    highest = high.rolling(n).max()
    rng = (highest - lowest).replace(0, np.nan)
    k = 100 * (close - lowest) / rng
    k = k.fillna(50.0)
    return k, k.rolling(d).mean().fillna(50.0)


def atr(high, low, close, n: int = 14) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c, h, l = out["Close"], out["High"], out["Low"]
    out["ema9"] = ema(c, 9)
    out["ema21"] = ema(c, 21)
    out["ema50"] = ema(c, 50)
    out["rsi"] = rsi(c, 14)
    out["macd"], out["macd_sig"], out["macd_hist"] = macd(c)
    out["bb_up"], out["bb_mid"], out["bb_low"] = bollinger(c)
    out["stoch_k"], out["stoch_d"] = stochastic(h, l, c)
    out["atr"] = atr(h, l, c)
    return out



# ========== DATA ==========
REQUIRED = ["Open", "High", "Low", "Close"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if not all(c in df.columns for c in REQUIRED):
        return pd.DataFrame()
    df = df[REQUIRED + (["Volume"] if "Volume" in df.columns else [])].copy()
    df = df.dropna(subset=REQUIRED)
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def demo_candles(interval: str, n: int = 300) -> pd.DataFrame:
    """Random-walk candles. FOR TESTING ONLY - not real market data."""
    step = INTERVAL_MINUTES.get(interval, 1)
    end = pd.Timestamp.now(tz="UTC").floor(f"{step}min")
    idx = pd.date_range(end=end, periods=n, freq=f"{step}min")
    rng = np.random.default_rng()
    rets = rng.normal(0, 0.0004, n)
    close = 1.1000 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0, 0.0002, n))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close,
         "Volume": rng.integers(100, 1000, n)},
        index=idx,
    )


@st.cache_data(ttl=15, show_spinner=False)
def _download(symbol: str, interval: str) -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame()
    try:
        raw = yf.Ticker(symbol).history(
            period="5d", interval=interval, auto_adjust=True
        )
        return _clean(raw)
    except Exception:
        return pd.DataFrame()


def clear_cache() -> None:
    _download.clear()


def get_candles(symbol: str, interval: str, demo: bool = False):
    """Returns (DataFrame, error_message_or_None)."""
    if demo:
        return demo_candles(interval), None
    df = _download(symbol, interval)
    if df.empty:
        return pd.DataFrame(), (
            "Live data nahi mila. Market band ho sakta hai (weekend) ya "
            "internet/Yahoo issue hai. Crypto pair (BTC/ETH) 24/7 chalta hai - "
            "wo try karein."
        )
    if len(df) < MIN_CANDLES:
        return pd.DataFrame(), (
            f"Sirf {len(df)} candles mili, kam az kam {MIN_CANDLES} chahiye. "
            "Thori der baad dobara try karein."
        )
    return df, None



# ========== SIGNAL ENGINE ==========
@dataclass
class Vote:
    name: str
    reading: str
    lean: float      # -1 (PUT) .. +1 (CALL)
    weight: float

    @property
    def label(self) -> str:
        if self.lean > 0.15:
            return "CALL"
        if self.lean < -0.15:
            return "PUT"
        return "Neutral"


@dataclass
class Result:
    direction: str            # CALL / PUT / NO TRADE
    strength: int             # 0..100 (indicator agreement, NOT win probability)
    score: float
    price: float
    votes: list = field(default_factory=list)
    agree: int = 0
    total: int = 0


def _f(x) -> float:
    return float(x)


def analyze(df: pd.DataFrame) -> Result:
    last, prev = df.iloc[-1], df.iloc[-2]
    price = _f(last["Close"])
    votes: list[Vote] = []

    # 1) Trend: EMA 9 vs 21
    gap = (_f(last["ema9"]) - _f(last["ema21"])) / price
    lean = max(-1.0, min(1.0, gap / 0.0004))
    votes.append(Vote("EMA 9/21 Trend",
                      "EMA9 above EMA21" if gap > 0 else "EMA9 below EMA21",
                      lean, 2.0))

    # 2) Bigger trend: price vs EMA 50
    diff50 = price - _f(last["ema50"])
    votes.append(Vote("Price vs EMA 50",
                      "Above EMA50" if diff50 > 0 else
                      ("Below EMA50" if diff50 < 0 else "On EMA50"),
                      0.8 * float(np.sign(diff50)), 1.0))

    # 3) MACD histogram + slope
    h, hp = _f(last["macd_hist"]), _f(prev["macd_hist"])
    lean = 0.7 * float(np.sign(h)) + 0.3 * float(np.sign(h - hp))
    votes.append(Vote("MACD",
                      f"Hist {'positive' if h > 0 else 'negative'}, "
                      f"{'rising' if h > hp else 'falling'}",
                      lean, 1.5))

    # 4) RSI
    r = _f(last["rsi"])
    if r < 30:
        lean, txt = 1.0, f"RSI {r:.1f} oversold"
    elif r > 70:
        lean, txt = -1.0, f"RSI {r:.1f} overbought"
    else:
        lean, txt = (r - 50) / 50, f"RSI {r:.1f} (normal zone)"
    votes.append(Vote("RSI 14", txt, lean, 1.5))

    # 5) Bollinger Bands
    if price < _f(last["bb_low"]):
        lean, txt = 1.0, "Price below lower band"
    elif price > _f(last["bb_up"]):
        lean, txt = -1.0, "Price above upper band"
    else:
        lean, txt = 0.0, "Inside bands"
    votes.append(Vote("Bollinger Bands", txt, lean, 1.0))

    # 6) Stochastic
    k, d = _f(last["stoch_k"]), _f(last["stoch_d"])
    if k < 20 and k > d:
        lean, txt = 1.0, f"%K {k:.0f} oversold, turning up"
    elif k > 80 and k < d:
        lean, txt = -1.0, f"%K {k:.0f} overbought, turning down"
    else:
        lean, txt = 0.0, f"%K {k:.0f} / %D {d:.0f}"
    votes.append(Vote("Stochastic", txt, lean, 1.0))

    # Flat market guard: no movement => nothing to trade
    if _f(last["atr"]) / price < 1e-6:
        return Result("NO TRADE", 0, 0.0, price, votes, 0, len(votes))

    # 7) Short-term candle momentum (last 3 closes)
    c = df["Close"].iloc[-4:]
    ups = int((c.diff().dropna() > 0).sum())
    lean = (ups - 1.5) / 1.5
    votes.append(Vote("Candle Momentum", f"{ups}/3 recent candles up", lean, 0.5))

    total_w = sum(v.weight for v in votes)
    score = sum(v.lean * v.weight for v in votes) / total_w

    if score >= SIGNAL_THRESHOLD:
        direction = "CALL"
    elif score <= -SIGNAL_THRESHOLD:
        direction = "PUT"
    else:
        direction = "NO TRADE"

    strength = int(round(min(1.0, abs(score) / 0.6) * 100))
    if direction == "CALL":
        agree = sum(1 for v in votes if v.lean > 0.15)
    elif direction == "PUT":
        agree = sum(1 for v in votes if v.lean < -0.15)
    else:
        agree = sum(1 for v in votes if abs(v.lean) <= 0.15)

    return Result(direction, strength, round(score, 3), price,
                  votes, agree, len(votes))



# ========== STYLES ==========
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp {
  background: radial-gradient(1200px 600px at 10% -10%, #1b1608 0%, transparent 60%),
              radial-gradient(900px 500px at 100% 0%, #10131f 0%, transparent 55%),
              #0A0A0F;
}
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1100px; }

.brand { text-align:center; margin: 0 0 1.4rem 0; }
.brand h1 {
  font-family:'Playfair Display', serif; font-size: 2.6rem; margin:0;
  background: linear-gradient(90deg,#F6E7A7,#D4AF37 45%,#9C7A1B);
  -webkit-background-clip:text; background-clip:text; color:transparent;
  letter-spacing:.06em;
}
.brand p { color:#8f8a7a; margin:.3rem 0 0 0; letter-spacing:.18em;
  font-size:.75rem; text-transform:uppercase; }
.gold-line { height:1px; margin:1rem auto 0 auto; width:220px;
  background:linear-gradient(90deg,transparent,#D4AF37,transparent); }

/* Generate button */
div.stButton > button {
  width:100%; padding:.9rem 1rem; font-weight:700; letter-spacing:.14em;
  text-transform:uppercase; border-radius:14px; border:1px solid #D4AF37;
  color:#0A0A0F; background:linear-gradient(135deg,#F6E7A7,#D4AF37 55%,#B8901E);
  box-shadow:0 0 24px rgba(212,175,55,.25); transition:all .2s ease;
}
div.stButton > button:hover {
  transform:translateY(-1px); box-shadow:0 0 34px rgba(212,175,55,.45);
  border-color:#F6E7A7; color:#0A0A0F;
}
div.stButton > button:active { transform:translateY(0); }

[data-testid="stSidebar"] { background:#0E0E14; border-right:1px solid #2a2417; }

.sig { border-radius:22px; padding:1.8rem 1.2rem; text-align:center;
  margin:1.2rem 0; border:1px solid; backdrop-filter: blur(6px); }
.sig .top { color:#a9a393; letter-spacing:.2em; font-size:.75rem; text-transform:uppercase; }
.sig .main { font-family:'Playfair Display', serif; font-size:3.4rem;
  font-weight:700; margin:.4rem 0; letter-spacing:.05em; }
.sig .sub { color:#cfc9b8; font-size:.95rem; }
.sig .chips { margin-top:1rem; }
.chip { display:inline-block; padding:.3rem .8rem; margin:.2rem; border-radius:999px;
  font-size:.78rem; border:1px solid #3a3320; color:#e8e1c8; background:#15141c; }

.sig.call { background:linear-gradient(160deg,rgba(46,204,113,.14),rgba(10,10,15,.6));
  border-color:#2ECC71; box-shadow:0 0 40px rgba(46,204,113,.25); }
.sig.call .main { color:#2ECC71; }
.sig.put { background:linear-gradient(160deg,rgba(231,76,60,.14),rgba(10,10,15,.6));
  border-color:#E74C3C; box-shadow:0 0 40px rgba(231,76,60,.25); }
.sig.put .main { color:#E74C3C; }
.sig.wait { background:linear-gradient(160deg,rgba(212,175,55,.10),rgba(10,10,15,.6));
  border-color:#6b5a1f; }
.sig.wait .main { color:#D4AF37; }

.bar { height:8px; border-radius:99px; background:#1d1b14; overflow:hidden; margin:.9rem auto 0; max-width:360px; }
.bar > span { display:block; height:100%; border-radius:99px;
  background:linear-gradient(90deg,#9C7A1B,#F6E7A7); }

.disclaimer { color:#7d7868; font-size:.75rem; text-align:center; margin-top:2rem;
  border-top:1px solid #221e12; padding-top:1rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(name: str, tagline: str) -> None:
    st.markdown(
        f'<div class="brand"><h1>{name}</h1><p>{tagline}</p>'
        f'<div class="gold-line"></div></div>',
        unsafe_allow_html=True,
    )


def signal_card(direction, strength, pair, platform, expiry, price, when, agree, total):
    cls = {"CALL": "call", "PUT": "put"}.get(direction, "wait")
    arrow = {"CALL": "&#9650;", "PUT": "&#9660;"}.get(direction, "&#9679;")
    if direction == "NO TRADE":
        sub = "Market mixed hai - is waqt trade skip karna behtar hai."
    else:
        sub = f"Next candle par entry, expiry: <b>{expiry}</b>"
    html = (
        f'<div class="sig {cls}">'
        f'<div class="top">{platform} &middot; {pair}</div>'
        f'<div class="main">{arrow} {direction}</div>'
        f'<div class="sub">{sub}</div>'
        f'<div class="bar"><span style="width:{strength}%"></span></div>'
        f'<div class="chips">'
        f'<span class="chip">Strength {strength}%</span>'
        f'<span class="chip">Indicators agree {agree}/{total}</span>'
        f'<span class="chip">Price {price:.5f}</span>'
        f'<span class="chip">Last candle {when}</span>'
        f'</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def disclaimer() -> None:
    st.markdown(
        '<div class="disclaimer">Educational analysis tool. Signals indicators par based hain '
        'aur profit ki guarantee nahi. Binary options high-risk hain - sirf wahi paisa lagayen '
        'jo kho sakte hain, aur pehle demo account par test karein. '
        'Not affiliated with Quotex or Pocket Option.</div>',
        unsafe_allow_html=True,
    )



# ========== APP ==========
st.set_page_config(page_title=APP_NAME, page_icon="💎", layout="wide")
inject_css()
header(APP_NAME, APP_TAGLINE)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### Settings")
    platform = st.selectbox("Platform", PLATFORMS)
    pair_name = st.selectbox("Market / Pair", list(PAIRS.keys()))
    tf_name = st.selectbox("Timeframe / Expiry", list(TIMEFRAMES.keys()))
    tz = st.selectbox("Timezone", TIMEZONES, index=1)
    demo = st.checkbox("Demo data (sirf testing, fake prices)", value=False)
    st.caption(
        "Data Yahoo Finance se aata hai (thora delay ho sakta hai). "
        "Broker ke OTC pairs available nahi hain."
    )

symbol = PAIRS[pair_name]
interval = TIMEFRAMES[tf_name]

if "history" not in st.session_state:
    st.session_state["history"] = []

# ---------------- Generate ----------------
if st.button("Generate Signal"):
    with st.spinner("Market scan ho raha hai..."):
        clear_cache()
        df, err = get_candles(symbol, interval, demo)
        if err:
            st.session_state.pop("result", None)
            st.error(err)
        else:
            dfi = add_indicators(df).dropna()
            if len(dfi) < 5:
                st.session_state.pop("result", None)
                st.error("Indicators ke liye data kam hai. Dobara try karein.")
            else:
                res = analyze(dfi)
                last_ts = dfi.index[-1]
                st.session_state["result"] = {
                    "res": res, "df": dfi, "pair": pair_name,
                    "platform": platform, "tf": interval, "demo": demo,
                    "last_ts": last_ts,
                }
                shown = last_ts.tz_convert(tz).strftime("%H:%M")
                st.session_state["history"].insert(0, {
                    "Time": pd.Timestamp.now(tz=tz).strftime("%d %b %H:%M:%S"),
                    "Platform": platform, "Pair": pair_name,
                    "Expiry": EXPIRY_TEXT[interval],
                    "Signal": res.direction, "Strength %": res.strength,
                    "Candle": shown,
                })
                del st.session_state["history"][HISTORY_LIMIT:]

# ---------------- Result ----------------
data = st.session_state.get("result")
if data:
    res, dfi = data["res"], data["df"]
    last_ts = data["last_ts"]
    when = last_ts.tz_convert(tz).strftime("%H:%M")

    if data["demo"]:
        st.warning("DEMO MODE: ye fake random data hai, trade ke liye use na karein.")
    else:
        age = (pd.Timestamp.now(tz="UTC") - last_ts).total_seconds() / 60
        if age > STALE_MINUTES:
            st.warning(
                f"Last candle {int(age)} minute purani hai - market band ho sakta hai. "
                "Is signal par trade na karein."
            )

    signal_card(res.direction, res.strength, data["pair"], data["platform"],
                EXPIRY_TEXT[data["tf"]], res.price, when, res.agree, res.total)

    tab_chart, tab_why, tab_hist = st.tabs(["Chart", "Why this signal", "History"])

    with tab_chart:
        d = dfi.tail(80)
        x = d.index.tz_convert(tz).strftime("%d %b %H:%M")
        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=x, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
            increasing_line_color="#2ECC71", decreasing_line_color="#E74C3C",
            name="Price"))
        fig.add_trace(go.Scatter(x=x, y=d["ema9"], name="EMA 9",
                                 line=dict(color="#D4AF37", width=1.5)))
        fig.add_trace(go.Scatter(x=x, y=d["ema21"], name="EMA 21",
                                 line=dict(color="#8E9AAF", width=1.5)))
        fig.add_trace(go.Scatter(x=x, y=d["bb_up"], name="BB Upper",
                                 line=dict(color="#5b5640", width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=x, y=d["bb_low"], name="BB Lower",
                                 line=dict(color="#5b5640", width=1, dash="dot")))
        fig.update_layout(
            template="plotly_dark", height=480,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", y=1.04),
        )
        fig.update_xaxes(type="category", nticks=8, showgrid=False)
        fig.update_yaxes(gridcolor="#1c1a12")
        st.plotly_chart(fig)

    with tab_why:
        rows = [{"Indicator": v.name, "Reading": v.reading, "Leaning": v.label}
                for v in res.votes]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(
            f"Combined score: {res.score:+.3f}. Strength indicators ke agreement ko "
            "dikhata hai - ye jeetne ki probability nahi hai."
        )

    with tab_hist:
        st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True)
else:
    st.info("Left sidebar me market chunein, phir **Generate Signal** dabayein.")

disclaimer()
