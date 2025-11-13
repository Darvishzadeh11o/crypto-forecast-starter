# src/ui/app_streamlit.py
import streamlit as st
import yaml
from pathlib import Path
import plotly.express as px

# our data loader
from src.data.ingest import load_prices

# Prophet is optional; we handle it gracefully if not installed
try:
    from prophet import Prophet  # pip install prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

st.set_page_config(page_title="Crypto Price Viewer", layout="wide")
st.title("Crypto Price Viewer")

# ---------- load defaults from config.yaml ----------
CFG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"
cfg = yaml.safe_load(open(CFG_PATH, "r"))
default_tickers = cfg.get("tickers", ["BTC-USD", "ETH-USD"])
default_start = cfg.get("start", "2021-01-01")
default_end = cfg.get("end", None)

# ---------- controls ----------
cols = st.columns([2, 1, 1])
with cols[0]:
    tickers = st.multiselect("Tickers", default_tickers, default=default_tickers)
with cols[1]:
    start = st.text_input("Start date (YYYY-MM-DD)", default_start)
with cols[2]:
    end = st.text_input("End date (YYYY-MM-DD or leave empty)", "" if default_end is None else default_end)

# store data between reruns
if "data" not in st.session_state:
    st.session_state.data = None
if "loaded_tickers" not in st.session_state:
    st.session_state.loaded_tickers = []

# ---------- load data ----------
if st.button("Load data"):
    if not tickers:
        st.warning("Please select at least one ticker.")
    else:
        with st.spinner("Downloading prices..."):
            data = load_prices(tickers, start, end or None)

        # simple moving averages per selected coin
        for col in data.columns:
            data[f"{col}_SMA20"] = data[col].rolling(20).mean()
            data[f"{col}_SMA50"] = data[col].rolling(50).mean()

        st.session_state.data = data
        st.session_state.loaded_tickers = tickers
        st.success(f"Loaded {data.shape[0]} days for {len(tickers)} tickers.")

# ---------- show charts/table if we have data ----------
data = st.session_state.data
if data is not None:
    st.dataframe(data.tail())

    fig = px.line(
        data.reset_index(),
        x="Date",
        y=[c for c in data.columns if not c.endswith("_SMA20") and not c.endswith("_SMA50")]  # raw prices only
            + [c for c in data.columns if c.endswith("_SMA20")]
            + [c for c in data.columns if c.endswith("_SMA50")],
        title="Prices",
    )
    st.plotly_chart(fig, use_container_width=True)

# ======================================================
#                     FORECAST
# ======================================================
st.subheader("Forecast")

if not PROPHET_AVAILABLE:
    st.info(
        "Prophet is not installed. In the terminal, stop Streamlit with Ctrl+C, "
        "then run:  pip install prophet  , and start the app again."
    )
elif data is None:
    st.info("Load data first (click **Load data**) to enable forecasting.")
else:
    # coins the user actually loaded (avoid SMA columns)
    base_cols = [c for c in data.columns if not c.endswith("_SMA20") and not c.endswith("_SMA50")]
    forecast_coin = st.selectbox("Select a coin to forecast:", base_cols)
    periods = st.number_input("Days to forecast", min_value=1, max_value=365, value=30, step=1)

    run_forecast = st.button("Run forecast")
    if run_forecast:
        # Prophet expects columns named 'ds' (date) and 'y' (value)
        df_train = data[[forecast_coin]].copy()
        df_train = df_train.reset_index().rename(columns={"Date": "ds", forecast_coin: "y"})

        with st.spinner("Training Prophet and forecasting..."):
            m = Prophet()
            m.fit(df_train)
            future = m.make_future_dataframe(periods=periods)
            forecast = m.predict(future)

        # show tail of forecast table
        st.write(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail())

        # Prophet returns matplotlib figures; Streamlit can render them via st.pyplot
        import matplotlib.pyplot as plt  # local import to avoid dependency if not forecasting

        st.write("Forecast")
        fig1 = m.plot(forecast)
        st.pyplot(fig1)

        st.write("Components")
        fig2 = m.plot_components(forecast)
        st.pyplot(fig2)
