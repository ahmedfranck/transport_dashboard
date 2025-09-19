import os
import pandas as pd, numpy as np
import plotly.express as px, plotly.graph_objects as go
import pydeck as pdk, streamlit as st
from datetime import timedelta
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="Transport Dashboard", page_icon="🚌", layout="wide")

@st.cache_data
def load(path: str):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    # Keep 'date' as a pandas Timestamp at midnight (not a Python date)
    df["date"] = df["timestamp"].dt.floor("D")
    return df

df = load("sample_data_transport.csv")

st.title("🚌 Transport Operational Dashboard")
st.caption("Advanced dashboard (fictional data) made by Ahmed Gbadamassi")

min_d, max_d = df["date"].min(), df["date"].max()
default_start = max_d - timedelta(days=14)

# Normalize Streamlit date_input output (single date vs range)
date_sel = st.sidebar.date_input("Date range", (default_start.date(), max_d.date()),
                                 min_value=min_d.date(), max_value=max_d.date())
if isinstance(date_sel, (list, tuple)) and len(date_sel) == 2:
    d1, d2 = date_sel
else:  # fallback in case user picks a single date
    d1 = date_sel[0]
    d2 = date_sel[-1]

# Convert to pandas Timestamps for comparison with df['date'] (Timestamp)
start_ts = pd.to_datetime(d1)
end_ts   = pd.to_datetime(d2)

regions = st.sidebar.multiselect("Region", sorted(df.region.unique()), default=sorted(df.region.unique()))
vtypes  = st.sidebar.multiselect("Vehicle type", sorted(df.vehicle_type.unique()), default=sorted(df.vehicle_type.unique()))
routes  = st.sidebar.multiselect("Route", sorted(df.route_code.unique()), default=sorted(df.route_code.unique()))

q = (
    (df["date"] >= start_ts) &
    (df["date"] <= end_ts) &
    df["region"].isin(regions) &
    df["vehicle_type"].isin(vtypes) &
    df["route_code"].isin(routes)
)

d = df[q].copy()

rev = d.revenue_fcfa.sum()
cost = d.total_cost_fcfa.sum()
km   = d.distance_km.sum()
ont  = d.on_time.mean() * 100 if len(d) else np.nan

col1, col2, col3, col4 = st.columns(4)
col1.metric("On-time %", f"{ont:,.1f}%" if not np.isnan(ont) else "—")
col2.metric("KM", f"{km:,.0f}")
col3.metric("Revenue", f"{rev:,.0f}")
col4.metric("Cost", f"{cost:,.0f}")

t1, t2, t3, t4, t5 = st.tabs(["📈 Trends", "🗺️ Map", "🧭 Routes & Drivers", "⚠️ Anomalies", "🔮 Forecast"])

with t1:
    by = d.groupby("date", as_index=False).agg(
        revenue=("revenue_fcfa","sum"),
        cost=("total_cost_fcfa","sum"),
        km=("distance_km","sum"),
        ont=("on_time","mean")
    )
    if len(by):
        fig = go.Figure([
            go.Scatter(x=by["date"], y=by["revenue"], name="Revenue"),
            go.Scatter(x=by["date"], y=by["cost"], name="Cost")
        ])
        st.plotly_chart(fig, use_container_width=True)

        fig2 = go.Figure()
        fig2.add_bar(x=by["date"], y=by["ont"]*100, name="On-time %")
        fig2.add_scatter(x=by["date"], y=by["km"], name="KM", yaxis="y2")
        fig2.update_layout(
            yaxis=dict(title="On-time %"),
            yaxis2=dict(title="KM", overlaying="y", side="right")
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No data for the selected filters.")

with t2:
    latest = d.sort_values("timestamp").groupby(["region","route_code","driver"], as_index=False).tail(1)
    if len(latest):
        layer = pdk.Layer(
            "ScatterplotLayer",
            latest,
            get_position=["gps_lon","gps_lat"],
            get_radius=200,
            pickable=True
        )
        vs = pdk.ViewState(latitude=latest.gps_lat.mean(), longitude=latest.gps_lon.mean(), zoom=5)
        st.pydeck_chart(pdk.Deck(
            layers=[layer],
            initial_view_state=vs,
            tooltip={"text":"{region} {route_code}\n{vehicle_type}\nDelay: {delay_minutes}"}
        ))
    else:
        st.info("No GPS records for the selected filters.")

with t3:
    rp = d.groupby(["route_code","route_name"], as_index=False).agg(
        trips=("timestamp","count"),
        revenue=("revenue_fcfa","sum"),
        cost=("total_cost_fcfa","sum"),
        km=("distance_km","sum"),
        on_time=("on_time","mean"),
        incidents=("incident","sum")
    )
    if len(rp):
        rp["margin"] = rp["revenue"] - rp["cost"]
        rp["margin_pct"] = np.where(rp["revenue"] > 0, rp["margin"]/rp["revenue"]*100, np.nan)
        st.dataframe(rp.sort_values("margin", ascending=False), use_container_width=True)
    else:
        st.info("No route/driver data for the selected filters.")

with t4:
    if len(d) >= 50:
        iso = IsolationForest(random_state=0, contamination=0.03)
        d["an"] = iso.fit_predict(d[["delay_minutes"]])
        a = d[d["an"] == -1]
        st.write(f"Flagged {len(a)} anomalies (~3%).")
        if len(a):
            st.plotly_chart(px.scatter(a, x="timestamp", y="delay_minutes", color="region"), use_container_width=True)
    else:
        st.info("Not enough data in the current selection to run anomaly detection.")

with t5:
    by = d.groupby("date", as_index=False)["revenue_fcfa"].sum().sort_values("date")
    if len(by) >= 14:
        m = ExponentialSmoothing(by["revenue_fcfa"], trend="add").fit()
        f = m.forecast(14)
        idx = pd.date_range(by["date"].iloc[-1] + pd.Timedelta(days=1), periods=14, freq="D")
        st.plotly_chart(go.Figure([
            go.Scatter(x=by["date"], y=by["revenue_fcfa"], name="Actual"),
            go.Scatter(x=idx, y=f, name="Forecast", line=dict(dash="dot"))
        ]), use_container_width=True)
    else:
        st.info("Not enough daily history to forecast.")

st.download_button("⬇️ CSV", d.to_csv(index=False).encode("utf-8"), "filtered_transport_data.csv", "text/csv")
