
import os
import pandas as pd, numpy as np
import plotly.express as px, plotly.graph_objects as go
import pydeck as pdk, streamlit as st
from datetime import timedelta
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(page_title="TransportOps IQ", page_icon="🚌", layout="wide")
@st.cache_data
def load(path): 
    df=pd.read_csv(path, parse_dates=["timestamp"]); df["date"]=df["timestamp"].dt.date; return df
df=load("sample_data_transport.csv")
st.title("🚌 TransportOps IQ"); st.caption("Advanced Streamlit dashboard (fictional data)")
min_d,max_d=df["date"].min(),df["date"].max()
start=max_d-timedelta(days=14)
d1,d2=st.sidebar.date_input("Date range",(start,max_d), min_value=min_d, max_value=max_d)
regions=st.sidebar.multiselect("Region", sorted(df.region.unique()), default=sorted(df.region.unique()))
vtypes=st.sidebar.multiselect("Vehicle type", sorted(df.vehicle_type.unique()), default=sorted(df.vehicle_type.unique()))
routes=st.sidebar.multiselect("Route", sorted(df.route_code.unique()), default=sorted(df.route_code.unique()))
q=(df.date>=pd.to_datetime(d1))&(df.date<=pd.to_datetime(d2))&df.region.isin(regions)&df.vehicle_type.isin(vtypes)&df.route_code.isin(routes)
d=df[q].copy()
rev=d.revenue_fcfa.sum(); cost=d.total_cost_fcfa.sum(); km=d.distance_km.sum(); ontime=d.on_time.mean()*100 if len(d) else np.nan
col1,col2,col3,col4=st.columns(4)
col1.metric("On-time %", f"{ontime:,.1f}%" if not np.isnan(ontime) else "—")
col2.metric("KM", f"{km:,.0f}"); col3.metric("Revenue", f"{rev:,.0f}"); col4.metric("Cost", f"{cost:,.0f}")
t1,t2,t3,t4,t5=st.tabs(["📈 Trends","🗺️ Map","🧭 Routes & Drivers","⚠️ Anomalies","🔮 Forecast"])
with t1:
    by=d.groupby("date").agg(revenue=("revenue_fcfa","sum"),cost=("total_cost_fcfa","sum"),km=("distance_km","sum"),ont=("on_time","mean")).reset_index()
    if len(by): 
        fig=go.Figure([go.Scatter(x=by.date,y=by.revenue,name="Revenue"), go.Scatter(x=by.date,y=by.cost,name="Cost")]); st.plotly_chart(fig, use_container_width=True)
        fig2=go.Figure(); fig2.add_bar(x=by.date,y=by.ont*100, name="On-time %"); fig2.add_scatter(x=by.date,y=by.km, name="KM", yaxis="y2")
        fig2.update_layout(yaxis=dict(title="On-time %"), yaxis2=dict(title="KM", overlaying="y", side="right")); st.plotly_chart(fig2, use_container_width=True)
with t2:
    latest=d.sort_values("timestamp").groupby(["region","route_code","driver"]).tail(1)
    if len(latest):
        layer=pdk.Layer("ScatterplotLayer", latest, get_position=["gps_lon","gps_lat"], get_radius=200, pickable=True)
        vs=pdk.ViewState(latitude=latest.gps_lat.mean(), longitude=latest.gps_lon.mean(), zoom=5)
        st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=vs, tooltip={"text":"{region} {route_code}\n{vehicle_type}\nDelay: {delay_minutes}"}))
with t3:
    rp=d.groupby(["route_code","route_name"]).agg(trips=("timestamp","count"), revenue=("revenue_fcfa","sum"), cost=("total_cost_fcfa","sum"),
        km=("distance_km","sum"), on_time=("on_time","mean"), incidents=("incident","sum")).reset_index()
    if len(rp):
        rp["margin"]=rp["revenue"]-rp["cost"]; rp["margin_pct"]=np.where(rp.revenue>0, rp.margin/rp.revenue*100, np.nan)
        st.dataframe(rp.sort_values("margin", ascending=False), use_container_width=True)
with t4:
    if len(d)>=50:
        iso=IsolationForest(random_state=0, contamination=0.03); d["an"]=iso.fit_predict(d[["delay_minutes"]]); a=d[d.an==-1]
        st.write(f"Flagged {len(a)} anomalies (~3%)."); 
        if len(a): st.plotly_chart(px.scatter(a, x="timestamp", y="delay_minutes", color="region"), use_container_width=True)
with t5:
    by=d.groupby("date")["revenue_fcfa"].sum().reset_index().sort_values("date")
    if len(by)>=14:
        m=ExponentialSmoothing(by.revenue_fcfa, trend="add").fit(); f=m.forecast(14)
        idx=pd.date_range(by.date.iloc[-1]+pd.Timedelta(days=1), periods=14, freq="D")
        st.plotly_chart(go.Figure([go.Scatter(x=by.date,y=by.revenue_fcfa,name="Actual"), go.Scatter(x=idx,y=f,name="Forecast", line=dict(dash="dot"))]), use_container_width=True)
st.download_button("⬇️ CSV", d.to_csv(index=False).encode("utf-8"), "filtered_transport_data.csv", "text/csv")
