# dashboard_fixed.py
"""
Streamlit dashboard that reads predictions CSV and finds nearest time slices.
Use streamlit run dashboard_fixed.py
"""
import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
import plotly.express as px
import os
from datetime import datetime

st.set_page_config(page_title="BreatheEasy Forecast", layout="wide")

@st.cache_data(ttl=300)
def load_predictions(path=None):
    if path is None:
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # Go up two levels to the project root (BreatheEasy)
        project_root = os.path.dirname(os.path.dirname(current_dir))
        path = os.path.join(project_root, 'data', 'predictions', 'forecast.csv')

    if not os.path.exists(path):
        st.error(f"File not found: {path}")
        return None
    df = pd.read_csv(path, parse_dates=['utc_date'])
    return df

st.title("BreatheEasy: Hyperlocal Air Quality Forecast")
df = load_predictions()

if df is None or df.empty:
    st.warning("No forecast data found. Run inference pipeline or check path data/predictions/forecast.csv")
else:
    # time slider using min/max
    min_t = df['utc_date'].min()
    max_t = df['utc_date'].max()
    selected_time = st.sidebar.slider("Select Time", min_value=min_t.to_pydatetime(), max_value=max_t.to_pydatetime(), value=min_t.to_pydatetime(), format="YYYY-MM-DD HH:mm")
    ts = pd.Timestamp(selected_time)

    # find nearest timeslice (within 1 hour)
    df['time_diff'] = (df['utc_date'] - ts).abs()
    nearest = df.loc[df['time_diff'].idxmin()]
    # select all rows within tolerance (30 minutes)
    tol = pd.Timedelta('30m')
    df_slice = df[df['utc_date'].between(ts - tol, ts + tol)]
    if df_slice.empty:
        # fallback to nearest timepoint
        nearest_time = df['utc_date'].iloc[df['time_diff'].argmin()]
        df_slice = df[df['utc_date']==nearest_time]

    st.subheader(f"Air Quality Map - {df_slice['utc_date'].iloc[0]}")
    m = folium.Map(location=[df_slice['latitude'].mean(), df_slice['longitude'].mean()], zoom_start=10)
    for _, r in df_slice.iterrows():
        val = r.get('corrected_pm25', 0.0)
        color = 'green' if val<=50 else 'yellow' if val<=100 else 'orange' if val<=150 else 'red' if val<=250 else 'purple'
        folium.CircleMarker([r['latitude'], r['longitude']],
                            radius=5, popup=f"PM2.5: {val:.1f}", color=color, fill=True, fill_color=color).add_to(m)
    st_folium(m, width=900, height=500)

    # regional stats
    st.subheader("Regional Statistics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Avg PM2.5", f"{df_slice['corrected_pm25'].mean():.1f}")
    col2.metric("Max PM2.5", f"{df_slice['corrected_pm25'].max():.1f}")
    col3.metric("Stations/Points", len(df_slice))

    # trend plot of regional average
    df_trend = df.groupby('utc_date')['corrected_pm25'].mean().reset_index()
    fig = px.line(df_trend, x='utc_date', y='corrected_pm25', title="Regional Average Forecast")
    st.plotly_chart(fig, use_container_width=True)
