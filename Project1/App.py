import streamlit as st
import pandas as pd
import os
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ── Page Config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="UAC Care Analytics",
    page_icon="🏥",
    layout="wide"
)

# ── Load Data ──────────────────────────────────────────────────────
@st.cache_data
def load_data():
    possible_files = ["HHS_Unaccompanied_Children_Program_C.csv", "uac_clean.csv"]
    df = None
    used_file = None
    
    for file in possible_files:
        if os.path.exists(file):
            try:
                df = pd.read_csv(file, parse_dates=["Date"])
                used_file = file
                break
            except Exception as e:
                st.error(f"Error reading {file}: {e}")
    
    if df is None:
        st.error("### 🚨 Data Source Not Found")
        st.info(f"The application expected one of these files: `{', '.join(possible_files)}` but none were found in the project directory.")
        st.stop()
        
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    if "total_system_load" in df.columns:
        df["high_load_flag"] = (df["total_system_load"] >= df["total_system_load"].quantile(0.75)).astype(int)
    
    return df

df = load_data()

# ── Sidebar ────────────────────────────────────────────────────────
st.sidebar.title("🏥 UAC Analytics")
st.sidebar.markdown("System Capacity & Care Load Analytics for Unaccompanied Children")

page = st.sidebar.radio("Navigate", [
    "📊 System Load Overview",
    "🔄 CBP vs HHS Comparison",
    "📈 Net Intake & Backlog",
    "🤖 Forecasting",
    "📋 KPI Summary"
])

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
min_date = df["Date"].min().date()
max_date = df["Date"].max().date()
date_range = st.sidebar.date_input("Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)

granularity = st.sidebar.selectbox("Time Granularity", ["Daily", "Weekly", "Monthly"])

if len(date_range) == 2:
    df_filtered = df[(df["Date"].dt.date >= date_range[0]) & (df["Date"].dt.date <= date_range[1])].copy()
else:
    df_filtered = df.copy()

def resample(df, gran, col):
    freq = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}[gran]
    return df.set_index("Date")[col].resample(freq).mean().reset_index()

# PAGE 1 — System Load Overview

if page == "📊 System Load Overview":
    st.title("📊 System Load Overview")
    st.markdown("Monitor total care system load across CBP and HHS facilities.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak System Load", f"{int(df_filtered['total_system_load'].max()):,}")
    c2.metric("Peak HHS Care",    f"{int(df_filtered['hhs_care'].max()):,}")
    c3.metric("Peak CBP Custody", f"{int(df_filtered['cbp_custody'].max()):,}")
    c4.metric("Avg System Load",  f"{int(df_filtered['total_system_load'].mean()):,}")

    st.markdown("---")

    metric = st.selectbox("Select Metric", ["hhs_care", "total_system_load", "cbp_custody"])
    d = resample(df_filtered, granularity, metric)
    fig = px.line(d, x="Date", y=metric, title=f"{metric.replace('_',' ').title()} Over Time")
    fig.update_traces(line_color="#58A6FF")
    st.plotly_chart(fig, use_container_width=True)

    show_rolling = st.checkbox("Show Rolling Averages", value=True)
    if show_rolling:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df_filtered["Date"], y=df_filtered["hhs_care"],
                                  name="Daily HHS Care", opacity=0.4, line=dict(color="#58A6FF", width=1)))
        fig2.add_trace(go.Scatter(x=df_filtered["Date"], y=df_filtered["hhs_care_7d_avg"],
                                  name="7-day Avg", line=dict(color="#58A6FF", width=2)))
        fig2.add_trace(go.Scatter(x=df_filtered["Date"], y=df_filtered["hhs_care_14d_avg"],
                                  name="14-day Avg", line=dict(color="#D29922", width=2, dash="dash")))
        fig2.update_layout(title="HHS Care — Rolling Averages", xaxis_title="Date", yaxis_title="Children")
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df_filtered["Date"], y=df_filtered["cbp_custody"],
                              fill="tozeroy", name="CBP Custody", line=dict(color="#F78166")))
    fig3.add_trace(go.Scatter(x=df_filtered["Date"], y=df_filtered["hhs_care"],
                              fill="tonexty", name="HHS Care", line=dict(color="#58A6FF")))
    fig3.update_layout(title="Total System Load — Stacked Area", xaxis_title="Date", yaxis_title="Children")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Month × Year HHS Care Heatmap")
    pivot = df_filtered.pivot_table(values="hhs_care", index="month", columns="year", aggfunc="mean")
    pivot.index = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][:len(pivot)]
    fig4 = px.imshow(pivot, text_auto=".0f", color_continuous_scale="YlOrRd",
                     title="Average HHS Care by Month and Year")
    st.plotly_chart(fig4, use_container_width=True)

# PAGE 2 — CBP vs HHS Comparison

elif page == "🔄 CBP vs HHS Comparison":
    st.title("🔄 CBP vs HHS Comparison")
    st.markdown("Compare intake, transfers, and care loads between CBP and HHS.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg CBP Apprehensions", f"{df_filtered['cbp_apprehended'].mean():.0f}/day")
    c2.metric("Avg CBP Transfers",     f"{df_filtered['cbp_transfers'].mean():.0f}/day")
    c3.metric("Avg HHS Care",          f"{df_filtered['hhs_care'].mean():.0f}")
    c4.metric("Avg HHS Discharges",    f"{df_filtered['hhs_discharged'].mean():.0f}/day")

    st.markdown("---")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_filtered["Date"], y=df_filtered["cbp_custody"],
                             name="CBP Custody", line=dict(color="#F78166")))
    fig.add_trace(go.Scatter(x=df_filtered["Date"], y=df_filtered["hhs_care"],
                             name="HHS Care", line=dict(color="#58A6FF")))
    fig.update_layout(title="CBP Custody vs HHS Care Over Time",
                      xaxis_title="Date", yaxis_title="Children")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    monthly = df_filtered.groupby("month_label")[["cbp_transfers","hhs_discharged"]].mean().reset_index()
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=monthly["month_label"], y=monthly["cbp_transfers"],
                          name="Transfers In", marker_color="#F78166"))
    fig2.add_trace(go.Bar(x=monthly["month_label"], y=monthly["hhs_discharged"],
                          name="Discharges Out", marker_color="#3FB950"))
    fig2.update_layout(title="Monthly Avg: Transfers vs Discharges",
                       barmode="group", xaxis_tickangle=-45)
    col1.plotly_chart(fig2, use_container_width=True)

    fig3 = px.box(df_filtered, x="year", y="hhs_care", color="year",
                  title="HHS Care — Year-over-Year Distribution")
    col2.plotly_chart(fig3, use_container_width=True)

    fig4 = px.scatter(df_filtered, x="cbp_transfers", y="hhs_discharged", color="year",
                      trendline="ols", title="CBP Transfers vs HHS Discharges",
                      labels={"cbp_transfers": "CBP Transfers", "hhs_discharged": "HHS Discharges"})
    st.plotly_chart(fig4, use_container_width=True)


# PAGE 3 — Net Intake & Backlog

elif page == "📈 Net Intake & Backlog":
    st.title("📈 Net Intake & Backlog Trends")
    st.markdown("Track daily pressure, relief periods, and accumulated backlog.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Net Intake/Day", f"{df_filtered['net_daily_intake'].mean():.1f}")
    c2.metric("Pressure Days",      f"{(df_filtered['net_daily_intake'] > 0).sum()}")
    c3.metric("Relief Days",        f"{(df_filtered['net_daily_intake'] < 0).sum()}")
    c4.metric("Final Backlog",      f"{int(df_filtered['cumulative_backlog'].iloc[-1]):,}")

    st.markdown("---")

    colors = ["red" if v > 0 else "green" for v in df_filtered["net_daily_intake"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df_filtered["Date"], y=df_filtered["net_daily_intake"],
                         marker_color=colors, name="Net Daily Intake"))
    fig.add_trace(go.Scatter(x=df_filtered["Date"], y=df_filtered["net_intake_7d_avg"],
                             name="7-day Avg", line=dict(color="orange", width=2)))
    fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)
    fig.update_layout(title="Net Daily Intake (Red=Pressure, Green=Relief)",
                      xaxis_title="Date", yaxis_title="Net Intake")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df_filtered["Date"], y=df_filtered["cumulative_backlog"],
                              fill="tozeroy", line=dict(color="#BC8CFF"), name="Cumulative Backlog"))
    fig2.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)
    fig2.update_layout(title="Cumulative Backlog Over Time", yaxis_title="Cumulative Net Intake")
    col1.plotly_chart(fig2, use_container_width=True)

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df_filtered["Date"],
                              y=df_filtered["discharge_offset_ratio"].rolling(7).mean(),
                              line=dict(color="#3FB950"), name="Offset Ratio (7-day Avg)"))
    fig3.add_hline(y=1.0, line_dash="dash", line_color="red", annotation_text="Balance Line (=1)")
    fig3.update_layout(title="Discharge Offset Ratio", yaxis_title="Ratio", yaxis_range=[0, 2.5])
    col2.plotly_chart(fig3, use_container_width=True)

    fig4 = px.line(df_filtered, x="Date", y="care_load_volatility",
                   title="Care Load Volatility Index (7-day rolling std/mean)")
    fig4.update_traces(line_color="#D29922")
    st.plotly_chart(fig4, use_container_width=True)

# PAGE 4 — Forecasting

elif page == "🤖 Forecasting":
    st.title("🤖 Forecasting — HHS Care Load")
    st.markdown("Train and compare forecasting models, then generate a future prediction.")

    @st.cache_data
    def prepare_features(df):
        d = df.copy()
        d["lag_1"]       = d["hhs_care"].shift(1)
        d["lag_7"]       = d["hhs_care"].shift(7)
        d["lag_14"]      = d["hhs_care"].shift(14)
        d["lag_30"]      = d["hhs_care"].shift(30)
        d["rolling_7"]   = d["hhs_care"].rolling(7).mean()
        d["day_of_week"] = d["Date"].dt.dayofweek
        d["day_of_year"] = d["Date"].dt.dayofyear
        d.dropna(inplace=True)
        return d

    df_feat  = prepare_features(df)
    features = ["lag_1","lag_7","lag_14","lag_30","rolling_7",
                "cbp_transfers","hhs_discharged","net_daily_intake",
                "day_of_week","day_of_year"]

    split   = int(len(df_feat) * 0.8)
    train   = df_feat.iloc[:split]
    test    = df_feat.iloc[split:]
    X_train = train[features]; y_train = train["hhs_care"]
    X_test  = test[features];  y_test  = test["hhs_care"]

    model_choice  = st.selectbox("Select Model", [
        "Linear Regression", "Random Forest", "Gradient Boosting", "Exponential Smoothing"
    ])
    forecast_days = st.slider("Forecast Days", 7, 60, 30)

    if st.button("Train & Forecast"):
        with st.spinner("Training model..."):

            if model_choice == "Linear Regression":
                model = LinearRegression()
                model.fit(X_train, y_train); pred = model.predict(X_test)
            elif model_choice == "Random Forest":
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X_train, y_train); pred = model.predict(X_test)
            elif model_choice == "Gradient Boosting":
                model = GradientBoostingRegressor(n_estimators=100, random_state=42)
                model.fit(X_train, y_train); pred = model.predict(X_test)
            else:
                es   = ExponentialSmoothing(train["hhs_care"], trend="add").fit()
                pred = es.forecast(len(test)).values
                model = None

            mae  = mean_absolute_error(y_test, pred)
            rmse = np.sqrt(mean_squared_error(y_test, pred))
            r2   = r2_score(y_test, pred)

            c1, c2, c3 = st.columns(3)
            c1.metric("MAE",  f"{mae:.1f}")
            c2.metric("RMSE", f"{rmse:.1f}")
            c3.metric("R²",   f"{r2:.4f}")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=test["Date"].values, y=y_test.values,
                                     name="Actual", line=dict(color="#58A6FF")))
            fig.add_trace(go.Scatter(x=test["Date"].values, y=pred,
                                     name="Predicted", line=dict(color="orange", dash="dash")))
            fig.update_layout(title=f"{model_choice} — Actual vs Predicted",
                              xaxis_title="Date", yaxis_title="HHS Care")
            st.plotly_chart(fig, use_container_width=True)

            if model is not None:
                recent = df_feat["hhs_care"].values.tolist()
                forecast_dates  = pd.date_range(df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=forecast_days)
                forecast_values = []
                for fdate in forecast_dates:
                    row = {
                        "lag_1": recent[-1], "lag_7": recent[-7],
                        "lag_14": recent[-14], "lag_30": recent[-30],
                        "rolling_7": np.mean(recent[-7:]),
                        "cbp_transfers":   df["cbp_transfers"].iloc[-30:].mean(),
                        "hhs_discharged":  df["hhs_discharged"].iloc[-30:].mean(),
                        "net_daily_intake":df["net_daily_intake"].iloc[-30:].mean(),
                        "day_of_week": fdate.dayofweek,
                        "day_of_year": fdate.dayofyear,
                    }
                    val = model.predict(pd.DataFrame([row]))[0]
                    forecast_values.append(max(0, val))
                    recent.append(val)

                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=df["Date"].iloc[-90:], y=df["hhs_care"].iloc[-90:],
                                          name="Historical", line=dict(color="#58A6FF")))
                fig2.add_trace(go.Scatter(x=forecast_dates, y=forecast_values,
                                          name=f"{forecast_days}-day Forecast",
                                          line=dict(color="orange", dash="dash"),
                                          mode="lines+markers", marker=dict(size=4)))
                fig2.add_vline(x=str(df["Date"].iloc[-1].date()), line_dash="dot",
                               line_color="red", annotation_text="Forecast Start")
                fig2.update_layout(title=f"{forecast_days}-Day Ahead Forecast",
                                   xaxis_title="Date", yaxis_title="HHS Care")
                st.plotly_chart(fig2, use_container_width=True)

                fdf = pd.DataFrame({"Date": forecast_dates, "Forecast_HHS_Care": np.round(forecast_values, 0)})
                st.dataframe(fdf, use_container_width=True)
                st.download_button("Download Forecast CSV", fdf.to_csv(index=False),
                                   "forecast.csv", "text/csv")

# PAGE 5 — KPI Summary

elif page == "📋 KPI Summary":
    st.title("📋 KPI Summary Dashboard")
    st.markdown("Complete key performance indicators for the UAC care system.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak HHS Care",        f"{int(df_filtered['hhs_care'].max()):,}")
    c2.metric("Peak System Load",     f"{int(df_filtered['total_system_load'].max()):,}")
    c3.metric("Avg Net Intake/Day",   f"{df_filtered['net_daily_intake'].mean():.1f}")
    c4.metric("Avg Discharge Offset", f"{df_filtered['discharge_offset_ratio'].mean():.3f}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Pressure Days",  f"{(df_filtered['net_daily_intake'] > 0).sum()}")
    c6.metric("Relief Days",    f"{(df_filtered['net_daily_intake'] < 0).sum()}")
    c7.metric("High-Load Days", f"{df_filtered['high_load_flag'].sum()}")
    c8.metric("Final Backlog",  f"{int(df_filtered['cumulative_backlog'].iloc[-1]):,}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    yearly = df_filtered.groupby("year").agg(
        Avg_HHS_Care     = ("hhs_care",          "mean"),
        Avg_Net_Intake   = ("net_daily_intake",   "mean"),
        Avg_Discharges   = ("hhs_discharged",     "mean"),
        Peak_System_Load = ("total_system_load",  "max"),
        High_Load_Days   = ("high_load_flag",     "sum"),
    ).round(1).reset_index()
    col1.subheader("Yearly Summary")
    col1.dataframe(yearly, use_container_width=True)

    monthly_p = df_filtered.groupby("month_label")["high_load_flag"].sum().reset_index()
    fig = px.bar(monthly_p, x="month_label", y="high_load_flag",
                 title="Monthly High-Pressure Days",
                 labels={"month_label": "Month", "high_load_flag": "Pressure Days"},
                 color="high_load_flag", color_continuous_scale="Reds")
    fig.update_layout(xaxis_tickangle=-45)
    col2.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation Heatmap")
    corr_cols = ["cbp_apprehended","cbp_custody","cbp_transfers",
                 "hhs_care","hhs_discharged","net_daily_intake","total_system_load"]
    corr = df_filtered[corr_cols].corr().round(2)
    fig2 = px.imshow(corr, text_auto=True, color_continuous_scale="RdYlGn",
                     zmin=-1, zmax=1, title="Feature Correlation Matrix")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Raw Data")
    st.dataframe(df_filtered[["Date","cbp_apprehended","cbp_custody","cbp_transfers",
                               "hhs_care","hhs_discharged","total_system_load",
                               "net_daily_intake","cumulative_backlog"]].reset_index(drop=True),
                 use_container_width=True)
    st.download_button("Download Filtered Data", df_filtered.to_csv(index=False),
                       "uac_filtered.csv", "text/csv")