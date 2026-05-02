import streamlit as st
import pandas as pd
import plotly.express as px
import os

# PAGE SETUP add 02
def simulate_policy_impact(
    df: pd.DataFrame,
    new_centers: int,
    extra_hours: int,
    extra_operators: int
) -> pd.DataFrame:
    """
    Simulates policy interventions and estimates impact on migration pressure
    """

    df = df.copy()

    # --- Assumptions (Explainable & Adjustable) ---
    center_capacity_boost = new_centers * 0.08      # 8% per new center
    hours_capacity_boost = extra_hours * 0.03       # 3% per extra hour
    operator_capacity_boost = extra_operators * 0.015  # 1.5% per operator

    total_capacity_boost = (
        center_capacity_boost +
        hours_capacity_boost +
        operator_capacity_boost
    )

    # Cap max effect to avoid unrealistic results
    total_capacity_boost = min(total_capacity_boost, 0.5)

    # Reduce effective usage pressure
    df["simulated_usage_pressure"] = (
        df["usage_to_enrolment_ratio"] * (1 - total_capacity_boost)
    )

    # Estimated wait time improvement (%)
    df["estimated_wait_time_reduction"] = total_capacity_boost * 100

    return df
# -----------------------------------------------------
def calculate_migration_risk_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate Migration Risk Index (MRI) at district-month level
    """

    df = df.sort_values(["state", "district", "month"]).copy()

    # 1️⃣ Month-on-Month Usage Growth
    df["usage_growth"] = (
        df.groupby(["state", "district"])["total_usage"]
        .pct_change()
        .fillna(0)
        .clip(lower=0)   # negative growth not needed for risk
    )

    # 2️⃣ Population Sensitivity Factor (simple, hackathon-safe)
    # You can improve this later with census data
    df["population_sensitivity"] = 1.0

    # Optional logic (if you want small districts to matter more)
    df.loc[df["total_enrolment"] < 10000, "population_sensitivity"] = 1.3
    df.loc[df["total_enrolment"] < 5000, "population_sensitivity"] = 1.5

    # 3️⃣ Migration Risk Index (MRI)
    df["migration_risk_index"] = (
        df["usage_to_enrolment_ratio"]
        * (1 + df["usage_growth"])
        * df["population_sensitivity"]        
    )

    # 4️⃣ Risk Category
    df["migration_risk_level"] = pd.cut(
        df["migration_risk_index"],
        bins=[-1, 10, 25, float("inf")],
        labels=["🟢 Stable", "🟨 Medium Risk", "🔴 High Risk"]
    )

    return df


# ----------------------------------------------------


st.set_page_config(
    page_title="Analytics Dashboard",
    layout="wide"
)

# LOAD DATA

@st.cache_data

def load_data():
    path = os.path.join("data", "processed", "enrolment_usage_mismatch.csv")
    df = pd.read_csv(path)
    df["month"] = pd.to_datetime(df["month"])
    return df

df = load_data()
df = calculate_migration_risk_index(df)


def has_data(d):
    return d is not None and not d.empty

# HEADER

st.title("Aadhaar Enrolment vs Usage")

st.markdown("""
### What does this dashboard show?

This dashboard compares:
- **Where Aadhaar was enrolled**
- **Where Aadhaar is actually being used**

📌 If usage is higher than enrolment → people have **moved into** that area  
📌 If usage is lower than enrolment → people have **moved out**

This helps identify migration patterns across India.""")

st.divider()

# SIDEBAR FILTERS

st.sidebar.header("🔎 Filters")

state = st.sidebar.selectbox(
    "State",
    ["All India"] + sorted(df["state"].dropna().unique())
)

filtered_df = df.copy()
if state != "All India":
    filtered_df = filtered_df[filtered_df["state"] == state]

districts = sorted(filtered_df["district"].dropna().unique())
district = st.sidebar.selectbox(
    "District",
    ["All Districts"] + districts
)

if district != "All Districts":
    filtered_df = filtered_df[filtered_df["district"] == district]

# KPI SUMMARY

st.subheader("📌 Key Summary")

if has_data(filtered_df):
    total_usage = int(filtered_df["total_usage"].sum())
    total_enrol = int(filtered_df["total_enrolment"].fillna(0).sum())
    ratio = total_usage / total_enrol if total_enrol > 0 else 0
    districts_count = filtered_df["district"].nunique()
else:
    total_usage = total_enrol = ratio = districts_count = 0

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Aadhaar Usage", f"{total_usage:,}")
c2.metric("Total Enrolment", f"{total_enrol:,}")
c3.metric("Usage / Enrolment Ratio", f"{ratio:.2f}")
c4.metric("Districts Covered", districts_count)

st.caption("Usage / Enrolment Ratio > 1 means higher demand than expected.")

st.divider()
# -----------------------------------------------------add 02
st.divider()
st.subheader("🏛️ Policy Impact Simulator (What-If Analysis)")

st.markdown("""
Simulate **government interventions** and observe their impact on
Aadhaar service pressure and migration risk.
""")

# --- POLICY INPUTS ---
c1, c2, c3 = st.columns(3)

with c1:
    new_centers = st.slider("📍 Add Aadhaar Centres", 0, 10, 2)

with c2:
    extra_hours = st.slider("🕒 Increase Working Hours (hrs/day)", 0, 6, 1)

with c3:
    extra_operators = st.slider("👥 Add Operators", 0, 30, 10)

# --- RUN SIMULATION ---
sim_df = simulate_policy_impact(
    filtered_df,
    new_centers,
    extra_hours,
    extra_operators
)
# ------------------------------------------------------add 02
if has_data(sim_df):

    avg_pressure_before = filtered_df["usage_to_enrolment_ratio"].mean()
    avg_pressure_after = sim_df["simulated_usage_pressure"].mean()

    avg_wait_reduction = sim_df["estimated_wait_time_reduction"].mean()

    k1, k2, k3 = st.columns(3)

    k1.metric(
        "Avg Usage Pressure (Before)",
        f"{avg_pressure_before:.2f}"
    )

    k2.metric(
        "Avg Usage Pressure (After)",
        f"{avg_pressure_after:.2f}",
        delta=f"-{(avg_pressure_before - avg_pressure_after):.2f}"
    )

    k3.metric(
        "Estimated Wait-Time Reduction",
        f"{avg_wait_reduction:.1f}%"
    )

st.caption(
    "Simulation based on service capacity assumptions. Values indicate expected directional impact."
)
# -------------------------------------------------------add 02
impact_view = (
    sim_df.groupby("district")[["usage_to_enrolment_ratio", "simulated_usage_pressure"]]
    .mean()
    .reset_index()
    .sort_values("usage_to_enrolment_ratio", ascending=False)
    .head(10)
)

fig_policy = px.bar(
    impact_view,
    x="district",
    y=["usage_to_enrolment_ratio", "simulated_usage_pressure"],
    barmode="group",
    title="Policy Impact: Usage Pressure Before vs After",
    labels={"value": "Usage Pressure", "variable": "Scenario"}
)

st.plotly_chart(fig_policy, use_container_width=True)
# -----------------------------------------------------
st.subheader("🚨 Migration Risk Overview")

if has_data(filtered_df):
    avg_mri = filtered_df["migration_risk_index"].mean()
    high_risk_districts = (
        filtered_df[filtered_df["migration_risk_level"] == "🔴 High Risk"]
        ["district"]
        .nunique()
    )
else:
    avg_mri = 0
    high_risk_districts = 0

c1, c2 = st.columns(2)
c1.metric("Average Migration Risk Index", f"{avg_mri:.2f}")
c2.metric("High Risk Districts", high_risk_districts)

st.caption("Higher MRI indicates sudden population inflow or service pressure.")
# --------------------------------
# TREND ANALYSIS

st.subheader("📈 Monthly Usage vs Enrolment Trend")

trend_df = (
    filtered_df
    .groupby("month")[["total_usage", "total_enrolment"]]
    .sum()
    .reset_index()
    .sort_values("month")
)

if has_data(trend_df):
    fig_trend = px.line(
        trend_df,
        x="month",
        y=["total_usage", "total_enrolment"],
        markers=True,
        labels={"value": "Count", "month": "Month"}
    )
    st.plotly_chart(fig_trend, use_container_width=True)
else:
    st.warning("No data available for selected filters.")

st.divider()
# -----------------------------------------------




# DISTRIBUTION

st.subheader("📊 Demand Pressure Distribution")

temp = filtered_df.copy()
temp["ratio_visual"] = temp["usage_to_enrolment_ratio"].clip(0, 5)

if has_data(temp):
    fig_hist = px.histogram(
        temp,
        x="ratio_visual",
        nbins=40,
        labels={"ratio_visual": "Usage / Enrolment Ratio (clipped)"}
    )
    st.plotly_chart(fig_hist, use_container_width=True)

st.divider()

# REGIONAL INSIGHTS

st.subheader("Regional Insights")

col1, col2 = st.columns(2)

state_rank = (
    df.groupby("state")["usage_to_enrolment_ratio"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig_state = px.bar(
    state_rank,
    x="usage_to_enrolment_ratio",
    y="state",
    orientation="h",
    title="Top States by Usage Pressure"
)

col1.plotly_chart(fig_state, use_container_width=True)

district_rank = (
    filtered_df.groupby("district")["usage_to_enrolment_ratio"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig_dist = px.bar(
    district_rank,
    x="usage_to_enrolment_ratio",
    y="district",
    orientation="h",
    title="Top Districts by Usage Pressure"
)

col2.plotly_chart(fig_dist, use_container_width=True)

st.divider()

# MIGRATION SIGNAL

st.subheader("Migration Signal")

signal_df = (
    filtered_df["migration_signal"]
    .value_counts()
    .reset_index()
)
signal_df.columns = ["Category", "Count"]

fig_signal = px.pie(
    signal_df,
    names="Category",
    values="Count"
)

st.plotly_chart(fig_signal, use_container_width=True)

st.divider()
# -----------------------------------
st.divider()
st.subheader("🧭 Migration Risk Index (District-Level)")

risk_view = (
    filtered_df.groupby(["state", "district", "migration_risk_level"])
    ["migration_risk_index"]
    .mean()
    .reset_index()
    .sort_values("migration_risk_index", ascending=False)
    .head(15)
)

fig_mri = px.bar(
    risk_view,
    x="migration_risk_index",
    y="district",
    color="migration_risk_level",
    orientation="h",
    title="Top High-Risk Districts by Migration Risk Index",
    color_discrete_map={
        "🔴 High Risk": "#d62728",
        "🟨 Medium Risk": "#ffbf00",
        "🟢 Stable": "#2ca02c"
    }
)

st.plotly_chart(fig_mri, use_container_width=True)
# ---------------------------------------------------

# DATA TABLE

# st.subheader("Detailed Data Table")

# st.dataframe(filtered_df, use_container_width=True)

# st.download_button(
#     "Download Data",
#     filtered_df.to_csv(index=False),
#     "uidai_filtered_data.csv"
# )
# DATA TABLE (FINAL SECTION)

st.divider()
st.subheader("Detailed Data Table (With Migration Risk Index)")

display_cols = [
    "month", "state", "district",
    "total_usage", "total_enrolment",
    "usage_to_enrolment_ratio",
    "migration_risk_index",
    "migration_risk_level"
]

st.dataframe(filtered_df[display_cols], use_container_width=True)

st.download_button(
    "Download Data",
    filtered_df[display_cols].to_csv(index=False),
    "uidai_migration_risk_data.csv"
)
# -----------------------------------------------------

def create_aggregates(df: pd.DataFrame):
    """
    Create aggregated datasets for dashboards
    """

    # 1️⃣ State-Month Aggregation
    state_month = (
        df.groupby(["state", "month", "dataset_type"])
        .size()
        .reset_index(name="total_transactions")
    )

    # 2️⃣ District-Month Aggregation
    district_month = (
        df.groupby(["state", "district", "month", "dataset_type"])
        .size()
        .reset_index(name="total_transactions")
    )

    # 3️⃣ State-District Summary (NO repetition)
    state_district = (
        df[["state", "district"]]
        .drop_duplicates()
        .sort_values(["state", "district"])
    )

    return state_month, district_month, state_district

