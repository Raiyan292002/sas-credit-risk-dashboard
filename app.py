import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.express as px

st.set_page_config(
    page_title="Credit Risk Dashboard",
    layout="wide"
)

# ---- CONFIG ----
DATA_PATH = Path("data/table_TMPSCOREDATA.csv")  # change if you rename the file

# ---- DATA LOADING & CLEANING ----
@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        st.error(f"Could not find data file at {path}. "
                 "Make sure the CSV from SAS is placed there.")
        st.stop()

    df = pd.read_csv(path)

    # Replace '.' with NaN so numeric columns can be converted properly
    df = df.replace('.', pd.NA)

    # Add a synthetic ID so we can refer to "customers" even if dataset has no ID column
    if "ACCOUNT_ID" not in df.columns:
        df.insert(0, "ACCOUNT_ID", range(1, len(df) + 1))

    # Numeric columns we care about for the dashboard
    num_cols = [
        "P_BAD1",  # predicted probability of BAD=1 (default)
        "LOAN",    # loan amount
        "MORTDUE",
        "VALUE",   # property value
        "DELINQ",  # number of delinquencies
        "DEBTINC", # debt-to-income ratio
        "NINQ",    # number of recent credit inquiries
        "DEROG"    # derogatory reports
    ]

    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Categorical fields of interest
    for c in ["JOB", "REASON"]:
        if c in df.columns:
            df[c] = df[c].fillna("Unknown")

    # Clean P_BAD1 to [0, 1]
    if "P_BAD1" not in df.columns:
        st.error("Required column 'P_BAD1' not found in the CSV.")
        st.stop()
    df["P_BAD1"] = df["P_BAD1"].clip(0, 1)

    # Loan defaults if missing
    if "LOAN" not in df.columns:
        st.error("Required column 'LOAN' not found in the CSV.")
        st.stop()

    return df

df = load_data(DATA_PATH)

st.title("Credit Risk Portfolio Dashboard")

st.caption(
    "This dashboard turns SAS model scores (P_BAD1) into actionable insight "
    "for credit risk, portfolio management, and collections."
)

# ---- SIDEBAR FILTERS ----
st.sidebar.header("Filters")

# JOB filter
job_options = sorted(df["JOB"].dropna().unique()) if "JOB" in df.columns else []
selected_jobs = st.sidebar.multiselect(
    "Job category (JOB)",
    options=job_options,
    default=job_options  # start with all selected
)

# REASON (loan purpose) filter
reason_options = sorted(df["REASON"].dropna().unique()) if "REASON" in df.columns else []
selected_reasons = st.sidebar.multiselect(
    "Loan purpose (REASON)",
    options=reason_options,
    default=reason_options
)

# Loan exposure range
loan_min, loan_max = float(df["LOAN"].min()), float(df["LOAN"].max())
selected_loan_range = st.sidebar.slider(
    "Loan amount range (LOAN)",
    min_value=loan_min,
    max_value=loan_max,
    value=(loan_min, loan_max),
    step=1000.0
)

# Minimum default probability
min_pd = st.sidebar.slider(
    "Minimum default probability (P_BAD1)",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.01
)

# Top N control
top_n = st.sidebar.number_input(
    "Top N high-risk to show",
    min_value=50,
    max_value=5000,
    value=500,
    step=50
)

# Optional: force reload
if st.sidebar.button("Reload data"):
    load_data.clear()
    df = load_data(DATA_PATH)

# ---- APPLY FILTERS ----
q = df.copy()

if "JOB" in q.columns and selected_jobs:
    q = q[q["JOB"].isin(selected_jobs)]

if "REASON" in q.columns and selected_reasons:
    q = q[q["REASON"].isin(selected_reasons)]

q = q[(q["LOAN"] >= selected_loan_range[0]) & (q["LOAN"] <= selected_loan_range[1])]
q = q[q["P_BAD1"] >= min_pd]

# ---- KPI CARDS ----
st.markdown("### Portfolio Snapshot (Filtered)")

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

kpi1.metric("Customers (filtered)", f"{len(q):,}")

mean_pd = q["P_BAD1"].mean() if len(q) else np.nan
kpi2.metric("Mean default probability", f"{mean_pd:.3f}" if len(q) else "—")

high_risk_count = (q["P_BAD1"] >= 0.8).sum() if len(q) else 0
kpi3.metric("High-risk (P_BAD1 ≥ 0.8)", f"{high_risk_count:,}")

avg_loan = q["LOAN"].mean() if len(q) else np.nan
kpi4.metric("Average loan amount (LOAN)", f"${avg_loan:,.0f}" if len(q) else "—")

st.caption(
    "These KPIs help credit and risk leaders quickly see how large, how risky, "
    "and how valuable the currently selected slice of the portfolio is."
)

# ---- MAIN LAYOUT ----
left, right = st.columns([2.1, 1.4])

# LEFT: RISK DISTRIBUTION + BREAKDOWNS
with left:
    st.subheader("Risk Distribution (P_BAD1)")

    if len(q):
        # Bucket probabilities for a smoother histogram
        dist = (
            q.assign(bin=(q["P_BAD1"] * 50).round() / 50)  # 0.02 wide bins
             .groupby("bin", as_index=False)
             .size()
        )
        fig_hist = px.bar(
            dist,
            x="bin",
            y="size",
            labels={"bin": "Default probability (P_BAD1)", "size": "Number of customers"},
            title="Distribution of predicted default risk"
        )
        fig_hist.add_vline(
            x=min_pd,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Threshold = {min_pd:.2f}",
            annotation_position="top left"
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("No customers match the current filter selection.")

    st.subheader("Risk by Job and Loan Purpose")

    if len(q):
        if "JOB" in q.columns:
            by_job = (
                q.groupby("JOB", as_index=False)
                 .agg(
                     count=("ACCOUNT_ID", "count"),
                     mean_pd=("P_BAD1", "mean")
                 )
                 .sort_values("count", ascending=False)
            )
            fig_job = px.bar(
                by_job,
                x="JOB",
                y="count",
                hover_data=["mean_pd"],
                labels={"count": "Customers", "JOB": "Job category"},
                title="Customer count by job (hover for mean default probability)"
            )
            st.plotly_chart(fig_job, use_container_width=True)

        if "REASON" in q.columns:
            by_reason = (
                q.groupby("REASON", as_index=False)
                 .agg(
                     count=("ACCOUNT_ID", "count"),
                     mean_pd=("P_BAD1", "mean")
                 )
                 .sort_values("count", ascending=False)
            )
            fig_reason = px.bar(
                by_reason,
                x="REASON",
                y="count",
                hover_data=["mean_pd"],
                labels={"count": "Customers", "REASON": "Loan purpose"},
                title="Customer count by loan purpose (hover for mean default probability)"
            )
            st.plotly_chart(fig_reason, use_container_width=True)

    st.caption(
        "These breakdowns help identify which job types and loan purposes are "
        "driving the most risk, so policy can be tightened or relaxed in the right places."
    )

# RIGHT: HIGH-RISK QUEUE
with right:
    st.subheader("High-Risk Customer Queue")

    if len(q):
        ranked = q.sort_values(
            ["P_BAD1", "LOAN"],
            ascending=[False, False]
        ).head(int(top_n))

        # Choose columns that are useful for a bank audience
        cols_to_show = [
            "ACCOUNT_ID",
            "P_BAD1",
            "JOB",
            "REASON",
            "LOAN",
            "MORTDUE",
            "VALUE",
            "DELINQ",
            "DEBTINC"
        ]
        cols_to_show = [c for c in cols_to_show if c in ranked.columns]

        display_df = ranked[cols_to_show].copy()
        if "P_BAD1" in display_df.columns:
            display_df["P_BAD1"] = display_df["P_BAD1"].round(3)

        st.dataframe(
            display_df,
            use_container_width=True,
            height=480
        )

        st.caption(
            "This ranked list supports collections and monitoring teams by showing "
            "exactly which high-risk, high-exposure accounts to focus on first."
        )

        st.download_button(
            "Download filtered customers as CSV",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name="high_risk_customers_filtered.csv",
            mime="text/csv"
        )
    else:
        st.info("No high-risk customers to show for the chosen filters.")

# ---- OPTIONAL: SIMPLE WHAT-IF DEMO ----
st.divider()
with st.expander("What-if risk scenario (illustrative demo)"):
    st.write(
        "This section shows how changing some basic features might affect default risk. "
        "In production, this would call a live SAS scoring service."
    )
    col_a, col_b, col_c = st.columns(3)

    loan_input = col_a.slider(
        "Loan amount (LOAN)",
        min_value=loan_min,
        max_value=loan_max,
        value=float(np.median(df["LOAN"])),
        step=1000.0
    )

    delinq_input = col_b.slider(
        "Number of delinquencies (DELINQ)",
        min_value=0,
        max_value=int(np.nanmax(df["DELINQ"])) if "DELINQ" in df.columns and df["DELINQ"].notna().any() else 10,
        value=1,
        step=1
    )

    debtinc_input = col_c.slider(
        "Debt-to-income ratio (DEBTINC)",
        min_value=0.0,
        max_value=60.0,
        value=30.0,
        step=1.0
    )

    # Simple proxy formula – purely illustrative
    base = 0.1
    proxy_pd = base \
        + 0.000002 * loan_input \
        + 0.04 * delinq_input \
        + 0.005 * max(debtinc_input - 30, 0)
    proxy_pd = float(np.clip(proxy_pd, 0, 1))

    st.metric("Estimated default probability (demo)", f"{proxy_pd:.3f}")
    st.caption(
        "In a real implementation, this panel would call the SAS Viya scoring API "
        "to simulate the effect of policy or customer changes on predicted default risk."
    )

