"""Interactive Data Analytics Dashboard built with Streamlit, Pandas & Plotly."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import analyzer

SAMPLE_CSV = Path(__file__).resolve().parent / "samples" / "student_performance.csv"

st.set_page_config(
    page_title="Interactive Data Analytics Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Interactive Data Analytics Dashboard")
st.caption(
    "Upload any CSV or Excel dataset to audit data quality, clean missing values, "
    "detect outliers (IQR), explore interactive charts, and export reports."
)

# ---------------------------------------------------------------------------
# Sidebar — Data Source & Global Filters
# ---------------------------------------------------------------------------
st.sidebar.header("1. Data Source")
uploaded = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])

if uploaded is not None:
    dataset_name = uploaded.name
    if uploaded.name.lower().endswith(".csv"):
        raw_df = pd.read_csv(uploaded)
    else:
        raw_df = pd.read_excel(uploaded)
else:
    dataset_name = "student_performance.csv (sample)"
    raw_df = pd.read_csv(SAMPLE_CSV)
    st.sidebar.info("Using sample BCA student dataset. Upload your own file above!")

st.sidebar.header("2. Quick Cleaning")
apply_clean = st.sidebar.checkbox("Apply cleaning across dashboard", value=False)
drop_dupes = st.sidebar.checkbox("Drop duplicate rows", value=True, disabled=not apply_clean)
num_strat = st.sidebar.selectbox(
    "Numeric missing values",
    ["median", "mean", "drop", "none"],
    index=0,
    disabled=not apply_clean,
)
cat_strat = st.sidebar.selectbox(
    "Text missing values",
    ["mode", "unknown", "drop", "none"],
    index=0,
    disabled=not apply_clean,
)

if apply_clean:
    df, clean_stats = analyzer.clean_dataframe(
        raw_df,
        drop_duplicates=drop_dupes,
        numeric_strategy=num_strat,
        categorical_strategy=cat_strat,
    )
else:
    df = raw_df.copy()
    clean_stats = None

types = analyzer.detect_column_types(df)

# Optional category filter
if types["categorical"]:
    st.sidebar.header("3. Filter Data")
    filter_col = st.sidebar.selectbox("Filter by column (optional)", ["None"] + types["categorical"])
    if filter_col != "None":
        options = sorted(df[filter_col].dropna().astype(str).unique().tolist())
        selected = st.sidebar.multiselect(f"Values in {filter_col}", options, default=options)
        df = df[df[filter_col].astype(str).isin(selected)]

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Overview & Quality",
        "2. Data Cleaner",
        "3. Stats & Outliers",
        "4. Visual Explorer",
        "5. Auto Insights",
    ]
)

# === TAB 1: OVERVIEW & QUALITY ===
with tab1:
    quality = analyzer.data_quality_report(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{quality['rows']:,}")
    c2.metric("Columns", quality["columns"])
    c3.metric("Missing Cells", f"{quality['missing_total']:,}", f"{quality['missing_pct']}%", delta_color="inverse")
    c4.metric("Duplicate Rows", f"{quality['duplicate_rows']:,}")

    st.subheader(f"Dataset Preview — `{dataset_name}`")
    st.dataframe(df.head(50), width="stretch")

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("Column Audit")
        st.dataframe(quality["column_summary"], width="stretch", hide_index=True)

    with col_right:
        st.subheader("Missing Values by Column")
        miss_df = quality["column_summary"][quality["column_summary"]["Missing"] > 0]
        if miss_df.empty:
            st.success("Zero missing values in the current view!")
        else:
            fig = px.bar(
                miss_df,
                x="Column",
                y="Missing",
                text="Missing",
                color="Missing %",
                color_continuous_scale="OrRd",
            )
            fig.update_layout(height=340, margin=dict(t=20, b=20))
            st.plotly_chart(fig, width="stretch")

# === TAB 2: DATA CLEANER ===
with tab2:
    st.subheader("One-Click Data Cleaning Preview")
    col_a, col_b, col_c = st.columns(3)
    c_dupes = col_a.checkbox("Remove exact duplicates", value=True, key="clean_dupes")
    c_num = col_b.selectbox("Numeric nulls", ["median", "mean", "drop", "none"], key="clean_num")
    c_cat = col_c.selectbox("Categorical nulls", ["mode", "unknown", "drop", "none"], key="clean_cat")

    preview_df, p_stats = analyzer.clean_dataframe(
        raw_df,
        drop_duplicates=c_dupes,
        numeric_strategy=c_num,
        categorical_strategy=c_cat,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Duplicates Removed", p_stats["duplicates_removed"])
    m2.metric("Numeric Cells Filled", p_stats["numeric_filled"])
    m3.metric("Text Cells Filled", p_stats["categorical_filled"])
    m4.metric("Rows Dropped", p_stats["rows_dropped"])

    st.dataframe(preview_df.head(50), width="stretch")

    csv_bytes = preview_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Cleaned CSV",
        data=csv_bytes,
        file_name="cleaned_dataset.csv",
        mime="text/csv",
        type="primary",
    )

# === TAB 3: STATISTICS & OUTLIERS ===
with tab3:
    summary = analyzer.numeric_summary(df)
    if summary.empty:
        st.warning("No numeric columns found in this dataset.")
    else:
        st.subheader("Descriptive Statistics")
        st.dataframe(summary, width="stretch", hide_index=True)

        st.divider()
        st.subheader("IQR Outlier Detector")
        o_col1, o_col2 = st.columns([2, 1])
        target_col = o_col1.selectbox("Select numeric column", types["numeric"])
        iqr_factor = o_col2.slider("IQR multiplier (standard = 1.5)", 1.0, 3.0, 1.5, 0.1)

        out = analyzer.detect_outliers_iqr(df, target_col, factor=iqr_factor)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Outliers Found", out["count"])
        k2.metric("IQR (Q3 - Q1)", out["iqr"])
        k3.metric("Lower Fence", str(out["lower"]))
        k4.metric("Upper Fence", str(out["upper"]))

        fig_box = px.box(df, y=target_col, points="all", title=f"Distribution & Outliers: {target_col}")
        st.plotly_chart(fig_box, width="stretch")

        if out["count"] > 0:
            st.warning(f"Showing {out['count']} flagged outlier row(s) for **{target_col}**:")
            st.dataframe(out["rows"], width="stretch")
        else:
            st.success(f"No outliers detected in **{target_col}** at {iqr_factor} × IQR.")

# === TAB 4: VISUAL EXPLORER ===
with tab4:
    st.subheader("Interactive Chart Builder")
    chart_type = st.radio(
        "Chart type",
        ["Histogram", "Scatter Plot", "Category Bar Chart", "Correlation Heatmap"],
        horizontal=True,
    )

    if chart_type == "Histogram":
        if not types["numeric"]:
            st.warning("No numeric columns available.")
        else:
            x_col = st.selectbox("Column", types["numeric"], key="hist_x")
            color_col = st.selectbox("Color by (optional)", ["None"] + types["categorical"], key="hist_c")
            fig = px.histogram(
                df,
                x=x_col,
                color=None if color_col == "None" else color_col,
                marginal="box",
                nbins=20,
                title=f"Distribution of {x_col}",
            )
            st.plotly_chart(fig, width="stretch")

    elif chart_type == "Scatter Plot":
        if len(types["numeric"]) < 2:
            st.warning("Need at least 2 numeric columns for a scatter plot.")
        else:
            sc1, sc2, sc3 = st.columns(3)
            x_col = sc1.selectbox("X-axis", types["numeric"], index=0, key="sc_x")
            y_col = sc2.selectbox("Y-axis", types["numeric"], index=1, key="sc_y")
            color_col = sc3.selectbox("Color by (optional)", ["None"] + types["categorical"], key="sc_c")
            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                color=None if color_col == "None" else color_col,
                title=f"{x_col} vs {y_col}",
            )
            st.plotly_chart(fig, width="stretch")

    elif chart_type == "Category Bar Chart":
        if not types["categorical"] or not types["numeric"]:
            st.warning("Need at least 1 categorical and 1 numeric column.")
        else:
            bc1, bc2, bc3 = st.columns(3)
            cat_col = bc1.selectbox("Category (X)", types["categorical"], key="bar_x")
            val_col = bc2.selectbox("Metric (Y)", types["numeric"], key="bar_y")
            agg = bc3.selectbox("Aggregation", ["mean", "sum", "median", "count"], key="bar_agg")
            grouped = df.groupby(cat_col, dropna=False)[val_col].agg(agg).reset_index()
            fig = px.bar(
                grouped,
                x=cat_col,
                y=val_col,
                text_auto=".2f",
                color=cat_col,
                title=f"{agg.title()} of {val_col} by {cat_col}",
            )
            st.plotly_chart(fig, width="stretch")

    else:
        if len(types["numeric"]) < 2:
            st.warning("Need at least 2 numeric columns for a correlation heatmap.")
        else:
            corr = df[types["numeric"]].corr(numeric_only=True).round(2)
            fig = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Pearson Correlation Heatmap (-1 to +1)",
            )
            st.plotly_chart(fig, width="stretch")

# === TAB 5: AUTO INSIGHTS ===
with tab5:
    st.subheader("Automatically Generated Insights")
    insights = analyzer.generate_insights(df)
    for item in insights:
        st.markdown(f"- {item}")

    pairs = analyzer.top_correlations(df)
    if pairs:
        st.subheader("All Numeric Correlation Pairs")
        st.dataframe(
            pd.DataFrame(pairs)[["col_a", "col_b", "correlation"]].rename(
                columns={"col_a": "Column A", "col_b": "Column B", "correlation": "Pearson r"}
            ),
            width="stretch",
            hide_index=True,
        )

    report_md = analyzer.build_markdown_report(dataset_name, df)
    st.download_button(
        label="⬇️ Download Summary Report (.md)",
        data=report_md.encode("utf-8"),
        file_name="analytics_report.md",
        mime="text/markdown",
        type="primary",
    )
