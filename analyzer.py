"""Pure Pandas/NumPy data analysis engine (zero UI code).

Keeping analytics logic separate from Streamlit makes it easy to unit-test
and reuse in a CLI script or REST API.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Classify dataframe columns into numeric, categorical, and datetime groups."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    categorical_cols = [
        c for c in df.columns if c not in numeric_cols and c not in datetime_cols
    ]
    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
    }


def data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """Audit missing values, duplicate rows, and per-column metadata."""
    total_cells = max(df.shape[0] * df.shape[1], 1)
    missing_counts = df.isna().sum()
    missing_total = int(missing_counts.sum())
    duplicate_rows = int(df.duplicated().sum())

    summary_rows = []
    for col in df.columns:
        miss = int(missing_counts[col])
        summary_rows.append(
            {
                "Column": col,
                "Type": str(df[col].dtype),
                "Missing": miss,
                "Missing %": round((miss / max(len(df), 1)) * 100, 2),
                "Unique": int(df[col].nunique(dropna=True)),
            }
        )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_total": missing_total,
        "missing_pct": round((missing_total / total_cells) * 100, 2),
        "duplicate_rows": duplicate_rows,
        "column_summary": pd.DataFrame(summary_rows),
    }


def clean_dataframe(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean a copy of `df` and return (cleaned_df, stats_of_actions_taken).

    numeric_strategy: 'median' | 'mean' | 'drop' | 'none'
    categorical_strategy: 'mode' | 'unknown' | 'drop' | 'none'
    """
    cleaned = df.copy()
    stats = {"duplicates_removed": 0, "numeric_filled": 0, "categorical_filled": 0, "rows_dropped": 0}

    if drop_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        stats["duplicates_removed"] = before - len(cleaned)

    types = detect_column_types(cleaned)

    # Handle numeric missing values
    if numeric_strategy in {"median", "mean"}:
        for col in types["numeric"]:
            miss = int(cleaned[col].isna().sum())
            if miss > 0 and cleaned[col].notna().any():
                fill_val = cleaned[col].median() if numeric_strategy == "median" else cleaned[col].mean()
                cleaned[col] = cleaned[col].fillna(fill_val)
                stats["numeric_filled"] += miss
    elif numeric_strategy == "drop" and types["numeric"]:
        before = len(cleaned)
        cleaned = cleaned.dropna(subset=types["numeric"])
        stats["rows_dropped"] += before - len(cleaned)

    # Handle categorical missing values
    if categorical_strategy in {"mode", "unknown"}:
        for col in types["categorical"]:
            miss = int(cleaned[col].isna().sum())
            if miss > 0:
                if categorical_strategy == "mode":
                    modes = cleaned[col].mode(dropna=True)
                    fill_val = modes.iloc[0] if not modes.empty else "Unknown"
                else:
                    fill_val = "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)
                stats["categorical_filled"] += miss
    elif categorical_strategy == "drop" and types["categorical"]:
        before = len(cleaned)
        cleaned = cleaned.dropna(subset=types["categorical"])
        stats["rows_dropped"] += before - len(cleaned)

    return cleaned, stats


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for all numeric columns."""
    num_cols = detect_column_types(df)["numeric"]
    if not num_cols:
        return pd.DataFrame()

    rows = []
    for col in num_cols:
        s = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        if s.empty:
            continue
        rows.append(
            {
                "Column": col,
                "Count": int(s.count()),
                "Mean": round(float(s.mean()), 2),
                "Median": round(float(s.median()), 2),
                "Std Dev": round(float(s.std(ddof=1)), 2) if len(s) > 1 else 0.0,
                "Min": round(float(s.min()), 2),
                "Q1 (25%)": round(float(s.quantile(0.25)), 2),
                "Q3 (75%)": round(float(s.quantile(0.75)), 2),
                "Max": round(float(s.max()), 2),
                "Skewness": round(float(s.skew()), 2) if len(s) > 2 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def detect_outliers_iqr(df: pd.DataFrame, column: str, factor: float = 1.5) -> dict[str, Any]:
    """Detect outliers in `column` using the Interquartile Range (IQR) rule.

    Lower fence = Q1 - factor * IQR
    Upper fence = Q3 + factor * IQR
    """
    s = df[column].replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 4:
        return {"count": 0, "lower": None, "upper": None, "iqr": 0.0, "rows": pd.DataFrame()}

    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr

    mask = (df[column] < lower) | (df[column] > upper)
    outlier_rows = df[mask].copy()

    return {
        "count": int(len(outlier_rows)),
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "lower": round(lower, 2),
        "upper": round(upper, 2),
        "rows": outlier_rows,
    }


def top_correlations(df: pd.DataFrame, min_abs: float = 0.0) -> list[dict[str, Any]]:
    """Return numeric column pairs sorted by absolute Pearson correlation strength."""
    num_cols = detect_column_types(df)["numeric"]
    if len(num_cols) < 2:
        return []

    corr = df[num_cols].corr(numeric_only=True)
    pairs: list[dict[str, Any]] = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            val = corr.iloc[i, j]
            if pd.isna(val):
                continue
            r = float(val)
            if abs(r) >= min_abs:
                pairs.append(
                    {
                        "col_a": num_cols[i],
                        "col_b": num_cols[j],
                        "correlation": round(r, 3),
                        "abs_corr": abs(r),
                    }
                )
    pairs.sort(key=lambda item: item["abs_corr"], reverse=True)
    return pairs


def generate_insights(df: pd.DataFrame) -> list[str]:
    """Generate plain-English insights directly from the dataframe statistics."""
    insights: list[str] = []
    quality = data_quality_report(df)
    types = detect_column_types(df)

    insights.append(
        f"Dataset contains **{quality['rows']:,} rows** and **{quality['columns']} columns** "
        f"({len(types['numeric'])} numeric, {len(types['categorical'])} categorical)."
    )

    if quality["missing_total"] > 0:
        insights.append(
            f"Data quality alert: **{quality['missing_total']:,} missing cells** "
            f"({quality['missing_pct']}%) detected. Use the **Data Cleaner** tab to fix them."
        )
    else:
        insights.append("Data completeness looks great: **0 missing values** found.")

    if quality["duplicate_rows"] > 0:
        insights.append(
            f"Found **{quality['duplicate_rows']:,} exact duplicate row(s)** that can be dropped."
        )

    # Strongest correlations
    pairs = top_correlations(df, min_abs=0.4)
    for p in pairs[:3]:
        direction = "positive" if p["correlation"] > 0 else "negative"
        strength = "Strong" if p["abs_corr"] >= 0.7 else "Moderate"
        insights.append(
            f"{strength} {direction} correlation (**r = {p['correlation']}**) between "
            f"**{p['col_a']}** and **{p['col_b']}**."
        )

    # Outlier highlights
    outlier_hits = []
    for col in types["numeric"]:
        res = detect_outliers_iqr(df, col)
        if res["count"] > 0:
            outlier_hits.append((col, res["count"]))
    outlier_hits.sort(key=lambda x: x[1], reverse=True)
    for col, count in outlier_hits[:3]:
        insights.append(
            f"**{col}** has **{count} outlier(s)** according to the IQR rule (1.5 × IQR)."
        )

    # Top category
    for col in types["categorical"][:2]:
        vc = df[col].value_counts(dropna=True)
        if not vc.empty:
            top_name = vc.index[0]
            top_count = int(vc.iloc[0])
            pct = round((top_count / max(len(df), 1)) * 100, 1)
            insights.append(
                f"Most common **{col}**: **{top_name}** ({top_count} rows, {pct}%)."
            )

    return insights


def build_markdown_report(dataset_name: str, df: pd.DataFrame) -> str:
    """Create a downloadable Markdown summary report."""
    lines = [f"# Analytics Summary Report: {dataset_name}", ""]
    lines.append("## Key Insights")
    for item in generate_insights(df):
        lines.append(f"- {item}")

    summary = numeric_summary(df)
    if not summary.empty:
        lines.append("")
        lines.append("## Numeric Summary Statistics")
        lines.append("")
        headers = list(summary.columns)
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for _, row in summary.iterrows():
            lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    return "\n".join(lines) + "\n"
