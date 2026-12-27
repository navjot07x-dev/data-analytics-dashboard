# Interactive Data Analytics Dashboard

**[Live Demo → data-analytics-dashboard52k.streamlit.app](https://data-analytics-dashboard52k.streamlit.app)**

An interactive, end-to-end **Data Analytics & Quality Dashboard** built with **Python**, **Pandas**, **Plotly**, and **Streamlit**. Upload any CSV or Excel file to automatically audit data quality, clean missing values, detect statistical outliers using the IQR method, explore interactive visualizations, and export reports.

## Features

- **Data Quality Audit** — Row/column KPIs, missing-value percentage charts, duplicate detection, and column type classification.
- **One-Click Data Cleaner** — Remove duplicates and handle missing numeric (`median`, `mean`, `drop`) or categorical (`mode`, `Unknown`, `drop`) values with instant CSV export.
- **Statistical Engine & IQR Outlier Detection** — Descriptive stats (`mean`, `median`, `std`, `Q1`, `Q3`, `skewness`) and configurable `Q1 - k·IQR` / `Q3 + k·IQR` outlier flagging.
- **Interactive Plotly Visuals** — Histogram (with marginal box plot), Scatter Plot, Category Bar Chart (mean/sum/median/count), and Pearson Correlation Heatmap.
- **Automated Insights & Report Export** — Generates plain-English findings and lets you download a Markdown summary report.
- **Clean Architecture** — Pure Pandas/NumPy engine (`analyzer.py`) separated cleanly from the Streamlit UI (`app.py`).

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch dashboard
streamlit run app.py
```

Open `http://localhost:8501` in your browser. It loads with a realistic sample dataset (`samples/student_performance.csv`) containing missing values, duplicates, and outliers so you can test every feature immediately.

## Project Structure

```text
data-analytics-dashboard/
├── analyzer.py                  # Pure Pandas/NumPy analytics & cleaning engine
├── app.py                       # Streamlit UI & interactive Plotly charts
├── samples/
│   └── student_performance.csv  # Sample BCA/BSc IT dataset
├── requirements.txt
├── .gitignore
└── README.md
```

## Deploy for Free

Push this repository to GitHub and deploy directly on [Streamlit Community Cloud](https://share.streamlit.io/) — select `app.py` as the entry point to get a live public link for your portfolio.

## License

MIT
