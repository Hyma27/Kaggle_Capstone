# 📊 AI-Powered Business Analytics Agent

An AI-driven Business Intelligence (BI) platform that automates the complete analytics workflow. The application functions as a virtual business analyst, enabling users to upload raw datasets, automatically clean anomalies, profile statistical metrics, customize charts, evaluate domain-specific KPIs, chat with their data using Natural Language, forecast seasonal trends, and export professional PDF briefings.

---

## 🏗️ Agent Architecture

```text
                  User Upload
                      │
                      ▼
           Business Analytics Agent (Streamlit Core)
                      │
 ┌────────────────────┼────────────────────┐
 │                                         │
 ▼                                         ▼
Data Cleaning Agent                 Data Profiling Agent
(Type fixes, Null imputation,       (High-level metrics, Quality checks,
 Outlier clipping, Deduplication)    Correlation Heatmap)
         │                                 │
         └────────────────────┬────────────┘
                              │
                              ▼
                       Dashboard Agent
                       (Plotly-express visualizations)
                              │
                              ▼
                           KPI Agent
                           (Domain detection & KPI card summary)
                              │
                              ▼
                         Insight Agent
                         (Gemini NLP query & safe local python sandbox)
                              │
                              ▼
                        Forecast Agent
                        (Statsmodels Holt-Winters Extrapolations)
                              │
                              ▼
                     Recommendation Agent
                     (Gemini McKinsey-style consulting briefs)
                              │
                              ▼
                       Report Generator
                       (ReportLab PDF compiler & CSV/Excel downloads)
```

---

## 🌟 Key Features

1. **Upload & Validation**: Seamlessly parses **CSV**, **Excel**, and **JSON** files. Validates rows, column boundaries, and datatype distributions.
2. **Interactive Data Cleaning**:
   - Imputes missing cells using mean, median, mode, constant, or forward/backward fills.
   - Cleans formatted strings (e.g. converting `$1,200` and `85%` to clean floats).
   - Detects outliers using IQR or Z-score boundaries and applies clipping or drop filters.
   - Eliminates duplicate entries and keeps an interactive audit trail.
3. **Data Profiling**: Generates column profiles, skewness metrics, correlation heatmaps, and quality warning alerts (such as constant columns or high null density).
4. **Custom Visualization Dashboard**: Drag-and-drop variables to build interactive Plotly charts (Bar, Line, Scatter, Pie, Box, Histogram).
5. **Automated KPI Cards**: Auto-detects the dataset business domain (**Sales/Retail**, **SaaS/Subscription**, **Operations/Inventory**) and populates standard scorecard indicators (AOV, Churn, LTV, Turnover, Profit Margins, etc.) with custom override mapping sliders.
6. **AI Analytics Chat (NLQ)**: Type natural language questions (e.g., *"Show the top 5 product items by revenue as a bar chart"*). The agent uses Gemini to write python code, executes it locally, and renders textual answers and Plotly interactive plots in the chat bubbles.
7. **Time-Series Forecasting**: Detects date sequences, groups metrics at daily/weekly/monthly frequencies, and fits **Holt-Winters Exponential Smoothing** models to project future paths with progressive 95% confidence bands.
8. **Consulting Advisory Engine**: Evaluates current performance states to draft structured McKinsey-style recommendations (Domain, Impact, Ease, Detail, and Immediate Action Steps) with built-in rule-based fallbacks.
9. **PDF Report Exporter**: Packages metadata, calculated KPI tables, warnings, and AI recommendations into a beautifully structured, multi-page business document using **ReportLab**.

---

## 🛠️ Technology Stack

- **Frontend & Navigation**: [Streamlit](https://streamlit.io/) (1.53+)
- **Data Wrangling**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Visualizations**: [Plotly Express](https://plotly.com/python/)
- **Forecasting & Modeling**: [Statsmodels](https://www.statsmodels.org/), [Scikit-Learn](https://scikit-learn.org/)
- **Large Language Model API**: [Google GenAI / GenerativeAI SDKs](https://github.com/google/generative-ai-python)
- **PDF Construction**: [ReportLab](https://www.reportlab.com/)

---

## 🚀 Running the Project

### 1. Prerequisites
Ensure you have Python 3.10+ installed. Install the required libraries:
```bash
pip install pandas numpy streamlit plotly scikit-learn statsmodels reportlab google-genai openpyxl
```

### 2. Startup Application
Run the Streamlit server from the project directory:
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your web browser.

### 3. Demo Setup
To explore the system immediately, upload the pre-generated **`sample_sales_data.csv`** file in the workspace directory. It contains transactional retail metrics with missing fields, duplicate rows, and currency formats to show the automated agents in action.
