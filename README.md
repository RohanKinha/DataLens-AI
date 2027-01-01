---
title: DataLens AI
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: LLM-Powered Automated Exploratory Data Analysis Tool
---

# 🧠 DataLens AI — LLM-Powered Automated EDA Tool

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-3.8_Flash_+_4_Hydrogen-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.19+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

**Upload CSV, Excel or JSON. Get full EDA in seconds. No code required.**

[Open on Streamlit](https://datalens-ai-project.streamlit.app/) · [Open on Hugging Face](https://rohan-kinha-datalens-ai.hf.space/) · [GitHub repository](https://github.com/RohanKinha/DataLens-AI)

</div>

---

## Overview

DataLens AI is an AI-powered Exploratory Data Analysis platform. Upload a CSV, Excel or JSON dataset and instantly get statistical profiling, interactive visualizations, Gemini-generated narrative insights, and a conversational interface to query your data in plain English — all without writing a single line of code.

---

## Supported uploads

- CSV (`.csv`) with a header row.
- Excel (`.xlsx`, `.xls`) using the first worksheet and its first row as headers.
- JSON (`.json`) as an array of records, a single flat record or an object of columns. Nested cells in records are preserved as JSON text.

## Features

Select **Get started** on Home to upload a dataset and open Data Profile. Hover over marks for values, drag to zoom, double-click to reset or use the Plotly toolbar to export a PNG.

| Page | What it does |
|-----|-------------|
| **Home** | Start a new analysis or return to your active dataset |
| **Upload Data** | Load a CSV, Excel or JSON file |
| 📊 **Data Profile** | Shape, missing values, descriptive stats, skewness, kurtosis, correlations |
| 📈 **Visualizations** | Histograms, heatmap, bar charts, scatter plots, missing values (Plotly) |
| 🤖 **AI Insights** | Gemini-generated narrative report with ML recommendations |
| 💬 **Ask AI** | Multi-turn natural language Q&A about your dataset |
| 🔍 **Outliers** | IQR + Z-score methods with visual box plots |
| 🗃️ **SQL Query** | Write SQL directly against your uploaded dataset |
| 📄 **Reports** | Download a full analysis report as a PDF |

---

## Installation

```bash
git clone https://github.com/RohanKinha/DataLens-AI.git DataLens-AI
cd DataLens-AI
pip install -r requirements.txt
streamlit run app.py
```

App runs at **http://localhost:8501**

> Get a free Gemini API key at [https://aistudio.google.com/](https://aistudio.google.com/)

---

## Project Structure

```
DataLens-AI/
├── app.py                   # Main Streamlit app (7 tabs)
├── requirements.txt
├── .streamlit/config.toml   # Dark theme config
├── modules/
│   ├── data_profiler.py     # Statistical profiling
│   ├── llm_engine.py        # Google Gemini integration
│   ├── visualizer.py        # Plotly charts
│   ├── outlier_detector.py  # IQR + Z-score detection
│   ├── sql_query.py         # pandasql interface
│   └── pdf_exporter.py      # PDF report generation
└── utils/
    └── helpers.py           # Utilities + CSS
```

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| UI | Streamlit |
| LLM | Google Gemini (3.8 Flash / 4 Hydrogen) |
| Data | Pandas, NumPy, SciPy |
| Visualization | Plotly, Seaborn |
| ML / Stats | Scikit-learn |
| SQL | pandasql |
| PDF Export | FPDF2, kaleido |
| Language | Python 3.11+ |

---

## Requirements

- Python 3.11+
- 8 GB RAM minimum
- Internet connection (for Gemini API)
- No GPU required

---

## Privacy

Profiling runs on the Streamlit host. AI Insights and Ask AI send the dataset profile, including frequent values and up to three sample rows, to Google. Ask AI includes the chat history. Avoid sensitive data.

In **AI settings**, select Gemini 3.8 Flash (default) or Gemini 4 Hydrogen. Chat uses low thinking for responsiveness and reports use medium thinking. Validation makes one short request with the selected model. Both models have [free-tier pricing](https://aistudio.google.com/docs/pricing), subject to project limits. Billing-enabled projects can incur charges.

---

## Academic Context

Developed as a B.Tech final-year project — *Department of Computer Science & Engineering (AI), Gurugram University, Jan–May 2026.*

---

<div align="center">
Built with ❤️ using Streamlit + Google Gemini + Plotly
</div>
