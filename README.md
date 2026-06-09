# Retail Sales Forecasting & Business Analytics

An end-to-end, portfolio-ready **Data Science** project that analyzes historical
retail sales data, uncovers business insights, builds machine-learning models to
predict sales, forecasts future demand, and produces an executive dashboard and
a full business report — all from a single Python script.

> Built to be **internship-ready, GitHub-ready, and recruiter-friendly.**

---

## Project Structure

```
real_world_retail_project/
├── code/
│   └── retail_analysis.py          # Complete end-to-end pipeline (all 8 phases)
├── data/
│   ├── raw_data.csv                # Generated raw dataset (5,500+ records)
│   └── clean_data.csv              # Cleaned dataset
├── models/
│   └── sales_forecast_model.pkl    # Best trained model (saved with joblib)
├── visualizations/
│   ├── dashboard.png               # Executive dashboard (KPIs + charts)
│   ├── forecast_chart.png          # Forecasts: overall / regional / category
│   ├── heatmap.png                 # Correlation heatmap
│   ├── trend_analysis.png          # BI trends (monthly, seasonal, discount)
│   ├── univariate_analysis.png     # Histograms / boxplots / density
│   ├── bivariate_analysis.png      # Sales vs Profit, Discount vs Profit, Age vs Sales
│   ├── segment_region_analysis.png # Category / Region / Segment breakdowns
│   └── model_comparison.png        # R² / MAE / RMSE across models
├── REPORT.md                       # Auto-generated business report
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## What the Pipeline Does (8 Phases)

| Phase | Description |
|-------|-------------|
| **1. Data Understanding** | Shape, column descriptions, dtypes, missing values, duplicates, summaries |
| **2. Data Cleaning** | Type fixes, duplicate removal, missing-value imputation, IQR outlier capping, text standardization → `clean_data.csv` |
| **3. EDA** | Univariate (histograms/boxplots/density), bivariate, multivariate correlation heatmap, category/region/segment analysis |
| **4. Business Intelligence** | Top categories, most profitable products, best/worst regions, monthly & seasonal trends, discount-vs-profit impact |
| **5. Predictive Modeling** | Linear Regression, Random Forest, Gradient Boosting — trained, evaluated (R², MAE, RMSE) and compared |
| **6. Forecasting** | Next-month sales, regional trends, category trends → `forecast_chart.png` |
| **7. Dashboard** | Executive dashboard with KPI cards, sales/profit trends, top categories, regional performance, forecast, model metrics → `dashboard.png` |
| **8. Report** | Auto-generates `REPORT.md` with 10+ insights and 5 recommendations |

---

## Technologies

- **Python 3.9+**
- **Pandas** & **NumPy** — data wrangling
- **Matplotlib** & **Seaborn** — visualizations
- **Scikit-Learn** — machine learning
- **Joblib** — model persistence

---

## Installation (Detailed, Step by Step)

### 1. Check that Python is installed
Open a terminal (Command Prompt / PowerShell on Windows, Terminal on
Mac/Linux) and run:

```bash
python --version
```

You should see `Python 3.9` or higher. If not, download and install Python from
<https://www.python.org/downloads/> (during install on Windows, tick
**"Add Python to PATH"**).

### 2. Unzip the project
Extract `real_world_retail_project.zip` to a folder of your choice, then move
into it:

```bash
cd real_world_retail_project
```

### 3. (Recommended) Create a virtual environment
This keeps the project's libraries isolated from the rest of your system.

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install the required libraries
The easiest way — install everything from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Or install them manually:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

---

## How to Run

From the project root (`real_world_retail_project/`), run:

```bash
python code/retail_analysis.py
```

That's it. The script runs all 8 phases automatically and prints progress to the
console.

### What gets generated
After it finishes you will have:
- `data/raw_data.csv` and `data/clean_data.csv`
- `models/sales_forecast_model.pkl`
- All charts inside `visualizations/` (including `dashboard.png`)
- `REPORT.md` in the project root

> **Note:** The script generates a realistic synthetic dataset automatically the
> first time it runs. If you want to use your **own data**, place a CSV named
> `raw_data.csv` (with the same columns) inside the `data/` folder before running,
> and the script will use it instead.

---

## Using Your Own Dataset (Optional)

Your CSV must contain these columns:

```
Order_ID, Order_Date, Region, Segment, Category, Sub_Category,
Product_Name, Quantity, Unit_Price, Discount, Sales, Profit,
Customer_Age, Customer_Gender
```

Save it as `data/raw_data.csv` and re-run the script.

---

## Reusing the Trained Model

```python
import joblib
import pandas as pd

model = joblib.load("models/sales_forecast_model.pkl")

# Example single prediction (columns must match training features)
sample = pd.DataFrame([{
    "Quantity": 3, "Unit_Price": 250.0, "Discount": 0.1, "Customer_Age": 35,
    "Order_Month": 11, "Order_Year": 2025, "Order_DayOfWeek": 4,
    "Region": "West", "Segment": "Consumer",
    "Category": "Technology", "Customer_Gender": "Male",
}])
print("Predicted Sales:", model.predict(sample)[0])
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `python: command not found` | Use `python3` instead of `python` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again (with venv activated) |
| `pip: command not found` | Use `python -m pip install -r requirements.txt` |
| Charts look empty | Make sure the script finished without errors; re-run it |
| Permission denied writing files | Run from a folder you own / have write access to |

---

## License
Free to use for learning, portfolios, and interviews.
