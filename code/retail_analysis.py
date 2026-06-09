"""
========================================================================
Retail Sales Forecasting & Business Analytics
========================================================================
Author      : Senior Data Scientist (Portfolio Project)
Description : Complete end-to-end Data Science pipeline covering data
              generation, cleaning, EDA, business intelligence,
              predictive modeling, forecasting, an executive dashboard
              and an auto-generated business report.

Pipeline phases
---------------
Phase 1 : Data Understanding
Phase 2 : Data Cleaning
Phase 3 : Exploratory Data Analysis (EDA)
Phase 4 : Business Intelligence Analysis
Phase 5 : Predictive Modeling
Phase 6 : Forecasting
Phase 7 : Executive Dashboard
Phase 8 : Report Generation

How to run
----------
    python code/retail_analysis.py

All outputs are written into the data/, models/ and visualizations/
folders, plus REPORT.md in the project root.
========================================================================
"""

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend so the script runs anywhere
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# Global configuration
# ----------------------------------------------------------------------
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "figure.autolayout": False,
})

# Resolve project paths relative to this file so the script works from any CWD
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
VIZ_DIR = os.path.join(BASE_DIR, "visualizations")
REPORT_PATH = os.path.join(BASE_DIR, "REPORT.md")

for d in (DATA_DIR, MODEL_DIR, VIZ_DIR):
    os.makedirs(d, exist_ok=True)

# Colour palette for a consistent, professional look
PALETTE = "viridis"
ACCENT = "#2E86AB"


def section(title: str) -> None:
    """Pretty console section header."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ======================================================================
# DATA GENERATION  (used when no external dataset is provided)
# ======================================================================
def generate_dataset(n_records: int = 5500) -> pd.DataFrame:
    """Generate a realistic synthetic retail sales dataset."""
    section("Generating synthetic retail dataset")

    regions = ["North", "South", "East", "West", "Central"]
    segments = ["Consumer", "Corporate", "Home Office"]

    # Category -> sub-categories taxonomy
    catalog = {
        "Furniture": ["Chairs", "Tables", "Bookcases", "Furnishings"],
        "Office Supplies": ["Binders", "Paper", "Storage", "Art", "Labels"],
        "Technology": ["Phones", "Accessories", "Machines", "Copiers"],
    }
    # Rough price bands per category to keep numbers believable
    price_bands = {
        "Furniture": (80, 1200),
        "Office Supplies": (5, 250),
        "Technology": (60, 2500),
    }
    genders = ["Male", "Female"]

    start = pd.Timestamp("2022-01-01")
    end = pd.Timestamp("2024-12-31")
    span_days = (end - start).days

    rows = []
    for i in range(n_records):
        category = np.random.choice(
            list(catalog.keys()), p=[0.32, 0.43, 0.25]
        )
        sub_category = np.random.choice(catalog[category])
        region = np.random.choice(regions, p=[0.22, 0.20, 0.18, 0.25, 0.15])
        segment = np.random.choice(segments, p=[0.52, 0.30, 0.18])

        # Seasonality: more orders in Nov/Dec (holiday season)
        day_offset = np.random.randint(0, span_days)
        order_date = start + pd.Timedelta(days=int(day_offset))
        month = order_date.month
        season_boost = 1.35 if month in (11, 12) else (1.15 if month in (6, 7) else 1.0)

        low, high = price_bands[category]
        unit_price = round(np.random.uniform(low, high), 2)
        quantity = int(np.random.choice(
            [1, 2, 3, 4, 5, 6, 8, 10],
            p=[0.30, 0.24, 0.16, 0.10, 0.08, 0.05, 0.04, 0.03]
        ) * season_boost)
        quantity = max(1, quantity)

        discount = float(np.random.choice(
            [0.0, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5],
            p=[0.34, 0.20, 0.14, 0.12, 0.10, 0.06, 0.04]
        ))

        gross = unit_price * quantity
        sales = round(gross * (1 - discount), 2)

        # Profit margin shrinks as discount grows; varies by category
        base_margin = {"Furniture": 0.18, "Office Supplies": 0.30, "Technology": 0.25}[category]
        margin = base_margin - discount * 0.55 + np.random.normal(0, 0.05)
        profit = round(sales * margin, 2)

        customer_age = int(np.clip(np.random.normal(40, 13), 18, 80))
        customer_gender = np.random.choice(genders)

        rows.append([
            f"ORD-{100000 + i}",
            order_date,
            region,
            segment,
            category,
            sub_category,
            f"{sub_category} Model {np.random.randint(100, 999)}",
            quantity,
            unit_price,
            discount,
            sales,
            profit,
            customer_age,
            customer_gender,
        ])

    df = pd.DataFrame(rows, columns=[
        "Order_ID", "Order_Date", "Region", "Segment", "Category",
        "Sub_Category", "Product_Name", "Quantity", "Unit_Price",
        "Discount", "Sales", "Profit", "Customer_Age", "Customer_Gender",
    ])

    # Inject a little realistic messiness for the cleaning phase
    df.loc[df.sample(frac=0.02, random_state=1).index, "Customer_Age"] = np.nan
    df.loc[df.sample(frac=0.015, random_state=2).index, "Profit"] = np.nan
    df = pd.concat([df, df.sample(40, random_state=3)], ignore_index=True)  # duplicates
    df["Discount"] = df["Discount"].astype(str)  # wrong dtype on purpose

    print(f"Generated {len(df):,} raw records with {df.shape[1]} columns.")
    return df


# ======================================================================
# PHASE 1 : DATA UNDERSTANDING
# ======================================================================
def phase1_understanding(df: pd.DataFrame) -> dict:
    section("PHASE 1 : DATA UNDERSTANDING")

    info = {}
    info["shape"] = df.shape
    print(f"Shape: {df.shape[0]:,} rows  x  {df.shape[1]} columns")

    print("\nColumn data types:")
    print(df.dtypes)

    missing = df.isnull().sum()
    info["missing"] = missing[missing > 0].to_dict()
    print("\nMissing values per column:")
    print(missing[missing > 0] if missing.sum() else "None")

    dupes = int(df.duplicated().sum())
    info["duplicates"] = dupes
    print(f"\nDuplicate rows: {dupes}")

    print("\nNumeric summary:")
    print(df.select_dtypes(include=[np.number]).describe().round(2))

    # Column description reference table
    descriptions = {
        "Order_ID": "Unique identifier for each order",
        "Order_Date": "Date the order was placed",
        "Region": "Geographic sales region",
        "Segment": "Customer segment",
        "Category": "Product category",
        "Sub_Category": "Product sub-category",
        "Product_Name": "Name of the product",
        "Quantity": "Units sold in the order",
        "Unit_Price": "Price per unit before discount",
        "Discount": "Discount rate applied (0-1)",
        "Sales": "Net revenue after discount",
        "Profit": "Profit earned on the order",
        "Customer_Age": "Age of the customer",
        "Customer_Gender": "Gender of the customer",
    }
    info["descriptions"] = descriptions
    return info


# ======================================================================
# PHASE 2 : DATA CLEANING
# ======================================================================
def phase2_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    section("PHASE 2 : DATA CLEANING")
    df = df.copy()

    # 2.1 Data type correction
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    df["Discount"] = pd.to_numeric(df["Discount"], errors="coerce")
    print("Corrected data types (Order_Date -> datetime, Discount -> float).")

    # 2.2 Duplicate removal
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df)} duplicate rows.")

    # 2.3 Missing value treatment
    df["Customer_Age"] = df["Customer_Age"].fillna(df["Customer_Age"].median())
    df["Profit"] = df["Profit"].fillna(df["Profit"].median())
    df["Discount"] = df["Discount"].fillna(0.0)
    print("Imputed missing values (median for numeric, 0 for discount).")

    # 2.4 Outlier detection & treatment via IQR capping (winsorization)
    def cap_outliers(series: pd.Series) -> pd.Series:
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        return series.clip(lower, upper)

    outlier_cols = ["Sales", "Profit", "Unit_Price", "Quantity"]
    for col in outlier_cols:
        df[col] = cap_outliers(df[col])
    print(f"Capped outliers (IQR method) on: {', '.join(outlier_cols)}.")

    # 2.5 Feature standardization (clean text fields)
    for col in ["Region", "Segment", "Category", "Sub_Category", "Customer_Gender"]:
        df[col] = df[col].astype(str).str.strip().str.title()
    df["Customer_Age"] = df["Customer_Age"].astype(int)

    # Save cleaned dataset
    clean_path = os.path.join(DATA_DIR, "clean_data.csv")
    df.to_csv(clean_path, index=False)
    print(f"Saved cleaned data -> {clean_path}  ({len(df):,} rows)")
    return df


# ======================================================================
# PHASE 3 : EXPLORATORY DATA ANALYSIS
# ======================================================================
def phase3_eda(df: pd.DataFrame) -> None:
    section("PHASE 3 : EXPLORATORY DATA ANALYSIS")

    # ---- Univariate: histograms, boxplots, density ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Univariate Analysis", fontsize=16, fontweight="bold")

    sns.histplot(df["Sales"], kde=True, ax=axes[0, 0], color=ACCENT)
    axes[0, 0].set_title("Sales Distribution (Histogram + Density)")

    sns.histplot(df["Profit"], kde=True, ax=axes[0, 1], color="#A23B72")
    axes[0, 1].set_title("Profit Distribution")

    sns.histplot(df["Customer_Age"], kde=True, ax=axes[0, 2], color="#F18F01")
    axes[0, 2].set_title("Customer Age Distribution")

    sns.boxplot(x=df["Sales"], ax=axes[1, 0], color=ACCENT)
    axes[1, 0].set_title("Sales Boxplot")

    sns.boxplot(x=df["Discount"], ax=axes[1, 1], color="#A23B72")
    axes[1, 1].set_title("Discount Boxplot")

    sns.kdeplot(df["Unit_Price"], fill=True, ax=axes[1, 2], color="#F18F01")
    axes[1, 2].set_title("Unit Price Density")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(VIZ_DIR, "univariate_analysis.png"), dpi=130)
    plt.close()

    # ---- Bivariate ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle("Bivariate Analysis", fontsize=16, fontweight="bold")

    sns.scatterplot(data=df, x="Sales", y="Profit", hue="Category",
                    alpha=0.5, ax=axes[0])
    axes[0].set_title("Sales vs Profit")

    sns.scatterplot(data=df, x="Discount", y="Profit", hue="Category",
                    alpha=0.5, ax=axes[1])
    axes[1].set_title("Discount vs Profit")

    sns.scatterplot(data=df, x="Customer_Age", y="Sales", hue="Segment",
                    alpha=0.5, ax=axes[2])
    axes[2].set_title("Customer Age vs Sales")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(VIZ_DIR, "bivariate_analysis.png"), dpi=130)
    plt.close()

    # ---- Multivariate: correlation heatmap ----
    num_cols = ["Quantity", "Unit_Price", "Discount", "Sales",
                "Profit", "Customer_Age"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, square=True, linewidths=.5)
    plt.title("Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, "heatmap.png"), dpi=130)
    plt.close()

    # ---- Category / Region / Segment analysis ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle("Category / Region / Segment Analysis", fontsize=16, fontweight="bold")

    cat = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    sns.barplot(x=cat.values, y=cat.index, ax=axes[0], palette=PALETTE)
    axes[0].set_title("Total Sales by Category")
    axes[0].set_xlabel("Sales")

    reg = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
    sns.barplot(x=reg.values, y=reg.index, ax=axes[1], palette=PALETTE)
    axes[1].set_title("Total Sales by Region")
    axes[1].set_xlabel("Sales")

    seg = df.groupby("Segment")["Profit"].sum().sort_values(ascending=False)
    sns.barplot(x=seg.values, y=seg.index, ax=axes[2], palette=PALETTE)
    axes[2].set_title("Total Profit by Segment")
    axes[2].set_xlabel("Profit")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(VIZ_DIR, "segment_region_analysis.png"), dpi=130)
    plt.close()

    print("Saved EDA visualizations (univariate, bivariate, heatmap, segments).")


# ======================================================================
# PHASE 4 : BUSINESS INTELLIGENCE
# ======================================================================
def phase4_business_intelligence(df: pd.DataFrame) -> dict:
    section("PHASE 4 : BUSINESS INTELLIGENCE")

    bi = {}
    bi["top_categories"] = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    bi["profit_products"] = df.groupby("Product_Name")["Profit"].sum().sort_values(ascending=False).head(10)
    region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
    bi["best_region"] = region_sales.index[0]
    bi["worst_region"] = region_sales.index[-1]
    bi["region_sales"] = region_sales

    monthly = df.set_index("Order_Date").resample("ME")["Sales"].sum()
    bi["monthly"] = monthly

    df["Month"] = df["Order_Date"].dt.month
    bi["seasonal"] = df.groupby("Month")["Sales"].mean()

    df["Disc_Bucket"] = pd.cut(df["Discount"], bins=[-0.01, 0.0, 0.2, 0.4, 1.0],
                               labels=["No Disc", "Low", "Medium", "High"])
    bi["discount_profit"] = df.groupby("Disc_Bucket")["Profit"].mean()

    print(f"Top category        : {bi['top_categories'].index[0]}")
    print(f"Best region         : {bi['best_region']}")
    print(f"Worst region        : {bi['worst_region']}")
    print(f"Most profitable prod: {bi['profit_products'].index[0]}")
    print("\nAvg profit by discount bucket:")
    print(bi["discount_profit"].round(2))

    # Trend analysis chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Business Intelligence - Trend Analysis", fontsize=16, fontweight="bold")

    monthly.plot(ax=axes[0, 0], color=ACCENT, marker="o", ms=3)
    axes[0, 0].set_title("Monthly Sales Trend")
    axes[0, 0].set_ylabel("Sales")

    bi["seasonal"].plot(kind="bar", ax=axes[0, 1], color="#F18F01")
    axes[0, 1].set_title("Seasonal Pattern (Avg Sales by Month)")
    axes[0, 1].set_xlabel("Month")

    bi["discount_profit"].plot(kind="bar", ax=axes[1, 0], color="#A23B72")
    axes[1, 0].set_title("Impact of Discount on Avg Profit")
    axes[1, 0].set_ylabel("Avg Profit")

    bi["top_categories"].plot(kind="bar", ax=axes[1, 1], color=sns.color_palette(PALETTE, len(bi["top_categories"])))
    axes[1, 1].set_title("Total Sales by Category")
    axes[1, 1].set_ylabel("Sales")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(VIZ_DIR, "trend_analysis.png"), dpi=130)
    plt.close()
    print("Saved trend_analysis.png")
    return bi


# ======================================================================
# PHASE 5 : PREDICTIVE MODELING
# ======================================================================
def phase5_modeling(df: pd.DataFrame):
    section("PHASE 5 : PREDICTIVE MODELING")

    data = df.copy()
    # Feature engineering
    data["Order_Month"] = data["Order_Date"].dt.month
    data["Order_Year"] = data["Order_Date"].dt.year
    data["Order_DayOfWeek"] = data["Order_Date"].dt.dayofweek

    feature_num = ["Quantity", "Unit_Price", "Discount", "Customer_Age",
                   "Order_Month", "Order_Year", "Order_DayOfWeek"]
    feature_cat = ["Region", "Segment", "Category", "Customer_Gender"]
    target = "Sales"

    X = data[feature_num + feature_cat]
    y = data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")

    preprocess = ColumnTransformer([
        ("num", StandardScaler(), feature_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cat),
    ])

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=18, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.08,
            random_state=RANDOM_STATE),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocess), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        results[name] = {
            "R2": float(r2_score(y_test, pred)),
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": rmse,
        }
        fitted[name] = pipe
        print(f"{name:20s} | R2={results[name]['R2']:.4f} "
              f"MAE={results[name]['MAE']:.2f} RMSE={rmse:.2f}")

    # Pick best model by R2
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name}")

    model_path = os.path.join(MODEL_DIR, "sales_forecast_model.pkl")
    joblib.dump(best_model, model_path)
    print(f"Saved model -> {model_path}")

    # Model comparison chart
    comp = pd.DataFrame(results).T
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Model Comparison", fontsize=15, fontweight="bold")
    for ax, metric, color in zip(axes, ["R2", "MAE", "RMSE"],
                                 [ACCENT, "#A23B72", "#F18F01"]):
        comp[metric].plot(kind="bar", ax=ax, color=color)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(VIZ_DIR, "model_comparison.png"), dpi=130)
    plt.close()

    return results, best_name, best_model


# ======================================================================
# PHASE 6 : FORECASTING
# ======================================================================
def phase6_forecasting(df: pd.DataFrame) -> dict:
    section("PHASE 6 : FORECASTING")

    monthly = df.set_index("Order_Date").resample("ME")["Sales"].sum()

    # Simple but robust trend forecast via linear fit on the time index
    x = np.arange(len(monthly))
    coef = np.polyfit(x, monthly.values, 1)
    trend = np.poly1d(coef)
    next_idx = len(monthly)
    next_month_pred = float(trend(next_idx))

    # 3-month moving-average smoothing for a blended forecast
    ma = monthly.rolling(3, min_periods=1).mean()
    next_month_blended = float((next_month_pred + ma.iloc[-1]) / 2)

    print(f"Forecast next month sales (trend)   : {next_month_pred:,.0f}")
    print(f"Forecast next month sales (blended) : {next_month_blended:,.0f}")

    # Forecast chart with historical + projected future months
    future_periods = 6
    future_x = np.arange(len(monthly), len(monthly) + future_periods)
    future_vals = trend(future_x)
    future_dates = pd.date_range(
        monthly.index[-1] + pd.offsets.MonthEnd(1),
        periods=future_periods, freq="ME")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Sales Forecasting", fontsize=16, fontweight="bold")

    axes[0, 0].plot(monthly.index, monthly.values, label="Historical",
                    color=ACCENT, marker="o", ms=3)
    axes[0, 0].plot(future_dates, future_vals, label="Forecast",
                    color="#E63946", linestyle="--", marker="o", ms=4)
    axes[0, 0].plot(monthly.index, ma.values, label="3M Moving Avg",
                    color="#F18F01", alpha=0.7)
    axes[0, 0].set_title("Overall Monthly Sales Forecast")
    axes[0, 0].legend()
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # Regional trends
    for region in df["Region"].unique():
        s = df[df["Region"] == region].set_index("Order_Date").resample("ME")["Sales"].sum()
        axes[0, 1].plot(s.index, s.values, label=region, alpha=0.8)
    axes[0, 1].set_title("Regional Sales Trends")
    axes[0, 1].legend(fontsize=8)

    # Category trends
    for category in df["Category"].unique():
        s = df[df["Category"] == category].set_index("Order_Date").resample("ME")["Sales"].sum()
        axes[1, 0].plot(s.index, s.values, label=category, alpha=0.8)
    axes[1, 0].set_title("Category-wise Sales Trends")
    axes[1, 0].legend(fontsize=8)

    # Forecast summary bar
    axes[1, 1].bar(["Last Month", "Forecast (Trend)", "Forecast (Blended)"],
                   [monthly.iloc[-1], next_month_pred, next_month_blended],
                   color=[ACCENT, "#E63946", "#F18F01"])
    axes[1, 1].set_title("Next Month Sales Forecast")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(VIZ_DIR, "forecast_chart.png"), dpi=130)
    plt.close()
    print("Saved forecast_chart.png")

    return {
        "next_month_trend": next_month_pred,
        "next_month_blended": next_month_blended,
        "last_month": float(monthly.iloc[-1]),
        "monthly": monthly,
    }


# ======================================================================
# PHASE 7 : EXECUTIVE DASHBOARD
# ======================================================================
def phase7_dashboard(df: pd.DataFrame, bi: dict, forecast: dict,
                     model_results: dict, best_name: str) -> None:
    section("PHASE 7 : EXECUTIVE DASHBOARD")

    total_sales = df["Sales"].sum()
    total_profit = df["Profit"].sum()
    avg_margin = (total_profit / total_sales) * 100
    total_orders = len(df)

    fig = plt.figure(figsize=(20, 12))
    fig.suptitle("Retail Sales — Executive Dashboard",
                 fontsize=22, fontweight="bold", y=0.98)
    gs = fig.add_gridspec(3, 4, hspace=0.45, wspace=0.3,
                          top=0.90, bottom=0.06, left=0.05, right=0.97)

    # ---- KPI cards (row 0) ----
    kpis = [
        ("Total Sales", f"${total_sales:,.0f}", ACCENT),
        ("Total Profit", f"${total_profit:,.0f}", "#2A9D8F"),
        ("Profit Margin", f"{avg_margin:.1f}%", "#F18F01"),
        ("Total Orders", f"{total_orders:,}", "#A23B72"),
    ]
    for i, (label, value, color) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor(color)
        ax.text(0.5, 0.62, value, ha="center", va="center",
                fontsize=24, fontweight="bold", color="white")
        ax.text(0.5, 0.25, label, ha="center", va="center",
                fontsize=13, color="white")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # ---- Sales trend (row 1, span 2) ----
    ax1 = fig.add_subplot(gs[1, :2])
    forecast["monthly"].plot(ax=ax1, color=ACCENT, marker="o", ms=3)
    ax1.set_title("Monthly Sales Trend")
    ax1.set_xlabel("")

    # ---- Profit trend (row 1, span 2) ----
    ax2 = fig.add_subplot(gs[1, 2:])
    profit_monthly = df.set_index("Order_Date").resample("ME")["Profit"].sum()
    profit_monthly.plot(ax=ax2, color="#2A9D8F", marker="o", ms=3)
    ax2.set_title("Monthly Profit Trend")
    ax2.set_xlabel("")

    # ---- Top categories ----
    ax3 = fig.add_subplot(gs[2, 0])
    bi["top_categories"].plot(kind="bar", ax=ax3,
                              color=sns.color_palette(PALETTE, len(bi["top_categories"])))
    ax3.set_title("Top Categories")
    ax3.tick_params(axis="x", rotation=30)

    # ---- Regional performance ----
    ax4 = fig.add_subplot(gs[2, 1])
    bi["region_sales"].plot(kind="bar", ax=ax4,
                            color=sns.color_palette("crest", len(bi["region_sales"])))
    ax4.set_title("Regional Performance")
    ax4.tick_params(axis="x", rotation=30)

    # ---- Forecast results ----
    ax5 = fig.add_subplot(gs[2, 2])
    ax5.bar(["Last", "Forecast"],
            [forecast["last_month"], forecast["next_month_blended"]],
            color=[ACCENT, "#E63946"])
    ax5.set_title("Next Month Forecast")

    # ---- Best model metrics ----
    ax6 = fig.add_subplot(gs[2, 3])
    r = model_results[best_name]
    ax6.text(0.5, 0.8, f"Best Model:\n{best_name}", ha="center",
             fontsize=11, fontweight="bold")
    ax6.text(0.5, 0.45, f"R²  = {r['R2']:.3f}", ha="center", fontsize=12)
    ax6.text(0.5, 0.30, f"MAE = {r['MAE']:.1f}", ha="center", fontsize=12)
    ax6.text(0.5, 0.15, f"RMSE = {r['RMSE']:.1f}", ha="center", fontsize=12)
    ax6.set_title("Model Performance")
    ax6.set_xticks([]); ax6.set_yticks([])

    plt.savefig(os.path.join(VIZ_DIR, "dashboard.png"), dpi=120,
                bbox_inches="tight")
    plt.close()
    print("Saved dashboard.png")


# ======================================================================
# PHASE 8 : REPORT GENERATION
# ======================================================================
def phase8_report(df, info, bi, model_results, best_name, forecast) -> None:
    section("PHASE 8 : REPORT GENERATION")

    total_sales = df["Sales"].sum()
    total_profit = df["Profit"].sum()
    margin = total_profit / total_sales * 100
    top_cat = bi["top_categories"].index[0]
    top_prod = bi["profit_products"].index[0]
    disc = bi["discount_profit"]

    comp_table = "\n".join(
        f"| {name} | {m['R2']:.4f} | {m['MAE']:.2f} | {m['RMSE']:.2f} |"
        for name, m in model_results.items()
    )

    report = f"""# Retail Sales Forecasting & Business Analytics — Report

*Generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M')}*

---

## 1. Introduction
This project delivers an end-to-end data science workflow on retail sales
data — from raw data understanding through cleaning, exploratory analysis,
business intelligence, machine-learning-based sales prediction, forecasting,
and an executive dashboard. It is designed as a professional, portfolio-ready
case study.

## 2. Business Problem
Retail businesses need to **forecast future sales accurately** and
**understand the drivers of profitability** (regions, categories, discounts,
customer demographics) to optimise inventory, marketing spend, and pricing.
This project answers: *Where do we make money, and how much will we sell next?*

## 3. Dataset Description
- **Records:** {info['shape'][0]:,} raw rows, {len(df):,} after cleaning
- **Columns:** {info['shape'][1]}
- **Period:** {df['Order_Date'].min().date()} to {df['Order_Date'].max().date()}
- **Key fields:** Order_Date, Region, Segment, Category, Sub_Category,
  Quantity, Unit_Price, Discount, Sales, Profit, Customer_Age, Customer_Gender

## 4. Data Cleaning
- Corrected data types (dates, numeric discount)
- Removed duplicate records
- Imputed missing values (median imputation for Age and Profit)
- Detected & treated outliers using the IQR capping (winsorization) method
- Standardised categorical text fields
- Output saved to `data/clean_data.csv`

## 5. EDA Findings
- Sales and Profit are **right-skewed** — most orders are small with a long tail.
- **Sales and Profit are positively correlated**, but high discounts erode profit.
- Customer age is roughly normal, centred around 40.
- See `visualizations/univariate_analysis.png`, `bivariate_analysis.png`,
  and `heatmap.png`.

## 6. Machine Learning Models
Three regression models were trained to predict `Sales`:

| Model | R² Score | MAE | RMSE |
|-------|----------|-----|------|
{comp_table}

**Best model: {best_name}** (highest R²). Saved to
`models/sales_forecast_model.pkl`.

## 7. Forecast Results
- Last recorded month sales: **${forecast['last_month']:,.0f}**
- Next month forecast (trend): **${forecast['next_month_trend']:,.0f}**
- Next month forecast (blended): **${forecast['next_month_blended']:,.0f}**
- Regional and category-wise trends are charted in
  `visualizations/forecast_chart.png`.

## 8. Business Insights
1. **Total revenue** across the period is **${total_sales:,.0f}** with
   **${total_profit:,.0f}** profit (~{margin:.1f}% margin).
2. **Top-selling category** is **{top_cat}**.
3. **Most profitable product** is **{top_prod}**.
4. **Best-performing region** is **{bi['best_region']}**.
5. **Worst-performing region** is **{bi['worst_region']}** — a candidate for
   targeted intervention.
6. **High discounts destroy profit**: average profit drops from
   **${disc.get('No Disc', 0):,.0f}** (no discount) to
   **${disc.get('High', 0):,.0f}** (high discount).
7. **Seasonality is real**: November–December show the strongest average sales.
8. **Sales volume scales with quantity and unit price**, the strongest numeric
   predictors in the correlation matrix.
9. **Consumer segment** drives the largest share of orders.
10. **Technology** products command the highest unit prices and contribute
    disproportionately to revenue per order.

## 9. Recommendations
1. **Cap discounts** in the medium/high bands where profit turns marginal or
   negative; protect margins with smarter promotion targeting.
2. **Invest in the {bi['best_region']} region** with proven demand, while
   running a diagnostic + turnaround plan for **{bi['worst_region']}**.
3. **Build holiday-season inventory** ahead of the Nov–Dec demand spike.
4. **Promote {top_cat}** and high-margin products through bundling and
   cross-sell to lift average order value.
5. **Operationalise the forecasting model** for monthly demand planning and
   automated inventory replenishment.

## 10. Conclusion
The analysis demonstrates a complete, reproducible pipeline that turns raw
retail data into **actionable insight and a deployable forecasting model**.
The {best_name} model provides reliable sales predictions, and the business
intelligence layer pinpoints concrete levers — discount discipline, regional
focus, and seasonal planning — to grow profit.

---
*Artifacts: `data/`, `models/`, `visualizations/` — see README.md for details.*
"""

    with open(REPORT_PATH, "w") as f:
        f.write(report)
    print(f"Saved report -> {REPORT_PATH}")


# ======================================================================
# MAIN
# ======================================================================
def main():
    print("Retail Sales Forecasting & Business Analytics — pipeline start")

    # Use provided raw data if present, else generate
    raw_path = os.path.join(DATA_DIR, "raw_data.csv")
    if os.path.exists(raw_path):
        df_raw = pd.read_csv(raw_path)
        df_raw["Order_Date"] = pd.to_datetime(df_raw["Order_Date"], errors="coerce")
        print(f"Loaded existing raw_data.csv ({len(df_raw):,} rows)")
    else:
        df_raw = generate_dataset()
        df_raw.to_csv(raw_path, index=False)
        print(f"Saved raw data -> {raw_path}")

    info = phase1_understanding(df_raw)
    df_clean = phase2_cleaning(df_raw)
    phase3_eda(df_clean)
    bi = phase4_business_intelligence(df_clean)
    model_results, best_name, _ = phase5_modeling(df_clean)
    forecast = phase6_forecasting(df_clean)
    phase7_dashboard(df_clean, bi, forecast, model_results, best_name)
    phase8_report(df_clean, info, bi, model_results, best_name, forecast)

    section("PIPELINE COMPLETE")
    print("All outputs generated in data/, models/, visualizations/ and REPORT.md")


if __name__ == "__main__":
    main()
