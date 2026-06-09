# Retail Sales Forecasting & Business Analytics — Report

*Generated automatically on 2026-06-09 19:36*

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
- **Records:** 5,540 raw rows, 5,500 after cleaning
- **Columns:** 14
- **Period:** 2022-01-01 to 2024-12-30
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
| Linear Regression | 0.8311 | 407.45 | 548.08 |
| Random Forest | 0.9957 | 37.77 | 86.95 |
| Gradient Boosting | 0.9960 | 45.90 | 84.41 |

**Best model: Gradient Boosting** (highest R²). Saved to
`models/sales_forecast_model.pkl`.

## 7. Forecast Results
- Last recorded month sales: **$181,570**
- Next month forecast (trend): **$177,887**
- Next month forecast (blended): **$183,147**
- Regional and category-wise trends are charted in
  `visualizations/forecast_chart.png`.

## 8. Business Insights
1. **Total revenue** across the period is **$6,660,906** with
   **$932,824** profit (~14.0% margin).
2. **Top-selling category** is **Technology**.
3. **Most profitable product** is **Accessories Model 123**.
4. **Best-performing region** is **West**.
5. **Worst-performing region** is **Central** — a candidate for
   targeted intervention.
6. **High discounts destroy profit**: average profit drops from
   **$250** (no discount) to
   **$-35** (high discount).
7. **Seasonality is real**: November–December show the strongest average sales.
8. **Sales volume scales with quantity and unit price**, the strongest numeric
   predictors in the correlation matrix.
9. **Consumer segment** drives the largest share of orders.
10. **Technology** products command the highest unit prices and contribute
    disproportionately to revenue per order.

## 9. Recommendations
1. **Cap discounts** in the medium/high bands where profit turns marginal or
   negative; protect margins with smarter promotion targeting.
2. **Invest in the West region** with proven demand, while
   running a diagnostic + turnaround plan for **Central**.
3. **Build holiday-season inventory** ahead of the Nov–Dec demand spike.
4. **Promote Technology** and high-margin products through bundling and
   cross-sell to lift average order value.
5. **Operationalise the forecasting model** for monthly demand planning and
   automated inventory replenishment.

## 10. Conclusion
The analysis demonstrates a complete, reproducible pipeline that turns raw
retail data into **actionable insight and a deployable forecasting model**.
The Gradient Boosting model provides reliable sales predictions, and the business
intelligence layer pinpoints concrete levers — discount discipline, regional
focus, and seasonal planning — to grow profit.

---
*Artifacts: `data/`, `models/`, `visualizations/` — see README.md for details.*
