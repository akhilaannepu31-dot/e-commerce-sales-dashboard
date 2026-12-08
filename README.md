# E-commerce Sales Analytics Dashboard

An interactive, production-ready **E-commerce Sales Analytics & Forecasting Dashboard** built with **Python, Pandas, NumPy, Plotly, Streamlit, and Scikit-learn**. Designed to uncover revenue trends, product profitability, customer RFM segments, global geographical performance, and future sales projections.

> **Demo Data Notice:** The included [`dataset.csv`](dataset.csv) is **synthetically generated** for demonstration purposes. Upload your own CSV dataset directly from the sidebar at any time to analyze real business transactions.

---

## Key Features

- **Executive KPIs:** Total Sales Revenue, Total Orders, Total Products Sold, Average Order Value (AOV), Total Customers, Total Profit, Profit Margin %, and Month-over-Month Growth.
- **Sales Analysis:** Monthly revenue & profit trends, Month-over-Month (MoM) growth rates, daily sales with 7-day rolling averages, multi-year seasonal comparisons with YoY growth, and category revenue breakdowns.
- **Product Analysis:** Top 10 best-selling products (by Revenue or Units Sold), Bottom 10 least-selling products, Top 10 most profitable products, and Category Revenue vs. Margin % performance.
- **Customer & RFM Analysis:** New vs. Returning customer trends, Top 10 customers by revenue, order frequency & day-of-week purchase patterns, and **RFM (Recency, Frequency, Monetary) customer segmentation** (`Champions`, `Loyal Customers`, `Potential Loyalists`, `At Risk`, `Hibernating`, etc.) with CSV export.
- **Geographical Analysis:** Interactive global choropleth map, regional revenue distribution, top countries, and top 15 cities.
- **Sales Prediction (Scikit-learn):** Compare and forecast future monthly sales using:
  - *Gradient Boosting (Hybrid Trend + Trees)*
  - *Ridge Regression (Trend + Seasonality)*
  - *Random Forest Regressor*
  Includes chronological holdout evaluation (`MAE`, `RMSE`, `MAPE`, `R²`), prediction confidence bands, and downloadable forecasts.
- **Interactive Controls & UX:** Date range filter, Category & Region filters, free-text search across orders/products/customers/cities, Light & Dark mode toggle, CSV upload with schema validation & automatic duplicate/missing-value cleaning, and CSV export of filtered data.

---

## Project Structure

```text
.
├── app.py                   # Streamlit UI, sidebar navigation, theme system, and Plotly charts
├── data.py                  # CSV loading, schema validation, cleaning pipeline, and synthetic data generator
├── analysis.py              # KPI calculations, sales/product/geo aggregations, RFM segmentation, insights
├── prediction.py            # Scikit-learn forecasting models, holdout evaluation, and confidence intervals
├── dataset.csv              # Synthetic multi-year demonstration e-commerce dataset
├── requirements.txt         # Python package dependencies
├── .streamlit/config.toml   # Streamlit server & runtime configuration
├── .gitignore               # Standard Python/venv/IDE exclusions
└── README.md                # Setup, usage, and Streamlit Cloud deployment guide
```

---

## Expected CSV Schema (for Custom Uploads)

Uploaded CSV files are automatically validated, deduplicated, and cleaned. Column names are matched case-insensitively (e.g., `order_date` -> `Order Date`), and `Region` is automatically derived from `Country` if omitted.

Required columns:
- `Order ID`
- `Order Date`
- `Customer ID`
- `Product Name`
- `Category`
- `Quantity`
- `Unit Price`
- `Sales`
- `Profit`
- `City`
- `Country`

---

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/ecommerce-sales-analytics-dashboard.git
   cd ecommerce-sales-analytics-dashboard
   ```

2. **Create and activate a virtual environment**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```
   The dashboard opens automatically in your browser at `http://localhost:8501`.

---

## Deploy on Streamlit Community Cloud

1. **Push your project to GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Initial commit: E-commerce Sales Analytics Dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/ecommerce-sales-analytics-dashboard.git
   git push -u origin main
   ```
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **New app**, select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy** — Streamlit Cloud will automatically install dependencies from `requirements.txt` and launch the live app.

---

## Testing

Run the automated test suite covering data validation/cleaning, analytics/RFM calculations, Scikit-learn forecasting, and Streamlit app rendering:

```bash
pytest -v
```
