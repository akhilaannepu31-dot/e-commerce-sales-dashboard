"""Data loading, validation, cleaning, and synthetic e-commerce dataset generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "Order ID",
    "Order Date",
    "Customer ID",
    "Product Name",
    "Category",
    "Quantity",
    "Unit Price",
    "Sales",
    "Profit",
    "City",
    "Country",
]

COLUMN_ALIASES: dict[str, str] = {
    "order_id": "Order ID",
    "orderid": "Order ID",
    "order id": "Order ID",
    "order_date": "Order Date",
    "orderdate": "Order Date",
    "order date": "Order Date",
    "date": "Order Date",
    "customer_id": "Customer ID",
    "customerid": "Customer ID",
    "customer id": "Customer ID",
    "product_name": "Product Name",
    "productname": "Product Name",
    "product name": "Product Name",
    "product": "Product Name",
    "category": "Category",
    "product_category": "Category",
    "quantity": "Quantity",
    "qty": "Quantity",
    "unit_price": "Unit Price",
    "unitprice": "Unit Price",
    "unit price": "Unit Price",
    "price": "Unit Price",
    "sales": "Sales",
    "revenue": "Sales",
    "total_sales": "Sales",
    "amount": "Sales",
    "profit": "Profit",
    "net_profit": "Profit",
    "city": "City",
    "country": "Country",
    "region": "Region",
}

COUNTRY_TO_REGION: dict[str, str] = {
    "United States": "North America",
    "USA": "North America",
    "Canada": "North America",
    "Mexico": "North America",
    "United Kingdom": "Europe",
    "UK": "Europe",
    "Germany": "Europe",
    "France": "Europe",
    "Netherlands": "Europe",
    "Spain": "Europe",
    "Italy": "Europe",
    "Sweden": "Europe",
    "Australia": "Asia-Pacific",
    "Japan": "Asia-Pacific",
    "Singapore": "Asia-Pacific",
    "India": "Asia-Pacific",
    "South Korea": "Asia-Pacific",
    "Brazil": "Latin America",
    "Argentina": "Latin America",
    "Chile": "Latin America",
    "Colombia": "Latin America",
    "United Arab Emirates": "Middle East & Africa",
    "UAE": "Middle East & Africa",
    "Saudi Arabia": "Middle East & Africa",
    "South Africa": "Middle East & Africa",
}


class DatasetValidationError(ValueError):
    """Raised when an uploaded or loaded dataset fails schema or content validation."""


@dataclass
class DataQualityReport:
    """Summary of data cleaning and validation operations performed on a dataset."""

    source_name: str
    is_synthetic: bool
    raw_rows: int
    clean_rows: int
    duplicates_removed: int
    missing_values_handled: int
    invalid_rows_dropped: int
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    notes: list[str] = field(default_factory=list)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common column name variants to the canonical dashboard schema."""
    renamed: dict[str, str] = {}
    used_targets: set[str] = set()
    for col in df.columns:
        cleaned = str(col).strip()
        key = cleaned.lower().replace("-", "_")
        target = COLUMN_ALIASES.get(key, cleaned)
        if target not in used_targets:
            renamed[col] = target
            used_targets.add(target)
        else:
            renamed[col] = cleaned
    return df.rename(columns=renamed)


def clean_and_validate_data(
    raw_df: pd.DataFrame,
    source_name: str = "dataset.csv",
    is_synthetic: bool = False,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate required columns, handle missing values and duplicates, and enrich derived fields."""
    if raw_df is None or raw_df.empty:
        raise DatasetValidationError("The provided dataset is empty. Please upload a CSV with sales records.")

    df = _normalize_columns(raw_df.copy())

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            "Missing required columns: "
            + ", ".join(missing_cols)
            + ". Required columns are: "
            + ", ".join(REQUIRED_COLUMNS)
            + "."
        )

    raw_rows = len(df)
    notes: list[str] = []

    # Trim string columns
    text_cols = ["Order ID", "Customer ID", "Product Name", "Category", "City", "Country"]
    if "Region" in df.columns:
        text_cols.append("Region")
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip()

    # Drop exact duplicate rows
    dup_mask = df.duplicated(keep="first")
    duplicates_removed = int(dup_mask.sum())
    if duplicates_removed > 0:
        df = df.loc[~dup_mask].copy()
        notes.append(f"Removed {duplicates_removed:,} exact duplicate row(s).")

    # Parse Order Date
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    bad_dates = int(df["Order Date"].isna().sum())

    # Coerce numeric columns
    for num_col in ["Quantity", "Unit Price", "Sales", "Profit"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    missing_before = int(df[REQUIRED_COLUMNS].isna().sum().sum())

    # Recover Sales or Unit Price where possible
    can_calc_sales = df["Sales"].isna() & df["Quantity"].notna() & df["Unit Price"].notna()
    if can_calc_sales.any():
        df.loc[can_calc_sales, "Sales"] = df.loc[can_calc_sales, "Quantity"] * df.loc[can_calc_sales, "Unit Price"]

    can_calc_price = df["Unit Price"].isna() & df["Sales"].notna() & (df["Quantity"] > 0)
    if can_calc_price.any():
        df.loc[can_calc_price, "Unit Price"] = df.loc[can_calc_price, "Sales"] / df.loc[can_calc_price, "Quantity"]

    # Fill missing categorical attributes safely
    for cat_col, fallback in [
        ("Product Name", "Unknown Product"),
        ("Category", "Uncategorized"),
        ("City", "Unknown City"),
        ("Country", "Unknown Country"),
    ]:
        df[cat_col] = df[cat_col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA}).fillna(fallback)

    # Drop rows that still lack essential identifiers or date/sales
    essential_mask = (
        df["Order Date"].notna()
        & df["Order ID"].notna()
        & (df["Order ID"] != "")
        & df["Customer ID"].notna()
        & (df["Customer ID"] != "")
        & df["Sales"].notna()
        & (df["Sales"] > 0)
    )

    if df["Quantity"].isna().any():
        df["Quantity"] = df["Quantity"].fillna(1)
    essential_mask = essential_mask & (df["Quantity"] > 0)

    invalid_rows_dropped = int((~essential_mask).sum())
    df = df.loc[essential_mask].copy()

    if df.empty:
        raise DatasetValidationError(
            "No valid rows remained after cleaning. Ensure Order Date, Order ID, Customer ID, Quantity (>0), and Sales (>0) contain valid values."
        )

    if bad_dates > 0:
        notes.append(f"Dropped {bad_dates:,} row(s) with invalid or missing Order Date.")

    # Impute missing Unit Price or Profit using category/global medians
    if df["Unit Price"].isna().any():
        df["Unit Price"] = df["Sales"] / df["Quantity"]

    if df["Profit"].isna().any():
        cat_margin = (
            df.dropna(subset=["Profit"])
            .groupby("Category", observed=True)
            .apply(lambda g: (g["Profit"].sum() / g["Sales"].sum()) if g["Sales"].sum() > 0 else 0.2, include_groups=False)
        )
        global_margin = (df["Profit"].dropna().sum() / df.loc[df["Profit"].notna(), "Sales"].sum()) if df["Profit"].notna().any() else 0.22
        missing_profit_mask = df["Profit"].isna()
        mapped_margin = df.loc[missing_profit_mask, "Category"].map(cat_margin).fillna(global_margin)
        df.loc[missing_profit_mask, "Profit"] = (df.loc[missing_profit_mask, "Sales"] * mapped_margin).round(2)

    missing_after = int(df[REQUIRED_COLUMNS].isna().sum().sum())
    missing_values_handled = max(0, missing_before - missing_after)
    if missing_values_handled > 0:
        notes.append(f"Recovered or imputed {missing_values_handled:,} missing value(s).")

    # Derive Region when absent or incomplete
    if "Region" not in df.columns:
        df["Region"] = df["Country"].map(COUNTRY_TO_REGION).fillna("International")
        notes.append("Derived 'Region' column from Country mapping.")
    else:
        df["Region"] = (
            df["Region"]
            .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
            .fillna(df["Country"].map(COUNTRY_TO_REGION))
            .fillna("International")
        )

    # Standardize numeric types & derived columns
    df["Quantity"] = df["Quantity"].round().astype(int)
    df["Unit Price"] = df["Unit Price"].astype(float).round(2)
    df["Sales"] = df["Sales"].astype(float).round(2)
    df["Profit"] = df["Profit"].astype(float).round(2)
    df["Profit Margin (%)"] = np.where(df["Sales"] > 0, (df["Profit"] / df["Sales"]) * 100.0, 0.0).round(2)

    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Year-Month"] = df["Order Date"].dt.to_period("M").astype(str)
    df["Day of Week"] = df["Order Date"].dt.day_name()

    df = df.sort_values("Order Date").reset_index(drop=True)

    report = DataQualityReport(
        source_name=source_name,
        is_synthetic=is_synthetic,
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicates_removed=duplicates_removed,
        missing_values_handled=missing_values_handled,
        invalid_rows_dropped=invalid_rows_dropped,
        date_min=df["Order Date"].min(),
        date_max=df["Order Date"].max(),
        notes=notes,
    )
    return df, report


def generate_synthetic_dataset(seed: int = 42, num_orders: int = 2400) -> pd.DataFrame:
    """Generate a realistic multi-year synthetic e-commerce sales dataset for demonstration."""
    rng = np.random.default_rng(seed)

    # (Product Name, Category, Unit Price, Margin Range, Popularity Weight)
    catalog: list[tuple[str, str, float, tuple[float, float], float]] = [
        ("Noise-Cancelling Headphones", "Electronics", 249.99, (0.24, 0.34), 6.5),
        ("4K Ultra-Wide Monitor", "Electronics", 499.00, (0.18, 0.26), 4.0),
        ("Mechanical Wireless Keyboard", "Electronics", 129.50, (0.28, 0.38), 5.8),
        ("USB-C Smart Docking Hub", "Electronics", 79.99, (0.32, 0.42), 5.2),
        ("Smart Fitness Watch", "Electronics", 199.00, (0.22, 0.32), 6.0),
        ("Portable SSD 2TB", "Electronics", 159.00, (0.20, 0.29), 4.5),
        ("Webcam Pro 4K", "Electronics", 119.00, (0.26, 0.36), 1.3),
        ("Espresso Barista Machine", "Home & Kitchen", 379.00, (0.22, 0.31), 4.2),
        ("Air Fryer Digital XL", "Home & Kitchen", 139.99, (0.25, 0.35), 5.6),
        ("Robotic Vacuum Cleaner", "Home & Kitchen", 329.00, (0.20, 0.28), 3.7),
        ("Stainless Cookware Set", "Home & Kitchen", 189.50, (0.27, 0.36), 3.4),
        ("HEPA Air Purifier", "Home & Kitchen", 164.00, (0.24, 0.33), 3.9),
        ("Ceramic Pour-Over Kettle", "Home & Kitchen", 64.00, (0.34, 0.44), 1.1),
        ("Bamboo Spice Organizer", "Home & Kitchen", 34.50, (0.36, 0.46), 0.9),
        ("Merino Wool Blazer", "Fashion & Apparel", 215.00, (0.35, 0.48), 3.8),
        ("Running Sneakers Pro", "Fashion & Apparel", 134.00, (0.32, 0.44), 5.4),
        ("Waterproof Parka Jacket", "Fashion & Apparel", 178.00, (0.33, 0.43), 3.5),
        ("Polarized Aviator Sunglasses", "Fashion & Apparel", 89.00, (0.42, 0.55), 4.1),
        ("Leather Crossbody Tote", "Fashion & Apparel", 145.00, (0.38, 0.49), 3.2),
        ("Organic Cotton Hoodie", "Fashion & Apparel", 68.00, (0.35, 0.45), 4.4),
        ("Linen Travel Scarf", "Fashion & Apparel", 42.00, (0.40, 0.50), 0.8),
        ("Adjustable Dumbbell Set", "Sports & Outdoors", 269.00, (0.20, 0.29), 3.6),
        ("Ultralight Camping Tent", "Sports & Outdoors", 229.00, (0.24, 0.34), 2.9),
        ("Carbon Trekking Poles", "Sports & Outdoors", 74.50, (0.30, 0.40), 2.5),
        ("Insulated Hydration Flask", "Sports & Outdoors", 38.00, (0.38, 0.48), 5.0),
        ("Yoga Mat Cork Grip", "Sports & Outdoors", 58.00, (0.34, 0.44), 1.0),
        ("Vitamin C Glow Serum", "Beauty & Health", 48.00, (0.48, 0.62), 5.9),
        ("LED Facial Therapy Mask", "Beauty & Health", 185.00, (0.40, 0.52), 2.7),
        ("Botanical Hair Repair Oil", "Beauty & Health", 36.00, (0.45, 0.58), 4.3),
        ("Sonic Electric Toothbrush", "Beauty & Health", 94.00, (0.36, 0.46), 3.8),
        ("Aromatherapy Diffuser Stone", "Beauty & Health", 52.00, (0.42, 0.52), 0.9),
    ]
    weights = np.array([item[4] for item in catalog], dtype=float)
    weights /= weights.sum()

    locations: list[tuple[str, str, str, float]] = [
        ("New York", "United States", "North America", 0.14),
        ("San Francisco", "United States", "North America", 0.10),
        ("Chicago", "United States", "North America", 0.08),
        ("Austin", "United States", "North America", 0.06),
        ("Toronto", "Canada", "North America", 0.07),
        ("Vancouver", "Canada", "North America", 0.04),
        ("London", "United Kingdom", "Europe", 0.09),
        ("Manchester", "United Kingdom", "Europe", 0.03),
        ("Berlin", "Germany", "Europe", 0.06),
        ("Munich", "Germany", "Europe", 0.04),
        ("Paris", "France", "Europe", 0.06),
        ("Amsterdam", "Netherlands", "Europe", 0.03),
        ("Sydney", "Australia", "Asia-Pacific", 0.04),
        ("Melbourne", "Australia", "Asia-Pacific", 0.03),
        ("Tokyo", "Japan", "Asia-Pacific", 0.04),
        ("Singapore", "Singapore", "Asia-Pacific", 0.03),
        ("Bengaluru", "India", "Asia-Pacific", 0.02),
        ("Sao Paulo", "Brazil", "Latin America", 0.02),
        ("Mexico City", "Mexico", "North America", 0.01),
        ("Dubai", "United Arab Emirates", "Middle East & Africa", 0.01),
    ]
    loc_weights = np.array([loc[3] for loc in locations], dtype=float)
    loc_weights /= loc_weights.sum()

    # Build date distribution spanning 2024-01-01 to 2026-11-30 with realistic growth & Q4 seasonality
    all_days = pd.date_range("2024-01-01", "2026-11-30", freq="D")
    day_weights = np.ones(len(all_days), dtype=float)
    for idx, dt in enumerate(all_days):
        # Steady YoY growth (~18% annual)
        years_elapsed = (dt - all_days[0]).days / 365.25
        trend = 1.0 + 0.18 * years_elapsed
        # Seasonal boost in Nov/Dec and mild spring bump
        month = dt.month
        season = 1.0
        if month == 11:
            season = 1.48
        elif month == 12:
            season = 1.62
        elif month in (5, 6):
            season = 1.15
        elif month in (1, 2):
            season = 0.85
        # Weekend slight boost
        weekend = 1.12 if dt.weekday() >= 4 else 0.96
        day_weights[idx] = trend * season * weekend
    day_weights /= day_weights.sum()

    order_dates = rng.choice(all_days, size=num_orders, replace=True, p=day_weights)
    order_dates = pd.to_datetime(order_dates)

    # Customer pool (~680 customers) with skewed loyalty so RFM & returning-customer analysis shine
    num_customers = 680
    customer_ids = [f"CUST-{i:04d}" for i in range(1, num_customers + 1)]
    cust_probs = rng.pareto(a=1.6, size=num_customers) + 0.35
    cust_probs /= cust_probs.sum()
    chosen_customers = rng.choice(customer_ids, size=num_orders, replace=True, p=cust_probs)

    # Assign a home location per customer (with rare travel orders)
    cust_home_loc: dict[str, int] = {
        cid: int(rng.choice(len(locations), p=loc_weights)) for cid in customer_ids
    }

    records: list[dict[str, Any]] = []
    # Sort order dates so Order IDs increase chronologically
    sort_idx = np.argsort(order_dates.values)
    order_dates = order_dates[sort_idx]
    chosen_customers = chosen_customers[sort_idx]

    for order_num, (odate, cid) in enumerate(zip(order_dates, chosen_customers), start=10001):
        order_id = f"ORD-{odate.year}-{order_num:05d}"
        loc_idx = cust_home_loc[cid] if rng.random() < 0.94 else int(rng.choice(len(locations), p=loc_weights))
        city, country, region, _ = locations[loc_idx]

        # 1 to 3 items per order
        n_items = int(rng.choice([1, 2, 3], p=[0.68, 0.24, 0.08]))
        chosen_prod_indices = rng.choice(len(catalog), size=n_items, replace=False, p=weights)

        for p_idx in chosen_prod_indices:
            pname, category, base_price, (m_low, m_high), _ = catalog[int(p_idx)]
            qty = int(rng.choice([1, 2, 3, 4, 5], p=[0.58, 0.24, 0.10, 0.05, 0.03]))
            # Slight promotional/market price variation (-6% to +4%)
            unit_price = round(base_price * float(rng.uniform(0.94, 1.04)), 2)
            sales = round(qty * unit_price, 2)
            margin = float(rng.uniform(m_low, m_high))
            # Larger bulk orders slightly compress margin via volume discount effect
            if qty >= 4:
                margin *= 0.90
            profit = round(sales * margin, 2)

            records.append(
                {
                    "Order ID": order_id,
                    "Order Date": odate.strftime("%Y-%m-%d"),
                    "Customer ID": cid,
                    "Product Name": pname,
                    "Category": category,
                    "Quantity": qty,
                    "Unit Price": unit_price,
                    "Sales": sales,
                    "Profit": profit,
                    "City": city,
                    "Country": country,
                    "Region": region,
                }
            )

    return pd.DataFrame(records)


def load_default_dataset(csv_path: str | Path = "dataset.csv") -> tuple[pd.DataFrame, DataQualityReport]:
    """Load dataset.csv (generating synthetic demonstration data if missing) and validate it."""
    path = Path(csv_path)
    if not path.exists():
        synthetic_df = generate_synthetic_dataset()
        synthetic_df.to_csv(path, index=False)

    raw_df = pd.read_csv(path)
    return clean_and_validate_data(raw_df, source_name=path.name, is_synthetic=True)


def load_uploaded_dataset(uploaded_file: Any, filename: str) -> tuple[pd.DataFrame, DataQualityReport]:
    """Read an uploaded CSV file-like object and validate/clean it."""
    try:
        raw_df = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        raw_df = pd.read_csv(uploaded_file, encoding="latin-1")
    except Exception as exc:  # noqa: BLE001
        raise DatasetValidationError(f"Could not read CSV file '{filename}': {exc}") from exc

    return clean_and_validate_data(raw_df, source_name=filename, is_synthetic=False)
