"""Interactive E-commerce Sales Analytics Dashboard built with Streamlit & Plotly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis import (
    compute_kpis,
    compute_rfm_segmentation,
    filter_dataframe,
    generate_business_insights,
    get_customer_purchase_patterns,
    get_daily_sales,
    get_least_selling_products,
    get_monthly_sales,
    get_most_profitable_products,
    get_new_vs_returning_customers,
    get_sales_by_category,
    get_sales_by_city,
    get_sales_by_country,
    get_sales_by_region,
    get_top_customers,
    get_top_products,
    get_yearly_comparison,
)
from data import DataQualityReport, DatasetValidationError, load_default_dataset, load_uploaded_dataset
from prediction import MODEL_OPTIONS, forecast_sales

st.set_page_config(
    page_title="E-commerce Sales Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_SECTIONS: list[str] = [
    "Executive Overview",
    "Sales Analysis",
    "Product Analysis",
    "Customer & RFM Analysis",
    "Geographical Analysis",
    "Sales Prediction (ML)",
    "Data Explorer",
]

THEMES: dict[str, dict[str, str]] = {
    "Dark": {
        "bg": "#0B1120",
        "sidebar_bg": "#0F172A",
        "card_bg": "#111C33",
        "card_border": "#1E293B",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "accent": "#38BDF8",
        "accent_secondary": "#818CF8",
        "success": "#10B981",
        "warning": "#F59E0B",
        "danger": "#F43F5E",
        "grid": "rgba(148, 163, 184, 0.14)",
        "plotly_template": "plotly_dark",
        "banner_bg": "rgba(56, 189, 248, 0.10)",
        "banner_border": "rgba(56, 189, 248, 0.35)",
    },
    "Light": {
        "bg": "#F8FAFC",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "card_border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#64748B",
        "accent": "#0284C7",
        "accent_secondary": "#6366F1",
        "success": "#059669",
        "warning": "#D97706",
        "danger": "#E11D48",
        "grid": "rgba(15, 23, 42, 0.08)",
        "plotly_template": "plotly_white",
        "banner_bg": "rgba(2, 132, 199, 0.08)",
        "banner_border": "rgba(2, 132, 199, 0.30)",
    },
}

PALETTE: list[str] = ["#38BDF8", "#818CF8", "#10B981", "#F59E0B", "#F43F5E", "#14B8A6", "#A855F7"]


def inject_custom_css(theme: dict[str, str]) -> None:
    """Apply responsive modern typography, KPI cards, and light/dark theme styling."""
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            }}

            .stApp {{
                background-color: {theme["bg"]};
                color: {theme["text"]};
            }}

            section[data-testid="stSidebar"] {{
                background-color: {theme["sidebar_bg"]};
                border-right: 1px solid {theme["card_border"]};
            }}

            section[data-testid="stSidebar"] * {{
                color: {theme["text"]};
            }}

            h1, h2, h3, h4, p, li, label, .stMarkdown {{
                color: {theme["text"]};
            }}

            .dashboard-header {{
                padding: 0.4rem 0 1rem 0;
                border-bottom: 1px solid {theme["card_border"]};
                margin-bottom: 1rem;
            }}

            .dashboard-title {{
                font-size: 1.85rem;
                font-weight: 700;
                letter-spacing: -0.02em;
                margin: 0;
                color: {theme["text"]};
            }}

            .dashboard-subtitle {{
                font-size: 0.95rem;
                color: {theme["muted"]};
                margin-top: 0.25rem;
            }}

            .dataset-banner {{
                background: {theme["banner_bg"]};
                border: 1px solid {theme["banner_border"]};
                border-radius: 10px;
                padding: 0.7rem 1rem;
                margin-bottom: 1rem;
                font-size: 0.88rem;
                color: {theme["text"]};
            }}

            .kpi-card {{
                background-color: {theme["card_bg"]};
                border: 1px solid {theme["card_border"]};
                border-radius: 14px;
                padding: 1.05rem 1.2rem;
                box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06);
                transition: transform 0.15s ease, border-color 0.15s ease;
                margin-bottom: 0.75rem;
            }}

            .kpi-card:hover {{
                transform: translateY(-2px);
                border-color: {theme["accent"]};
            }}

            .kpi-label {{
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: {theme["muted"]};
                margin-bottom: 0.35rem;
            }}

            .kpi-value {{
                font-size: 1.65rem;
                font-weight: 700;
                color: {theme["text"]};
                line-height: 1.2;
            }}

            .kpi-delta {{
                font-size: 0.80rem;
                font-weight: 500;
                margin-top: 0.4rem;
                color: {theme["muted"]};
            }}

            .delta-pos {{
                color: {theme["success"]};
                font-weight: 600;
            }}

            .delta-neg {{
                color: {theme["danger"]};
                font-weight: 600;
            }}

            .insight-box {{
                background-color: {theme["card_bg"]};
                border: 1px solid {theme["card_border"]};
                border-left: 4px solid {theme["accent"]};
                border-radius: 12px;
                padding: 1rem 1.25rem;
                margin: 0.5rem 0 1.25rem 0;
            }}

            .section-card {{
                background-color: {theme["card_bg"]};
                border: 1px solid {theme["card_border"]};
                border-radius: 14px;
                padding: 1rem 1.15rem;
                margin-bottom: 1rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, theme: dict[str, str], height: int = 380) -> go.Figure:
    """Apply consistent theme, typography, and transparent background to Plotly charts."""
    fig.update_layout(
        template=theme["plotly_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=theme["text"], size=12),
        height=height,
        margin=dict(l=16, r=16, t=44, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(font_family="Inter, sans-serif"),
    )
    fig.update_xaxes(showgrid=False, linecolor=theme["card_border"])
    fig.update_yaxes(gridcolor=theme["grid"], zerolinecolor=theme["grid"])
    return fig


def render_kpi_card(label: str, value: str, delta_html: str) -> None:
    """Render a single styled KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_grid(kpis: dict[str, float | int]) -> None:
    """Render the 6 required executive KPI cards."""
    growth = float(kpis["sales_growth_pct"])
    growth_cls = "delta-pos" if growth >= 0 else "delta-neg"
    growth_arrow = "▲" if growth >= 0 else "▼"

    row1 = st.columns(3)
    with row1[0]:
        render_kpi_card(
            "Total Sales Revenue",
            f"${kpis['total_sales']:,.2f}",
            f"<span class='{growth_cls}'>{growth_arrow} {abs(growth):.1f}%</span> vs previous month",
        )
    with row1[1]:
        render_kpi_card(
            "Total Orders",
            f"{int(kpis['total_orders']):,}",
            "Unique completed order IDs",
        )
    with row1[2]:
        render_kpi_card(
            "Total Products Sold",
            f"{int(kpis['total_products_sold']):,}",
            "Total units across all orders",
        )

    row2 = st.columns(3)
    with row2[0]:
        render_kpi_card(
            "Average Order Value (AOV)",
            f"${kpis['avg_order_value']:,.2f}",
            "Revenue per unique order",
        )
    with row2[1]:
        render_kpi_card(
            "Total Customers",
            f"{int(kpis['total_customers']):,}",
            "Unique active buyers",
        )
    with row2[2]:
        render_kpi_card(
            "Total Profit",
            f"${kpis['total_profit']:,.2f}",
            f"<span class='delta-pos'>{kpis['profit_margin_pct']:.1f}%</span> net profit margin",
        )


@st.cache_data(show_spinner=False)
def get_cached_default_dataset() -> tuple[pd.DataFrame, DataQualityReport]:
    """Load and cache the default synthetic dataset."""
    csv_path = Path(__file__).resolve().parent / "dataset.csv"
    return load_default_dataset(csv_path)


def render_overview_page(df: pd.DataFrame, kpis: dict[str, float | int], theme: dict[str, str]) -> None:
    """Render Executive Overview with KPIs, insights, and high-level charts."""
    render_kpi_grid(kpis)

    insights = generate_business_insights(df, kpis)
    st.markdown('<div class="insight-box">', unsafe_allow_html=True)
    st.markdown("#### Automated Business Insights")
    for item in insights:
        st.markdown(f"- {item}")
    st.markdown("</div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.6, 1.0])
    with col_left:
        monthly = get_monthly_sales(df)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=monthly["Date"],
                y=monthly["Sales"],
                mode="lines+markers",
                name="Sales Revenue",
                line=dict(color=theme["accent"], width=3),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.12)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=monthly["Date"],
                y=monthly["Profit"],
                mode="lines+markers",
                name="Profit",
                line=dict(color=theme["success"], width=2.5),
            )
        )
        fig.update_layout(title="Monthly Revenue & Profit Trajectory", yaxis_title="USD ($)")
        st.plotly_chart(style_fig(fig, theme, height=370), use_container_width=True)

    with col_right:
        cat_df = get_sales_by_category(df)
        fig_cat = px.pie(
            cat_df,
            names="Category",
            values="Sales",
            hole=0.55,
            color_discrete_sequence=PALETTE,
            title="Revenue Share by Category",
        )
        fig_cat.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_fig(fig_cat, theme, height=370), use_container_width=True)

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        top5 = get_top_products(df, n=5, metric="Sales").sort_values("Sales")
        fig_p = px.bar(
            top5,
            x="Sales",
            y="Product Name",
            orientation="h",
            color="Category",
            color_discrete_sequence=PALETTE,
            title="Top 5 Products by Revenue",
            text_auto="$.2s",
        )
        st.plotly_chart(style_fig(fig_p, theme, height=320), use_container_width=True)

    with col_b2:
        reg_df = get_sales_by_region(df)
        fig_r = px.bar(
            reg_df,
            x="Region",
            y="Sales",
            color="Profit",
            color_continuous_scale="Tealgrn",
            title="Regional Revenue & Profit Snapshot",
            text_auto="$.2s",
        )
        st.plotly_chart(style_fig(fig_r, theme, height=320), use_container_width=True)


def render_sales_analysis_page(df: pd.DataFrame, kpis: dict[str, float | int], theme: dict[str, str]) -> None:
    """Render monthly, daily, yearly, growth, and category sales analysis."""
    st.subheader("Sales Performance & Trend Analysis")

    monthly = get_monthly_sales(df)
    m_col1, m_col2, m_col3 = st.columns(3)
    best_month = monthly.loc[monthly["Sales"].idxmax()] if not monthly.empty else None
    latest_growth = float(kpis["sales_growth_pct"])
    m_col1.metric("Latest MoM Growth", f"{latest_growth:+.2f}%")
    if best_month is not None:
        m_col2.metric("Peak Revenue Month", best_month["Year-Month"], f"${best_month['Sales']:,.0f}")
    m_col3.metric("Avg Monthly Revenue", f"${monthly['Sales'].mean():,.0f}" if not monthly.empty else "$0")

    # Monthly trend + MoM growth rate
    fig_m = go.Figure()
    fig_m.add_trace(
        go.Bar(
            x=monthly["Year-Month"],
            y=monthly["Sales"],
            name="Monthly Sales",
            marker_color=theme["accent"],
            opacity=0.85,
        )
    )
    fig_m.add_trace(
        go.Scatter(
            x=monthly["Year-Month"],
            y=monthly["Profit"],
            name="Monthly Profit",
            mode="lines+markers",
            line=dict(color=theme["success"], width=2.5),
        )
    )
    fig_m.update_layout(title="Monthly Sales & Profit Trends", yaxis_title="USD ($)")
    st.plotly_chart(style_fig(fig_m, theme, height=380), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_mom = px.bar(
            monthly.dropna(subset=["MoM Growth (%)"]),
            x="Year-Month",
            y="MoM Growth (%)",
            color="MoM Growth (%)",
            color_continuous_scale=["#F43F5E", "#94A3B8", "#10B981"],
            color_continuous_midpoint=0,
            title="Month-over-Month Sales Growth (%)",
        )
        st.plotly_chart(style_fig(fig_mom, theme, height=340), use_container_width=True)

    with c2:
        daily = get_daily_sales(df)
        fig_d = go.Figure()
        fig_d.add_trace(
            go.Scatter(
                x=daily["Order Date"],
                y=daily["Sales"],
                mode="lines",
                name="Daily Sales",
                line=dict(color="rgba(148, 163, 184, 0.45)", width=1.2),
            )
        )
        fig_d.add_trace(
            go.Scatter(
                x=daily["Order Date"],
                y=daily["Rolling 7D Avg"],
                mode="lines",
                name="7-Day Rolling Avg",
                line=dict(color=theme["accent_secondary"], width=2.5),
            )
        )
        fig_d.update_layout(title="Daily Sales Performance (with 7-Day Rolling Average)", yaxis_title="USD ($)")
        st.plotly_chart(style_fig(fig_d, theme, height=340), use_container_width=True)

    # Yearly comparison & Sales by Category
    monthly_by_year, yearly_summary = get_yearly_comparison(df)
    y_col1, y_col2 = st.columns([1.4, 1.0])
    with y_col1:
        fig_y = px.line(
            monthly_by_year,
            x="Month Name",
            y="Sales",
            color="Year",
            markers=True,
            color_discrete_sequence=PALETTE,
            title="Yearly Revenue Comparison (Month-by-Month Seasonality)",
        )
        st.plotly_chart(style_fig(fig_y, theme, height=360), use_container_width=True)

    with y_col2:
        st.markdown("##### Annual Performance Summary")
        display_yr = yearly_summary.copy()
        st.dataframe(
            display_yr.style.format(
                {
                    "Sales": "${:,.2f}",
                    "Profit": "${:,.2f}",
                    "Orders": "{:,}",
                    "Customers": "{:,}",
                    "YoY Growth (%)": "{:+.2f}%",
                },
                na_rep="—",
            ),
            use_container_width=True,
            hide_index=True,
        )

    cat_df = get_sales_by_category(df)
    fig_cat = go.Figure()
    fig_cat.add_trace(go.Bar(x=cat_df["Category"], y=cat_df["Sales"], name="Sales", marker_color=theme["accent"]))
    fig_cat.add_trace(go.Bar(x=cat_df["Category"], y=cat_df["Profit"], name="Profit", marker_color=theme["success"]))
    fig_cat.update_layout(barmode="group", title="Sales & Profit by Product Category", yaxis_title="USD ($)")
    st.plotly_chart(style_fig(fig_cat, theme, height=360), use_container_width=True)


def render_product_analysis_page(df: pd.DataFrame, theme: dict[str, str]) -> None:
    """Render top products, least-selling products, category performance, and most profitable items."""
    st.subheader("Product Catalog & Profitability Analysis")

    rank_metric = st.radio(
        "Rank Top 10 Best-Selling Products by:",
        options=["Sales", "Quantity"],
        horizontal=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        top10 = get_top_products(df, n=10, metric=rank_metric).sort_values(rank_metric)
        fig_top = px.bar(
            top10,
            x=rank_metric,
            y="Product Name",
            orientation="h",
            color="Category",
            color_discrete_sequence=PALETTE,
            title=f"Top 10 Best-Selling Products (by {rank_metric})",
            hover_data=["Sales", "Quantity", "Profit", "Margin (%)"],
        )
        st.plotly_chart(style_fig(fig_top, theme, height=400), use_container_width=True)

    with col2:
        bottom10 = get_least_selling_products(df, n=10).sort_values("Quantity", ascending=False)
        fig_bot = px.bar(
            bottom10,
            x="Quantity",
            y="Product Name",
            orientation="h",
            color="Sales",
            color_continuous_scale="OrRd_r",
            title="Least-Selling Products (Bottom 10 by Units Sold)",
            hover_data=["Category", "Sales", "Profit", "Margin (%)"],
        )
        st.plotly_chart(style_fig(fig_bot, theme, height=400), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        prof10 = get_most_profitable_products(df, n=10).sort_values("Profit")
        fig_prof = px.bar(
            prof10,
            x="Profit",
            y="Product Name",
            orientation="h",
            color="Margin (%)",
            color_continuous_scale="Emrld",
            title="Top 10 Most Profitable Products",
            hover_data=["Category", "Sales", "Quantity", "Margin (%)"],
        )
        st.plotly_chart(style_fig(fig_prof, theme, height=400), use_container_width=True)

    with col4:
        cat_df = get_sales_by_category(df)
        fig_cat = px.scatter(
            cat_df,
            x="Sales",
            y="Margin (%)",
            size="Quantity",
            color="Category",
            color_discrete_sequence=PALETTE,
            title="Product Category Performance (Revenue vs Margin %)",
            hover_data=["Profit", "Orders", "Revenue Share (%)"],
            size_max=55,
        )
        st.plotly_chart(style_fig(fig_cat, theme, height=400), use_container_width=True)

    st.markdown("##### Category Performance Breakdown")
    st.dataframe(
        cat_df.style.format(
            {
                "Sales": "${:,.2f}",
                "Profit": "${:,.2f}",
                "Quantity": "{:,}",
                "Orders": "{:,}",
                "Margin (%)": "{:.2f}%",
                "Revenue Share (%)": "{:.2f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_customer_analysis_page(
    df: pd.DataFrame,
    full_df: pd.DataFrame,
    theme: dict[str, str],
) -> None:
    """Render New vs Returning, Top 10 Customers, Purchase Patterns, and RFM Segmentation."""
    st.subheader("Customer Behavior & RFM Segmentation")

    monthly_nvr, overall_nvr = get_new_vs_returning_customers(df, full_df=full_df)
    c1, c2 = st.columns([1.0, 1.5])
    with c1:
        fig_nvr_pie = px.pie(
            overall_nvr,
            names="Customer Type",
            values="Sales",
            hole=0.55,
            color="Customer Type",
            color_discrete_map={"New": theme["accent"], "Returning": theme["success"]},
            title="New vs Returning Customer Revenue",
        )
        fig_nvr_pie.update_traces(textinfo="percent+label")
        st.plotly_chart(style_fig(fig_nvr_pie, theme, height=340), use_container_width=True)

    with c2:
        fig_nvr_bar = px.bar(
            monthly_nvr,
            x="Year-Month",
            y="Customers",
            color="Customer Type",
            barmode="stack",
            color_discrete_map={"New": theme["accent"], "Returning": theme["success"]},
            title="Monthly Active Customers: New vs Returning",
        )
        st.plotly_chart(style_fig(fig_nvr_bar, theme, height=340), use_container_width=True)

    # Top 10 Customers & Purchase Patterns
    top_cust = get_top_customers(df, n=10)
    freq_dist, weekday = get_customer_purchase_patterns(df)

    p1, p2 = st.columns([1.2, 1.0])
    with p1:
        fig_tc = px.bar(
            top_cust.sort_values("Sales"),
            x="Sales",
            y="Customer ID",
            orientation="h",
            color="Orders",
            color_continuous_scale="Blues",
            title="Top 10 Customers by Total Revenue",
            hover_data=["Profit", "Avg Order Value", "Country", "Last Order"],
        )
        st.plotly_chart(style_fig(fig_tc, theme, height=370), use_container_width=True)

    with p2:
        fig_freq = px.bar(
            freq_dist,
            x="Order Frequency",
            y="Customers",
            color="Customers",
            color_continuous_scale="Purp",
            title="Customer Purchase Frequency Distribution",
            text_auto=True,
        )
        st.plotly_chart(style_fig(fig_freq, theme, height=370), use_container_width=True)

    fig_wd = px.bar(
        weekday,
        x="Day of Week",
        y="Sales",
        color="Avg Order Value",
        color_continuous_scale="Teal",
        title="Purchase Patterns by Day of Week",
        hover_data=["Orders", "Avg Order Value"],
    )
    st.plotly_chart(style_fig(fig_wd, theme, height=330), use_container_width=True)

    st.markdown("---")
    st.markdown("### RFM Customer Segmentation (Recency, Frequency, Monetary)")
    rfm_df, rfm_summary = compute_rfm_segmentation(df)

    r1, r2 = st.columns([1.15, 1.0])
    with r1:
        fig_rfm_seg = px.bar(
            rfm_summary.sort_values("Total Revenue"),
            x="Total Revenue",
            y="Segment",
            orientation="h",
            color="Customers",
            color_continuous_scale="Viridis",
            title="Revenue & Customer Count by RFM Segment",
            hover_data=["Avg Recency", "Avg Frequency", "Avg Monetary", "Revenue Share (%)"],
        )
        st.plotly_chart(style_fig(fig_rfm_seg, theme, height=380), use_container_width=True)

    with r2:
        fig_rfm_scatter = px.scatter(
            rfm_df,
            x="Recency",
            y="Monetary",
            size="Frequency",
            color="Segment",
            color_discrete_sequence=PALETTE,
            title="Customer RFM Map (Recency vs Monetary Value)",
            hover_data=["Customer ID", "Frequency", "RFM_Score"],
        )
        st.plotly_chart(style_fig(fig_rfm_scatter, theme, height=380), use_container_width=True)

    st.markdown("##### RFM Segment Summary")
    st.dataframe(
        rfm_summary.style.format(
            {
                "Customers": "{:,}",
                "Avg Recency": "{:.1f} days",
                "Avg Frequency": "{:.2f}",
                "Avg Monetary": "${:,.2f}",
                "Total Revenue": "${:,.2f}",
                "Revenue Share (%)": "{:.2f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Explore Top 10 Customers & Individual RFM Scores"):
        st.dataframe(
            top_cust.style.format(
                {
                    "Sales": "${:,.2f}",
                    "Profit": "${:,.2f}",
                    "Orders": "{:,}",
                    "Quantity": "{:,}",
                    "Avg Order Value": "${:,.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download Full RFM Customer Table (CSV)",
            data=rfm_df.to_csv(index=False).encode("utf-8"),
            file_name="rfm_customer_segments.csv",
            mime="text/csv",
        )


def render_geographical_page(df: pd.DataFrame, theme: dict[str, str]) -> None:
    """Render sales by country, city, and regional revenue distribution."""
    st.subheader("Geographical Sales Distribution")

    country_df = get_sales_by_country(df)
    region_df = get_sales_by_region(df)
    city_df = get_sales_by_city(df, n=15)

    fig_map = px.choropleth(
        country_df,
        locations="Country",
        locationmode="country names",
        color="Sales",
        hover_name="Country",
        hover_data={"Region": True, "Sales": ":,.2f", "Profit": ":,.2f", "Orders": ":,", "Margin (%)": ":.1f"},
        color_continuous_scale="Blues",
        title="Global Sales Revenue by Country",
    )
    fig_map.update_geos(
        showcoastlines=True,
        coastlinecolor=theme["card_border"],
        showland=True,
        landcolor="rgba(148, 163, 184, 0.12)",
        bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(style_fig(fig_map, theme, height=430), use_container_width=True)

    g1, g2 = st.columns(2)
    with g1:
        fig_reg = px.pie(
            region_df,
            names="Region",
            values="Sales",
            hole=0.52,
            color_discrete_sequence=PALETTE,
            title="Revenue Distribution Across Regions",
        )
        fig_reg.update_traces(textinfo="percent+label")
        st.plotly_chart(style_fig(fig_reg, theme, height=360), use_container_width=True)

    with g2:
        fig_cnt = px.bar(
            country_df.head(12).sort_values("Sales"),
            x="Sales",
            y="Country",
            orientation="h",
            color="Region",
            color_discrete_sequence=PALETTE,
            title="Top Countries by Sales Revenue",
            hover_data=["Profit", "Orders", "Margin (%)"],
        )
        st.plotly_chart(style_fig(fig_cnt, theme, height=360), use_container_width=True)

    fig_city = px.bar(
        city_df.sort_values("Sales"),
        x="Sales",
        y="City",
        orientation="h",
        color="Country",
        color_discrete_sequence=PALETTE,
        title="Top 15 Cities by Sales Revenue",
        hover_data=["Region", "Profit", "Orders"],
    )
    st.plotly_chart(style_fig(fig_city, theme, height=410), use_container_width=True)


def render_prediction_page(df: pd.DataFrame, theme: dict[str, str]) -> None:
    """Render Scikit-learn sales forecasting, model evaluation, and actual vs predicted charts."""
    st.subheader("Sales Forecasting & Predictive Analytics (Scikit-learn)")

    ctrl1, ctrl2 = st.columns([1.4, 1.0])
    with ctrl1:
        selected_model = st.selectbox("Select Machine Learning Model", options=MODEL_OPTIONS, index=0)
    with ctrl2:
        horizon = st.slider("Forecast Horizon (Months)", min_value=1, max_value=12, value=6)

    try:
        result = forecast_sales(df, horizon_months=horizon, model_name=selected_model)
    except ValueError as err:
        st.warning(str(err))
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Holdout MAE", f"${result.metrics['MAE']:,.2f}")
    m2.metric("Holdout RMSE", f"${result.metrics['RMSE']:,.2f}")
    m3.metric("Holdout MAPE", f"{result.metrics['MAPE']:.2f}%")
    m4.metric("Holdout R²", f"{result.metrics['R2']:.3f}")

    st.markdown('<div class="insight-box">', unsafe_allow_html=True)
    st.markdown("#### Forecast Summary & Model Insights")
    for line in result.insights:
        st.markdown(f"- {line}")
    st.markdown("</div>", unsafe_allow_html=True)

    hist = result.historical_df
    fut = result.forecast_df

    fig_pred = go.Figure()
    # Confidence interval band
    fig_pred.add_trace(
        go.Scatter(
            x=pd.concat([fut["Date"], fut["Date"][::-1]]),
            y=pd.concat([fut["Upper Bound"], fut["Lower Bound"][::-1]]),
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Forecast Confidence Band",
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=hist["Date"],
            y=hist["Actual Sales"],
            mode="lines+markers",
            name="Actual Sales",
            line=dict(color=theme["accent"], width=3),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=hist["Date"],
            y=hist["Predicted Sales"],
            mode="lines",
            name="Model Fit (Train + Holdout)",
            line=dict(color=theme["warning"], width=2, dash="dot"),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=fut["Date"],
            y=fut["Predicted Sales"],
            mode="lines+markers",
            name="Future Forecast",
            line=dict(color=theme["success"], width=3, dash="dash"),
            marker=dict(size=8),
        )
    )
    fig_pred.update_layout(title=f"Actual vs. Predicted Monthly Sales ({result.model_name})", yaxis_title="Sales (USD)")
    st.plotly_chart(style_fig(fig_pred, theme, height=430), use_container_width=True)

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("##### Future Monthly Predictions")
        fut_display = fut.copy()
        fut_display["Month"] = fut_display["Date"].dt.strftime("%Y-%m")
        fut_display = fut_display[["Month", "Predicted Sales", "Lower Bound", "Upper Bound"]]
        st.dataframe(
            fut_display.style.format(
                {
                    "Predicted Sales": "${:,.2f}",
                    "Lower Bound": "${:,.2f}",
                    "Upper Bound": "${:,.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download Sales Forecast (CSV)",
            data=fut_display.to_csv(index=False).encode("utf-8"),
            file_name="sales_forecast.csv",
            mime="text/csv",
        )

    with t2:
        st.markdown("##### Scikit-learn Model Comparison (Holdout Split)")
        st.dataframe(
            result.model_comparison_df.style.format(
                {
                    "MAE": "${:,.2f}",
                    "RMSE": "${:,.2f}",
                    "MAPE": "{:.2f}%",
                    "R2": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_data_explorer_page(df: pd.DataFrame, report: DataQualityReport) -> None:
    """Render dataset quality report, summary statistics, and filtered records table."""
    st.subheader("Data Explorer & Quality Audit")

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Raw Rows", f"{report.raw_rows:,}")
    q2.metric("Clean Rows", f"{report.clean_rows:,}")
    q3.metric("Duplicates Removed", f"{report.duplicates_removed:,}")
    q4.metric("Missing Values Handled", f"{report.missing_values_handled:,}")

    if report.notes:
        with st.expander("Cleaning & Validation Log", expanded=False):
            for note in report.notes:
                st.write(f"• {note}")

    st.markdown(f"##### Filtered Dataset Preview ({len(df):,} rows)")
    display_cols = [
        "Order ID",
        "Order Date",
        "Customer ID",
        "Product Name",
        "Category",
        "Quantity",
        "Unit Price",
        "Sales",
        "Profit",
        "Profit Margin (%)",
        "City",
        "Country",
        "Region",
    ]
    preview = df[display_cols].copy()
    preview["Order Date"] = preview["Order Date"].dt.strftime("%Y-%m-%d")
    st.dataframe(preview.head(500), use_container_width=True, hide_index=True)

    with st.expander("Numeric Summary Statistics"):
        st.dataframe(
            df[["Quantity", "Unit Price", "Sales", "Profit", "Profit Margin (%)"]].describe().round(2),
            use_container_width=True,
        )


def main() -> None:
    """Main Streamlit application entry point."""
    with st.sidebar:
        st.markdown("## 📊 CommercePulse")
        st.caption("E-commerce Sales Analytics & ML Forecasting")

        dark_mode = st.toggle("Dark Mode", value=True)
        theme_name = "Dark" if dark_mode else "Light"
        theme = THEMES[theme_name]

        st.markdown("---")
        page = st.radio("Navigation", options=NAV_SECTIONS, index=0)

        st.markdown("---")
        st.markdown("### Dataset Source")
        uploaded_file = st.file_uploader(
            "Upload your own CSV dataset",
            type=["csv"],
            help="Required columns: Order ID, Order Date, Customer ID, Product Name, Category, Quantity, Unit Price, Sales, Profit, City, Country.",
        )

    inject_custom_css(theme)

    # Load active dataset with comprehensive error handling
    active_df: pd.DataFrame | None = None
    report: DataQualityReport | None = None
    if uploaded_file is not None:
        try:
            active_df, report = load_uploaded_dataset(uploaded_file, uploaded_file.name)
        except DatasetValidationError as exc:
            st.error(f"Uploaded dataset validation failed: {exc}")
            st.info("Falling back to the built-in synthetic demonstration dataset.")
            active_df, report = get_cached_default_dataset()
    else:
        try:
            active_df, report = get_cached_default_dataset()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to load default dataset: {exc}")
            st.stop()

    assert active_df is not None and report is not None

    # Sidebar interactive filters
    with st.sidebar:
        st.markdown("---")
        st.markdown("### Interactive Filters")

        min_date = active_df["Order Date"].min().date()
        max_date = active_df["Order Date"].max().date()
        date_selection = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(date_selection, tuple) and len(date_selection) == 2:
            date_range = (pd.Timestamp(date_selection[0]), pd.Timestamp(date_selection[1]))
        else:
            single_dt = pd.Timestamp(date_selection[0] if isinstance(date_selection, tuple) else date_selection)
            date_range = (single_dt, single_dt)

        all_categories = sorted(active_df["Category"].unique().tolist())
        selected_categories = st.multiselect("Product Category", options=all_categories, default=all_categories)

        all_regions = sorted(active_df["Region"].unique().tolist())
        selected_regions = st.multiselect("Region", options=all_regions, default=all_regions)

        search_query = st.text_input(
            "Search Orders / Products / Customers / City",
            placeholder="e.g., Headphones, CUST-0012, London",
        )

    filtered_df = filter_dataframe(
        active_df,
        date_range=date_range,
        categories=selected_categories,
        regions=selected_regions,
        search_query=search_query,
    )

    with st.sidebar:
        st.markdown("---")
        st.metric("Matching Records", f"{len(filtered_df):,} / {len(active_df):,}")
        st.download_button(
            label="Download Filtered CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_ecommerce_sales.csv",
            mime="text/csv",
            disabled=filtered_df.empty,
            use_container_width=True,
        )

    # Top Header & Synthetic/Uploaded Data Disclosure Banner
    st.markdown(
        """
        <div class="dashboard-header">
            <div class="dashboard-title">E-commerce Sales Analytics Dashboard</div>
            <div class="dashboard-subtitle">
                Interactive revenue intelligence, RFM customer segmentation, geographic performance & Scikit-learn forecasting
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if report.is_synthetic:
        st.markdown(
            f"""
            <div class="dataset-banner">
                <strong>Synthetic Demo Dataset Active:</strong> Loaded <code>{report.source_name}</code>
                ({report.clean_rows:,} rows from {report.date_min.strftime('%Y-%m-%d')} to {report.date_max.strftime('%Y-%m-%d')}).
                <em>Generated solely for demonstration purposes.</em> Upload your own CSV in the sidebar to analyze real business data.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="dataset-banner">
                <strong>Custom Dataset Active:</strong> <code>{report.source_name}</code>
                — {report.clean_rows:,} validated rows ({report.date_min.strftime('%Y-%m-%d')} to {report.date_max.strftime('%Y-%m-%d')})
                | Duplicates removed: {report.duplicates_removed:,} | Missing handled: {report.missing_values_handled:,}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if filtered_df.empty:
        st.warning("No records match your current filter criteria. Please adjust the date range, category, region, or search query.")
        st.stop()

    kpis = compute_kpis(filtered_df)

    if page == "Executive Overview":
        render_overview_page(filtered_df, kpis, theme)
    elif page == "Sales Analysis":
        render_sales_analysis_page(filtered_df, kpis, theme)
    elif page == "Product Analysis":
        render_product_analysis_page(filtered_df, theme)
    elif page == "Customer & RFM Analysis":
        render_customer_analysis_page(filtered_df, active_df, theme)
    elif page == "Geographical Analysis":
        render_geographical_page(filtered_df, theme)
    elif page == "Sales Prediction (ML)":
        render_prediction_page(filtered_df, theme)
    elif page == "Data Explorer":
        render_data_explorer_page(filtered_df, report)


if __name__ == "__main__":
    main()
