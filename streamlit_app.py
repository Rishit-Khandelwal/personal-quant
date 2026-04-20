"""
Streamlit dashboard for the Event-Driven Stock Market Intelligence System.
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from event_driven_stock_intelligence import (
    TRACKED_COMPANIES,
    PipelineArtifacts,
    fetch_live_stock_data,
    fetch_realtime_financial_news,
    predict_market_impact,
    prepare_pipeline,
)


st.set_page_config(
    page_title="Personal Quant",
    page_icon=":bar_chart:",
    layout="wide",
)


COMPANY_NEWS_QUERY = {
    "RELIANCE.NS": "(Reliance OR RIL OR Jio) AND (stock OR market OR earnings OR investment OR regulation)",
    "TCS.NS": "(TCS OR Tata Consultancy Services) AND (stock OR market OR earnings OR contract OR investment)",
    "INFY.NS": "(Infosys OR INFY) AND (stock OR market OR earnings OR deal OR investment)",
    "HDFCBANK.NS": "(HDFC Bank OR HDFCBANK) AND (stock OR market OR RBI OR earnings OR investment)",
}


def inject_styles() -> None:
    """Apply a custom trading-desk visual style."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');

        :root {
            --bg: #07111f;
            --bg-panel: linear-gradient(180deg, #101b2d 0%, #0a1322 100%);
            --line: rgba(151, 173, 207, 0.16);
            --text: #ecf2ff;
            --muted: #8fa4c3;
            --green: #45d483;
            --red: #ff6262;
            --amber: #ffca57;
            --blue: #4da3ff;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(58, 123, 213, 0.16), transparent 26%),
                radial-gradient(circle at top right, rgba(0, 255, 163, 0.08), transparent 22%),
                linear-gradient(180deg, #07111f 0%, #08101d 100%);
            color: var(--text);
            font-family: 'Space Grotesk', sans-serif;
        }

        [data-testid="stHeader"] {
            background: rgba(7, 17, 31, 0.72);
        }

        [data-testid="stSidebar"] {
            background: #09121f;
        }

        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2rem;
        }

        .dashboard-shell {
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 18px 18px 10px 18px;
            background: rgba(7, 14, 27, 0.62);
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
        }

        .hero-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            margin-bottom: 14px;
            padding: 10px 14px;
            background: linear-gradient(90deg, rgba(18, 31, 51, 0.98), rgba(10, 19, 34, 0.98));
            border: 1px solid var(--line);
            border-radius: 16px;
        }

        .hero-title {
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }

        .hero-sub {
            color: var(--muted);
            font-size: 0.92rem;
        }

        .ticker-card {
            background: linear-gradient(180deg, rgba(18, 31, 51, 0.98), rgba(12, 23, 40, 0.98));
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 10px 14px;
            min-height: 76px;
        }

        .ticker-label {
            color: var(--muted);
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .ticker-price {
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--text);
            margin-top: 4px;
        }

        .ticker-change-up, .signal-up {
            color: var(--green);
            font-weight: 700;
        }

        .ticker-change-down, .signal-down {
            color: var(--red);
            font-weight: 700;
        }

        .section-card {
            background: var(--bg-panel);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 14px 16px 16px 16px;
            margin-bottom: 16px;
        }

        .section-title {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 12px;
            font-size: 1rem;
            font-weight: 700;
        }

        .section-kicker {
            color: var(--muted);
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .signal-row, .news-row, .watch-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            padding: 10px 0;
            border-bottom: 1px solid rgba(151, 173, 207, 0.12);
        }

        .signal-row:last-child, .news-row:last-child, .watch-row:last-child {
            border-bottom: none;
        }

        .tiny-dot {
            width: 10px;
            height: 10px;
            border-radius: 999px;
            display: inline-block;
            margin-right: 8px;
        }

        .news-meta, .subtle-text {
            color: var(--muted);
            font-size: 0.84rem;
        }

        .gauge-wrap {
            margin: 12px 0 10px 0;
            padding-top: 6px;
        }

        .gauge-track {
            width: 100%;
            height: 16px;
            border-radius: 999px;
            background: linear-gradient(90deg, #29c26a 0%, #f2c94c 50%, #eb5757 100%);
            position: relative;
            box-shadow: inset 0 2px 8px rgba(0, 0, 0, 0.35);
        }

        .gauge-needle {
            position: absolute;
            top: -6px;
            width: 4px;
            height: 28px;
            border-radius: 999px;
            background: #f2f7ff;
            box-shadow: 0 0 12px rgba(255, 255, 255, 0.35);
        }

        .pill {
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            border: 1px solid var(--line);
            background: rgba(12, 24, 40, 0.85);
            color: var(--muted);
            font-size: 0.8rem;
            margin-right: 8px;
        }

        .insight-box {
            background: rgba(11, 22, 39, 0.95);
            border: 1px solid rgba(151, 173, 207, 0.12);
            border-radius: 14px;
            padding: 10px 12px;
            margin-top: 10px;
        }

        .stButton > button {
            border-radius: 12px;
            border: 1px solid rgba(88, 141, 255, 0.25);
            background: linear-gradient(180deg, #1c6ef2 0%, #1451b8 100%);
            color: white;
            font-weight: 700;
        }

        .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
            background: rgba(15, 24, 40, 0.95) !important;
            border-radius: 14px !important;
            border: 1px solid rgba(151, 173, 207, 0.12) !important;
        }

        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(17, 29, 49, 0.95), rgba(10, 18, 31, 0.95));
            border: 1px solid rgba(151, 173, 207, 0.12);
            padding: 12px;
            border-radius: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=True)
def load_artifacts() -> PipelineArtifacts:
    """Train and cache the pipeline once per Streamlit session."""
    return prepare_pipeline(
        news_csv_path="financial_news.csv",
        local_stock_csv="multi_stock_dataset.csv",
        prefer_local_stock=True,
    )


@st.cache_data(show_spinner=False, ttl=45)
def load_realtime_news(api_key: str, query: str, page_size: int = 10) -> pd.DataFrame:
    """Fetch and cache NewsAPI results for a short period."""
    return fetch_realtime_financial_news(api_key=api_key, query=query, page_size=page_size)


@st.cache_data(show_spinner=False, ttl=45)
def load_live_stock_prices() -> pd.DataFrame:
    """Fetch and cache recent live stock prices for the dashboard."""
    return fetch_live_stock_data()


def get_price_snapshot(artifacts: PipelineArtifacts) -> pd.DataFrame:
    """Use live prices when available, otherwise fall back to cached local history."""
    try:
        live_df = load_live_stock_prices()
    except Exception:
        live_df = pd.DataFrame()

    source_df = live_df if not live_df.empty else artifacts.stock_df.copy()
    if source_df.empty:
        return pd.DataFrame(columns=["company", "Close", "daily_change_pct"])

    source_df = source_df.sort_values(["company", "Date"]).copy()
    source_df["prev_close"] = source_df.groupby("company")["Close"].shift(1)
    source_df["daily_change_pct"] = (
        (source_df["Close"] - source_df["prev_close"]) / source_df["prev_close"]
    ).fillna(0.0)

    latest_snapshot = source_df.groupby("company", as_index=False).tail(1)
    return latest_snapshot


def company_display_name(ticker: str) -> str:
    """Convert a ticker to a clean display name."""
    return ticker.replace(".NS", "")


def get_selected_ticker() -> str:
    """Read the current ticker focus from session state."""
    return st.session_state.get("selected_ticker", "RELIANCE.NS")


def set_selected_ticker(ticker: str) -> None:
    """Update the active dashboard ticker."""
    st.session_state["selected_ticker"] = ticker


def get_news_query(selected_ticker: str) -> str:
    """Return a focused NewsAPI query for the selected company."""
    return COMPANY_NEWS_QUERY.get(selected_ticker, COMPANY_NEWS_QUERY["RELIANCE.NS"])


def signal_class(label: str) -> str:
    """Map model output to CSS class."""
    return "signal-up" if label in {"Bullish", "Positive"} else "signal-down" if label == "Bearish" else ""


def format_change(change: float) -> tuple[str, str]:
    """Format a signed percentage move and its css class."""
    sign = "+" if change >= 0 else ""
    css_class = "ticker-change-up" if change >= 0 else "ticker-change-down"
    return f"{sign}{change * 100:.2f}%", css_class


def render_header() -> None:
    """Top banner."""
    st.markdown(
        """
        <div class="dashboard-shell">
            <div class="hero-bar">
                <div>
                    <div class="hero-title">Personal Quant</div>
                    <div class="hero-sub">Real-time financial news, live price tracking, and event-driven signal scoring for Indian large caps.</div>
                </div>
                <div class="hero-sub">Live monitor | NewsAPI + yfinance | Local model cache</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_top_controls(selected_ticker: str) -> None:
    """Render a simple top search control."""
    left, middle = st.columns([1.45, 1.65], gap="medium")

    with left:
        search_options = [company_display_name(ticker) for ticker in TRACKED_COMPANIES.keys()]
        current_index = list(TRACKED_COMPANIES.keys()).index(selected_ticker)
        selected_name = st.selectbox(
            "Search Company",
            search_options,
            index=current_index,
            key="top_search_company",
            help="Jump the dashboard to a company focus.",
        )
        selected_from_search = next(
            ticker for ticker in TRACKED_COMPANIES.keys() if company_display_name(ticker) == selected_name
        )
        if selected_from_search != selected_ticker:
            set_selected_ticker(selected_from_search)
            st.cache_data.clear()
            st.rerun()

    with middle:
        st.markdown("")


def render_ticker_strip(snapshot_df: pd.DataFrame, selected_ticker: str) -> None:
    """Render top ticker cards."""
    st.markdown('<div class="section-kicker">Market Pulse</div>', unsafe_allow_html=True)
    columns = st.columns(len(TRACKED_COMPANIES))
    ordered = [ticker for ticker in TRACKED_COMPANIES.keys() if ticker in set(snapshot_df["company"])]

    for column, ticker in zip(columns, ordered):
        row = snapshot_df.loc[snapshot_df["company"] == ticker].iloc[0]
        change_text, css_class = format_change(float(row.get("daily_change_pct", 0.0)))
        with column:
            active_border = "2px solid #4da3ff" if ticker == selected_ticker else "1px solid rgba(151, 173, 207, 0.16)"
            st.markdown(
                f"""
                <div class="ticker-card" style="border:{active_border};">
                    <div class="ticker-label">{company_display_name(ticker)}</div>
                    <div class="ticker-price">Rs. {float(row['Close']):,.2f}</div>
                    <div class="{css_class}">{change_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_market_watch(snapshot_df: pd.DataFrame, selected_ticker: str, live_news_df: pd.DataFrame) -> None:
    """Focused market watch for the selected company with peer comparison."""
    focus_df = snapshot_df.loc[snapshot_df["company"] == selected_ticker]
    if focus_df.empty:
        return

    focus_row = focus_df.iloc[0]
    tone = "#45d483" if float(focus_row["daily_change_pct"]) >= 0 else "#ff6262"
    label = "Positive" if float(focus_row["daily_change_pct"]) >= 0 else "Negative"

    peer_rows = []
    peers = snapshot_df.loc[snapshot_df["company"] != selected_ticker].sort_values("daily_change_pct", ascending=False).head(3)
    for _, row in peers.iterrows():
        peer_tone = "#45d483" if float(row["daily_change_pct"]) >= 0 else "#ff6262"
        peer_rows.append(
            '<div class="watch-row">'
            f'<div><span class="tiny-dot" style="background:{peer_tone};"></span>{company_display_name(str(row["company"]))}</div>'
            f'<div style="color:{peer_tone}; font-weight:700;">{float(row["daily_change_pct"]) * 100:+.2f}%</div>'
            "</div>"
        )

    html = (
        '<div class="section-card">'
        '<div class="section-title"><span>Market Watch</span><span class="subtle-text">Focused company</span></div>'
        f'<div class="insight-box"><div class="section-kicker">Current Focus</div><div style="font-size:1.15rem; font-weight:700;">{company_display_name(selected_ticker)}</div>'
        f'<div class="pill">Live Bias: <span style="color:{tone}; font-weight:700;">{label}</span></div>'
        f'<div class="pill">Price Move: {float(focus_row["daily_change_pct"]) * 100:+.2f}%</div>'
        f'<div class="pill">Live News Hits: {len(live_news_df)}</div></div>'
        '<div class="section-kicker" style="margin-top:12px;">Peer Pulse</div>'
        + "".join(peer_rows)
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_signal_summary(
    artifacts: PipelineArtifacts,
    snapshot_df: pd.DataFrame,
    selected_ticker: str,
    live_news_df: pd.DataFrame,
) -> None:
    """Center summary of live headline-driven signals."""
    rows = []
    latest_prices = snapshot_df.set_index("company")["daily_change_pct"].to_dict()
    signal_source_df = live_news_df.drop_duplicates(subset=["headline"]).head(4)

    if signal_source_df.empty:
        fallback_df = artifacts.merged_df.sort_values("date", ascending=False).copy()
        signal_source_df = fallback_df.loc[fallback_df["company"] == selected_ticker].drop_duplicates(subset=["headline"]).head(4)

        for _, row in signal_source_df.iterrows():
            direction = row["label"]
            change = latest_prices.get(row["company"], 0.0)
            direction_text = (
                "Strong Buy" if direction == "Bullish" else "Sell Signal" if direction == "Bearish" else "Watchlist"
            )
            css = signal_class(direction)
            dot_color = "#45d483" if direction == "Bullish" else "#ff6262" if direction == "Bearish" else "#ffca57"
            rows.append(
                '<div class="signal-row">'
                '<div>'
                f'<div><span class="tiny-dot" style="background:{dot_color};"></span>{company_display_name(str(row["company"]))}</div>'
                f'<div class="subtle-text">{str(row["event_category"]).title()} event detected</div>'
                '</div>'
                f'<div class="{css}">{direction_text} | {change * 100:+.2f}%</div>'
                '</div>'
            )
    else:
        for _, row in signal_source_df.iterrows():
            mapped_company = row["company"] if row["company"] in TRACKED_COMPANIES else selected_ticker
            result = predict_market_impact(str(row["headline"]), mapped_company, artifacts)
            direction = result["market_direction"]
            change = latest_prices.get(mapped_company, 0.0)
            direction_text = (
                "Strong Buy" if direction == "Bullish" else "Sell Signal" if direction == "Bearish" else "Watchlist"
            )
            css = signal_class(direction)
            dot_color = "#45d483" if direction == "Bullish" else "#ff6262" if direction == "Bearish" else "#ffca57"
            headline_preview = str(row["headline"])
            if len(headline_preview) > 62:
                headline_preview = headline_preview[:59] + "..."
            rows.append(
                '<div class="signal-row">'
                '<div>'
                f'<div><span class="tiny-dot" style="background:{dot_color};"></span>{company_display_name(mapped_company)}</div>'
                f'<div class="subtle-text">{headline_preview}</div>'
                '</div>'
                f'<div class="{css}">{direction_text} | {change * 100:+.2f}%</div>'
                '</div>'
            )

    html = (
        '<div class="section-card">'
        f'<div class="section-title"><span>{company_display_name(selected_ticker)} Signals</span><span class="subtle-text">{len(live_news_df)} live headlines</span></div>'
        + "".join(rows)
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_realtime_news_feed(live_news_df: pd.DataFrame, selected_ticker: str) -> None:
    """Render compact real-time news items."""
    st.markdown(
        f'<div class="section-card"><div class="section-title"><span>{company_display_name(selected_ticker)} Live News</span><span class="subtle-text">Refreshes every 45s</span></div>',
        unsafe_allow_html=True,
    )

    if live_news_df.empty:
        st.info("No current live articles matched the selected company query.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    for _, article in live_news_df.head(6).iterrows():
        published_at = pd.to_datetime(article["published_at"], errors="coerce")
        timestamp_text = published_at.strftime("%d %b | %H:%M UTC") if pd.notna(published_at) else "Unknown time"
        tag_color = (
            "#45d483"
            if str(article["event_category"]) == "investment"
            else "#ffca57"
            if str(article["event_category"]) == "regulatory"
            else "#ff6262"
        )
        article_url = str(article.get("url", "") or "").strip()
        headline_html = (
            f'<a href="{article_url}" target="_blank" style="color:#ecf2ff; text-decoration:none; font-weight:700;">'
            f'{article["headline"]}</a>'
            if article_url
            else f'<div style="font-weight:700;">{article["headline"]}</div>'
        )
        st.markdown(
            (
                '<div class="news-row">'
                '<div>'
                f'{headline_html}'
                f'<div class="news-meta">{article["source"]} | {timestamp_text} | {article["company"]}</div>'
                '</div>'
                f'<div style="color:{tag_color}; font-weight:700;">{str(article["event_category"]).title()}</div>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)


def get_live_news_for_prediction() -> pd.DataFrame:
    """Load real-time news once and reuse it across dashboard panels."""
    api_key = os.getenv("NEWSAPI_KEY") or os.getenv("NEWSAPI_API_KEY") or st.secrets.get("NEWSAPI_KEY", "")
    if not api_key:
        return pd.DataFrame()

    try:
        selected_ticker = get_selected_ticker()
        return load_realtime_news(api_key=api_key, query=get_news_query(selected_ticker), page_size=10)
    except Exception:
        return pd.DataFrame()


def render_prediction_panel(artifacts: PipelineArtifacts, live_news_df: pd.DataFrame) -> None:
    """Render the interactive event impact prediction panel."""
    st.markdown(
        '<div class="section-card"><div class="section-title"><span>Event Impact Analysis</span><span class="subtle-text">Predict impact from live news</span></div>',
        unsafe_allow_html=True,
    )

    if live_news_df.empty:
        st.info("Live news is required for this panel. Once the NewsAPI feed loads, you can select an article here.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    article_options = [
        f"{row['headline']} | {row['source']} | {row['company']}"
        for _, row in live_news_df.iterrows()
    ]
    selected_option = st.selectbox("Select live news item", article_options)
    selected_row = live_news_df.iloc[article_options.index(selected_option)]

    inferred_company = selected_row["company"] if selected_row["company"] in TRACKED_COMPANIES else "RELIANCE.NS"
    selected_company = st.selectbox(
        "Mapped company",
        list(TRACKED_COMPANIES.keys()),
        index=list(TRACKED_COMPANIES.keys()).index(inferred_company),
        help="If the article is market-wide, you can switch the company before generating the signal.",
    )

    st.markdown(
        f"""
        <div class="insight-box">
            <div class="section-kicker">Selected Live Headline</div>
            <div style="font-size:1.05rem; font-weight:700; line-height:1.5;">{selected_row['headline']}</div>
            <div class="subtle-text" style="margin-top:8px;">{selected_row['source']} | {selected_row['company']} | {str(selected_row['event_category']).title()}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Generate Impact Signal", type="primary"):
        result = predict_market_impact(str(selected_row["headline"]), selected_company, artifacts)
        confidence = float(result["confidence"])
        confidence_pct = confidence * 100
        tone = "#45d483" if result["market_direction"] == "Bullish" else "#ff6262" if result["market_direction"] == "Bearish" else "#ffca57"

        st.markdown(
            f"""
            <div class="insight-box">
                <div class="section-kicker">Detected Event</div>
                <div style="font-size:1.2rem; font-weight:700;">{str(result['event_category']).title()}</div>
                <div class="gauge-wrap">
                    <div class="gauge-track">
                        <div class="gauge-needle" style="left: calc({confidence_pct:.2f}% - 2px);"></div>
                    </div>
                </div>
                <div class="pill">Prediction: <span style="color:{tone}; font-weight:700;">{result['market_direction']}</span></div>
                <div class="pill">Confidence: {confidence_pct:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        probability_df = pd.DataFrame(
            {
                "Direction": list(result["probabilities"].keys()),
                "Probability": list(result["probabilities"].values()),
            }
        ).sort_values("Probability", ascending=False)
        st.bar_chart(probability_df.set_index("Direction"), color="#4da3ff")

    st.markdown("</div>", unsafe_allow_html=True)


def render_stock_chart(artifacts: PipelineArtifacts) -> None:
    """Show the latest closing-price trend for a selected stock."""
    st.markdown(
        '<div class="section-card"><div class="section-title"><span>Price & Trend Chart</span><span class="subtle-text">Live when available</span></div>',
        unsafe_allow_html=True,
    )

    chart_company = get_selected_ticker()
    st.caption(f"Focused chart: {company_display_name(chart_company)}")

    try:
        live_prices_df = load_live_stock_prices()
    except Exception:
        live_prices_df = pd.DataFrame()

    source_df = artifacts.stock_df
    if not live_prices_df.empty and chart_company in set(live_prices_df["company"]):
        source_df = live_prices_df
        st.caption("Live prices refresh every 45 seconds.")
    else:
        st.caption("Showing cached local price history.")

    chart_df = (
        source_df.loc[source_df["company"] == chart_company, ["Date", "Close"]]
        .dropna()
        .sort_values("Date")
        .set_index("Date")
    )
    st.line_chart(chart_df, color="#4da3ff")

    st.markdown("</div>", unsafe_allow_html=True)


def render_latest_news(artifacts: PipelineArtifacts) -> None:
    """Display recent classified headlines."""
    st.markdown(
        '<div class="section-card"><div class="section-title"><span>Latest Classified Events</span><span class="subtle-text">Local training feed</span></div>',
        unsafe_allow_html=True,
    )
    display_df = artifacts.latest_news_df.copy().head(8)
    display_df["date"] = pd.to_datetime(display_df["date"]).dt.strftime("%Y-%m-%d %H:%M")
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_model_metrics(artifacts: PipelineArtifacts) -> None:
    """Summarise model diagnostics and signal risk."""
    st.markdown(
        '<div class="section-card"><div class="section-title"><span>Risk & Signal Insights</span><span class="subtle-text">Model health</span></div>',
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(3)
    metric_columns[0].metric("Impact Accuracy", f"{artifacts.impact_metrics['accuracy']:.2%}")
    metric_columns[1].metric("News Rows", f"{len(artifacts.news_df):,}")
    metric_columns[2].metric("Merged Rows", f"{len(artifacts.merged_df):,}")

    accuracy = float(artifacts.impact_metrics["accuracy"])
    risk_position = min(max((1 - accuracy) * 100, 5), 95)
    risk_text = "Low" if accuracy >= 0.8 else "Moderate" if accuracy >= 0.65 else "Elevated"

    st.markdown(
        f"""
        <div class="insight-box">
            <div class="section-kicker">Risk Gauge</div>
            <div class="gauge-wrap">
                <div class="gauge-track">
                    <div class="gauge-needle" style="left: calc({risk_position:.2f}% - 2px);"></div>
                </div>
            </div>
            <div class="pill">Signal Risk: {risk_text}</div>
            <div class="pill">Model Confidence Base: {accuracy * 100:.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    importance_df = artifacts.impact_metrics["feature_importance"].head(6)
    st.caption("Top drivers behind the RandomForest impact classifier")
    st.dataframe(importance_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    """Render the dashboard."""
    inject_styles()
    if "selected_ticker" not in st.session_state:
        st.session_state["selected_ticker"] = "RELIANCE.NS"

    if st.button("Refresh Live Data"):
        st.cache_data.clear()
        st.rerun()

    try:
        with st.spinner("Loading model cache, market data, and live feeds..."):
            artifacts = load_artifacts()
    except Exception as exc:
        st.error("The dashboard could not finish loading.")
        st.exception(exc)
        return

    snapshot_df = get_price_snapshot(artifacts)
    live_news_df = get_live_news_for_prediction()
    selected_ticker = get_selected_ticker()

    render_header()
    render_top_controls(selected_ticker)
    render_ticker_strip(snapshot_df, selected_ticker)

    left_column, center_column, right_column = st.columns([1.0, 1.18, 1.05], gap="large")

    with left_column:
        render_market_watch(snapshot_df, selected_ticker, live_news_df)
        render_stock_chart(artifacts)
    with center_column:
        render_signal_summary(artifacts, snapshot_df, selected_ticker, live_news_df)
        render_realtime_news_feed(live_news_df, selected_ticker)
        render_latest_news(artifacts)
    with right_column:
        render_prediction_panel(artifacts, live_news_df)
        render_model_metrics(artifacts)


if __name__ == "__main__":
    main()
