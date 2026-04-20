"""
End-to-end Event-Driven Stock Market Intelligence System.

This module builds a complete workflow for:
1. Fetching stock data from yfinance
2. Loading and preprocessing financial news
3. Training an NLP classifier for event categorisation
4. Merging stock and news data
5. Engineering market-impact features
6. Training a RandomForest impact classifier
7. Predicting the likely market reaction for new headlines

The code is written so it can be used either:
- as a standalone script, or
- as a utility module imported by the Streamlit dashboard.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=FutureWarning)


TRACKED_COMPANIES: Dict[str, List[str]] = {
    "RELIANCE.NS": ["reliance", "ril", "jio"],
    "TCS.NS": ["tcs", "tata consultancy", "tata consultancy services"],
    "INFY.NS": ["infosys", "infy"],
    "HDFCBANK.NS": ["hdfc bank", "hdfcbank", "hdfc"],
}

EVENT_CATEGORIES = [
    "regulatory",
    "legal",
    "investment",
    "governance",
    "geopolitical",
]

EVENT_KEYWORDS: Dict[str, List[str]] = {
    "regulatory": [
        "regulation",
        "regulatory",
        "policy",
        "compliance",
        "rbi",
        "sebi",
        "government approval",
        "ban",
        "tax",
        "tariff",
        "rate cut",
        "rate hike",
    ],
    "legal": [
        "lawsuit",
        "legal",
        "court",
        "judge",
        "settlement",
        "fraud",
        "probe",
        "investigation",
        "penalty",
        "fine",
        "sues",
        "charged",
    ],
    "investment": [
        "investment",
        "investor",
        "funding",
        "stake",
        "acquisition",
        "merger",
        "buyback",
        "capex",
        "expansion",
        "deal",
        "order win",
        "contract",
    ],
    "governance": [
        "board",
        "ceo",
        "cfo",
        "chairman",
        "management",
        "resigns",
        "appoints",
        "leadership",
        "governance",
        "whistleblower",
        "audit",
    ],
    "geopolitical": [
        "war",
        "sanction",
        "china",
        "us",
        "geopolitical",
        "conflict",
        "election",
        "trade war",
        "border",
        "middle east",
        "russia",
        "ukraine",
    ],
}

POSITIVE_IMPACT_WORDS = [
    "investment",
    "expansion",
    "growth",
    "profit",
    "profits",
    "wins",
    "win",
    "contract",
    "acquisition",
    "partnership",
    "approval",
    "surge",
    "beat",
    "strong",
    "upgrade",
    "buyback",
]

NEGATIVE_IMPACT_WORDS = [
    "lawsuit",
    "probe",
    "fraud",
    "penalty",
    "fine",
    "ban",
    "war",
    "conflict",
    "cut",
    "fall",
    "drop",
    "crash",
    "downgrade",
    "resigns",
    "miss",
    "decline",
    "weak",
]

EVENT_BIAS = {
    "investment": 0.75,
    "governance": 0.10,
    "regulatory": -0.20,
    "legal": -0.65,
    "geopolitical": -0.45,
}


@dataclass
class PipelineArtifacts:
    news_df: pd.DataFrame
    stock_df: pd.DataFrame
    merged_df: pd.DataFrame
    latest_news_df: pd.DataFrame
    event_pipeline: Pipeline
    impact_model: RandomForestClassifier
    company_encoder: LabelEncoder
    event_encoder: LabelEncoder
    feature_columns: List[str]
    impact_metrics: Dict[str, object]


def get_stopwords() -> set:
    """Load stopwords, preferring NLTK when available."""
    try:
        from nltk.corpus import stopwords

        try:
            return set(stopwords.words("english"))
        except LookupError:
            return set(ENGLISH_STOP_WORDS)
    except Exception:
        return set(ENGLISH_STOP_WORDS)


STOPWORDS = get_stopwords()


def clean_text(text: str) -> str:
    """Lowercase text, remove punctuation/digits, and strip stopwords."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = [token for token in text.split() if token not in STOPWORDS and len(token) > 2]
    return " ".join(tokens)


def seed_event_category(text: str) -> str:
    """Create weak labels from keyword matches to bootstrap NLP training."""
    scores = keyword_event_scores(text)
    best_category = max(scores, key=scores.get)
    return best_category if scores[best_category] > 0 else "investment"


def contains_keyword(text: str, keyword: str) -> bool:
    """Match keywords using word boundaries to avoid accidental substrings."""
    text = str(text).lower()
    keyword = str(keyword).lower().strip()
    pattern = r"\b" + re.escape(keyword).replace(r"\ ", r"\s+") + r"\b"
    return re.search(pattern, text) is not None


def keyword_event_scores(text: str) -> Dict[str, int]:
    """Return event-category keyword match counts."""
    return {
        category: sum(contains_keyword(text, keyword) for keyword in keywords)
        for category, keywords in EVENT_KEYWORDS.items()
    }


def compute_headline_sentiment(text: str) -> float:
    """Create a lightweight event-impact sentiment score from the headline."""
    positive_hits = sum(contains_keyword(text, word) for word in POSITIVE_IMPACT_WORDS)
    negative_hits = sum(contains_keyword(text, word) for word in NEGATIVE_IMPACT_WORDS)
    return float(positive_hits - negative_hits)


def classify_event_text(text: str, event_pipeline: Optional[Pipeline] = None) -> str:
    """Combine rule-based keyword logic with the trained text classifier."""
    scores = keyword_event_scores(text)
    best_category = max(scores, key=scores.get)
    if scores[best_category] > 0:
        return best_category
    if event_pipeline is None:
        return "investment"
    return event_pipeline.predict([clean_text(text)])[0]


def extract_companies(headline: str) -> List[str]:
    """Map a headline to one or more tracked companies using aliases."""
    normalized = str(headline).lower()
    matches = []
    for ticker, aliases in TRACKED_COMPANIES.items():
        if any(alias in normalized for alias in aliases):
            matches.append(ticker)
    return matches


def load_financial_news(csv_path: str | Path) -> pd.DataFrame:
    """Load and preprocess the financial news CSV."""
    news_df = pd.read_csv(csv_path)
    news_df.columns = [column.strip().lower() for column in news_df.columns]

    if "headline" not in news_df.columns or "date" not in news_df.columns:
        raise ValueError("financial_news.csv must include 'date' and 'headline' columns.")

    news_df["date"] = pd.to_datetime(news_df["date"], errors="coerce", utc=True).dt.tz_localize(None)
    news_df = news_df.dropna(subset=["date", "headline"]).copy()
    news_df["news_date"] = news_df["date"].dt.normalize()
    news_df["clean_headline"] = news_df["headline"].apply(clean_text)
    news_df["event_category"] = news_df["headline"].apply(seed_event_category)
    news_df["headline_sentiment_score"] = news_df["headline"].apply(compute_headline_sentiment)
    news_df["headline_intensity"] = news_df["headline_sentiment_score"].abs()
    news_df["event_bias_score"] = news_df["event_category"].map(EVENT_BIAS).fillna(0.0)
    news_df["matched_companies"] = news_df["headline"].apply(extract_companies)

    # If a story is market-wide and does not mention a specific stock, expand it
    # to each tracked company so the downstream model can still learn.
    expanded_rows: List[dict] = []
    for row in news_df.to_dict("records"):
        companies = row["matched_companies"] or list(TRACKED_COMPANIES.keys())
        for company in companies:
            expanded_row = dict(row)
            expanded_row["company"] = company
            expanded_rows.append(expanded_row)

    expanded_news_df = pd.DataFrame(expanded_rows)
    if "source" not in expanded_news_df.columns:
        expanded_news_df["source"] = "Unknown"
    expanded_news_df["source"] = expanded_news_df["source"].fillna("Unknown")
    return expanded_news_df


def load_local_stock_dataset(csv_path: str | Path = "multi_stock_dataset.csv") -> pd.DataFrame:
    """Load a previously exported local stock dataset for offline/dashboard use."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Local stock dataset not found: {csv_path}")

    stock_df = pd.read_csv(csv_path)
    stock_df["Date"] = pd.to_datetime(stock_df["Date"], errors="coerce")
    stock_df["news_date"] = stock_df["Date"].dt.normalize()
    stock_df = stock_df.sort_values(["company", "Date"]).reset_index(drop=True)
    return stock_df


def fetch_stock_data(
    tickers: Optional[List[str]] = None,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch OHLCV data for tracked stocks and the Nifty index."""
    tickers = tickers or list(TRACKED_COMPANIES.keys())
    downloaded_frames = []

    for ticker in tickers:
        stock_df = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
        if stock_df.empty:
            continue

        if isinstance(stock_df.columns, pd.MultiIndex):
            stock_df.columns = [column[0] for column in stock_df.columns]

        stock_df = stock_df.reset_index()
        stock_df.columns = [str(column).strip() for column in stock_df.columns]
        stock_df["company"] = ticker
        stock_df["Date"] = pd.to_datetime(stock_df["Date"], errors="coerce")
        stock_df["news_date"] = stock_df["Date"].dt.normalize()
        downloaded_frames.append(stock_df)

    if not downloaded_frames:
        raise RuntimeError("No stock data could be downloaded from yfinance.")

    stock_prices = pd.concat(downloaded_frames, ignore_index=True)

    nifty_df = yf.download("^NSEI", period=period, interval=interval, auto_adjust=False, progress=False)
    if not nifty_df.empty:
        if isinstance(nifty_df.columns, pd.MultiIndex):
            nifty_df.columns = [column[0] for column in nifty_df.columns]
        nifty_df = nifty_df.reset_index()
        nifty_df["Date"] = pd.to_datetime(nifty_df["Date"], errors="coerce")
        nifty_df["news_date"] = nifty_df["Date"].dt.normalize()
        nifty_df["nifty_close"] = nifty_df["Close"]
        nifty_df["market_trend"] = nifty_df["Close"].pct_change().fillna(0.0)
        stock_prices = stock_prices.merge(
            nifty_df[["news_date", "nifty_close", "market_trend"]],
            on="news_date",
            how="left",
        )
    else:
        stock_prices["nifty_close"] = np.nan
        stock_prices["market_trend"] = 0.0

    return stock_prices.sort_values(["company", "Date"]).reset_index(drop=True)


def get_stock_data_with_fallback(
    tickers: Optional[List[str]] = None,
    period: str = "1y",
    interval: str = "1d",
    local_csv_path: str | Path = "multi_stock_dataset.csv",
    prefer_local: bool = False,
) -> pd.DataFrame:
    """Prefer fresh yfinance data and fall back to the local multi-stock CSV."""
    if prefer_local and Path(local_csv_path).exists():
        return load_local_stock_dataset(local_csv_path)
    try:
        return fetch_stock_data(tickers=tickers, period=period, interval=interval)
    except Exception:
        return load_local_stock_dataset(local_csv_path)


def export_multi_stock_dataset(
    output_path: str | Path = "multi_stock_dataset.csv",
    tickers: Optional[List[str]] = None,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Download and save a clean multi-stock OHLCV dataset."""
    stock_df = fetch_stock_data(tickers=tickers, period=period, interval=interval)
    stock_df = engineer_features(stock_df)

    export_columns = [
        "Date",
        "company",
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
        "next_day_close",
        "returns",
        "label",
        "volatility",
        "volume_change",
        "daily_return",
        "nifty_close",
        "market_trend",
    ]

    export_df = stock_df.reindex(columns=export_columns)
    output_path = Path(output_path)
    export_df.to_csv(output_path, index=False)
    return export_df


def train_event_classifier(news_df: pd.DataFrame) -> Pipeline:
    """Train TF-IDF + Logistic Regression for event classification."""
    if news_df["event_category"].nunique() < 2:
        raise ValueError("Event classification requires at least two event categories.")

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=3000)),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    model.fit(news_df["clean_headline"], news_df["event_category"])
    return model


def fetch_realtime_financial_news(
    api_key: Optional[str] = None,
    query: Optional[str] = None,
    page_size: int = 10,
) -> pd.DataFrame:
    """Fetch near real-time financial news from NewsAPI.org."""
    api_key = api_key or os.getenv("NEWSAPI_KEY") or os.getenv("e8368eebf3be4a2294988d351b373d8c")
    if not api_key:
        return pd.DataFrame(
            columns=[
                "published_at",
                "headline",
                "source",
                "description",
                "url",
                "image_url",
                "company",
                "event_category",
            ]
        )

    if not query:
        company_terms = ["Reliance", "TCS", "Infosys", "HDFC Bank"]
        query = "(" + " OR ".join(company_terms) + ") AND (stock OR market OR earnings OR investment)"

    session = requests.Session()
    session.trust_env = False
    response = session.get(
        "https://newsapi.org/v2/everything",
        headers={"X-Api-Key": api_key},
        params={
            "q": query,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": min(page_size, 100),
            "searchIn": "title,description",
        },
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "ok":
        raise RuntimeError(payload.get("message", "NewsAPI request failed."))

    articles = []
    for article in payload.get("articles", []):
        headline = article.get("title") or "Untitled"
        matched_companies = extract_companies(headline)
        company = matched_companies[0] if matched_companies else "MARKET"
        articles.append(
            {
                "published_at": pd.to_datetime(article.get("publishedAt"), errors="coerce"),
                "headline": headline,
                "source": (article.get("source") or {}).get("name", "Unknown"),
                "description": article.get("description") or "",
                "url": article.get("url") or "",
                "image_url": article.get("urlToImage") or "",
                "company": company,
                "event_category": seed_event_category(headline),
            }
        )

    realtime_news_df = pd.DataFrame(articles)
    if realtime_news_df.empty:
        return pd.DataFrame(
            columns=[
                "published_at",
                "headline",
                "source",
                "description",
                "url",
                "image_url",
                "company",
                "event_category",
            ]
        )

    realtime_news_df["published_at"] = pd.to_datetime(realtime_news_df["published_at"], errors="coerce")
    return realtime_news_df.sort_values("published_at", ascending=False).reset_index(drop=True)


def fetch_live_stock_data(
    tickers: Optional[List[str]] = None,
    period: str = "5d",
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch recent stock prices for dashboard display without retraining the model."""
    tickers = tickers or list(TRACKED_COMPANIES.keys())
    frames: List[pd.DataFrame] = []

    for ticker in tickers:
        stock_df = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
        if stock_df.empty:
            continue
        if isinstance(stock_df.columns, pd.MultiIndex):
            stock_df.columns = [column[0] for column in stock_df.columns]

        stock_df = stock_df.reset_index()
        stock_df.columns = [str(column).strip() for column in stock_df.columns]
        stock_df["Date"] = pd.to_datetime(stock_df["Date"], errors="coerce")
        stock_df["company"] = ticker
        frames.append(stock_df[["Date", "company", "Open", "High", "Low", "Close", "Adj Close", "Volume"]])

    if not frames:
        return pd.DataFrame(columns=["Date", "company", "Open", "High", "Low", "Close", "Adj Close", "Volume"])

    return pd.concat(frames, ignore_index=True).sort_values(["company", "Date"]).reset_index(drop=True)


def engineer_features(stock_df: pd.DataFrame) -> pd.DataFrame:
    """Create price-based features and directional labels."""
    stock_df = stock_df.copy()
    stock_df = stock_df.sort_values(["company", "Date"]).reset_index(drop=True)

    stock_df["next_day_close"] = stock_df.groupby("company")["Close"].shift(-1)
    stock_df["returns"] = (stock_df["next_day_close"] - stock_df["Close"]) / stock_df["Close"]
    stock_df["label"] = np.select(
        [stock_df["returns"] > 0.01, stock_df["returns"] < -0.01],
        ["Bullish", "Bearish"],
        default="Neutral",
    )
    stock_df["volatility"] = (stock_df["High"] - stock_df["Low"]) / stock_df["Close"].replace(0, np.nan)
    stock_df["volume_change"] = stock_df.groupby("company")["Volume"].pct_change()
    stock_df["daily_return"] = stock_df.groupby("company")["Close"].pct_change()
    return stock_df


def merge_news_and_stock(news_df: pd.DataFrame, stock_df: pd.DataFrame) -> pd.DataFrame:
    """Merge news articles with same-day company stock data."""
    merged_df = news_df.merge(
        stock_df,
        on=["news_date", "company"],
        how="left",
        suffixes=("_news", "_stock"),
    )

    numeric_columns = merged_df.select_dtypes(include=[np.number]).columns
    for column in numeric_columns:
        merged_df[column] = merged_df[column].fillna(merged_df[column].median())

    categorical_fill_columns = ["event_category", "company", "source"]
    for column in categorical_fill_columns:
        if column in merged_df.columns:
            merged_df[column] = merged_df[column].fillna("Unknown")

    merged_df["label"] = merged_df["label"].fillna("Neutral")
    return merged_df


def encode_features(merged_df: pd.DataFrame) -> Tuple[pd.DataFrame, LabelEncoder, LabelEncoder]:
    """Encode company and event categories for tree-based impact prediction."""
    merged_df = merged_df.copy()
    company_encoder = LabelEncoder()
    event_encoder = LabelEncoder()

    company_encoder.fit(sorted(set(merged_df["company"]).union(TRACKED_COMPANIES.keys())))
    event_encoder.fit(sorted(set(merged_df["event_category"]).union(EVENT_CATEGORIES)))

    merged_df["company_encoded"] = company_encoder.transform(merged_df["company"])
    merged_df["event_encoded"] = event_encoder.transform(merged_df["event_category"])

    return merged_df, company_encoder, event_encoder


def train_impact_model(
    merged_df: pd.DataFrame,
) -> Tuple[RandomForestClassifier, Dict[str, object], List[str]]:
    """Train a RandomForest to predict market direction."""
    model_df = merged_df.copy()

    feature_columns = [
        "event_encoded",
        "company_encoded",
        "headline_sentiment_score",
        "headline_intensity",
        "event_bias_score",
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
        "volatility",
        "volume_change",
        "market_trend",
        "nifty_close",
        "daily_return",
    ]

    for column in feature_columns:
        if column not in model_df.columns:
            model_df[column] = np.nan

    X = model_df[feature_columns]
    y = model_df["label"]

    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=feature_columns, index=X.index)

    stratify_target = y if y.nunique() > 1 and y.value_counts().min() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_imputed,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_target,
    )

    impact_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced_subsample",
    )
    impact_model.fit(X_train, y_train)

    y_pred = impact_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred, labels=impact_model.classes_)
    feature_importance = (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance": impact_model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    metrics = {
        "accuracy": accuracy,
        "confusion_matrix": matrix.tolist(),
        "labels": impact_model.classes_.tolist(),
        "feature_importance": feature_importance,
        "imputer": imputer,
    }
    return impact_model, metrics, feature_columns


def prepare_pipeline(
    news_csv_path: str | Path = "financial_news.csv",
    tickers: Optional[List[str]] = None,
    period: str = "1y",
    local_stock_csv: str | Path = "multi_stock_dataset.csv",
    prefer_local_stock: bool = False,
) -> PipelineArtifacts:
    """Run the full training pipeline and return reusable artifacts."""
    news_df = load_financial_news(news_csv_path)
    stock_df = get_stock_data_with_fallback(
        tickers=tickers,
        period=period,
        local_csv_path=local_stock_csv,
        prefer_local=prefer_local_stock,
    )
    required_feature_columns = {"next_day_close", "returns", "label", "volatility", "volume_change", "daily_return"}
    if not required_feature_columns.issubset(stock_df.columns):
        stock_df = engineer_features(stock_df)
    event_pipeline = train_event_classifier(news_df)

    # Refresh event categories using the trained classifier so the downstream
    # model uses a consistent NLP output path.
    news_df = news_df.copy()
    news_df["event_category"] = news_df["headline"].apply(lambda text: classify_event_text(text, event_pipeline))
    news_df["event_bias_score"] = news_df["event_category"].map(EVENT_BIAS).fillna(0.0)

    merged_df = merge_news_and_stock(news_df, stock_df)
    merged_df, company_encoder, event_encoder = encode_features(merged_df)
    impact_model, impact_metrics, feature_columns = train_impact_model(merged_df)

    latest_news_df = (
        news_df.sort_values("date", ascending=False)
        .loc[:, ["date", "headline", "source", "company", "event_category"]]
        .head(20)
        .reset_index(drop=True)
    )

    return PipelineArtifacts(
        news_df=news_df,
        stock_df=stock_df,
        merged_df=merged_df,
        latest_news_df=latest_news_df,
        event_pipeline=event_pipeline,
        impact_model=impact_model,
        company_encoder=company_encoder,
        event_encoder=event_encoder,
        feature_columns=feature_columns,
        impact_metrics=impact_metrics,
    )


def build_prediction_features(
    headline: str,
    company: str,
    artifacts: PipelineArtifacts,
) -> Tuple[str, pd.DataFrame]:
    """Create a single-row feature frame for new headline prediction."""
    clean_headline = clean_text(headline)
    event_category = classify_event_text(headline, artifacts.event_pipeline)
    sentiment_score = compute_headline_sentiment(headline)
    event_bias_score = EVENT_BIAS.get(event_category, 0.0)

    latest_stock_row = (
        artifacts.stock_df[artifacts.stock_df["company"] == company]
        .sort_values("Date")
        .tail(1)
        .copy()
    )
    if latest_stock_row.empty:
        raise ValueError(f"No stock history available for {company}.")

    latest_stock_row["event_encoded"] = artifacts.event_encoder.transform([event_category])[0]
    latest_stock_row["company_encoded"] = artifacts.company_encoder.transform([company])[0]
    latest_stock_row["headline_sentiment_score"] = sentiment_score
    latest_stock_row["headline_intensity"] = abs(sentiment_score)
    latest_stock_row["event_bias_score"] = event_bias_score

    feature_frame = latest_stock_row.reindex(columns=artifacts.feature_columns)
    feature_frame = pd.DataFrame(
        artifacts.impact_metrics["imputer"].transform(feature_frame),
        columns=artifacts.feature_columns,
    )
    return event_category, feature_frame


def predict_market_impact(
    headline: str,
    company: str,
    artifacts: PipelineArtifacts,
) -> Dict[str, object]:
    """Predict event type and market direction for a new headline."""
    event_category, feature_frame = build_prediction_features(headline, company, artifacts)
    prediction = artifacts.impact_model.predict(feature_frame)[0]
    probabilities = artifacts.impact_model.predict_proba(feature_frame)[0]
    model_probability_map = {
        label: float(probability)
        for label, probability in zip(artifacts.impact_model.classes_, probabilities)
    }

    sentiment_score = compute_headline_sentiment(headline)
    event_bias_score = EVENT_BIAS.get(event_category, 0.0)
    combined_score = sentiment_score + event_bias_score
    heuristic_probability_map = {
        "Bullish": max(combined_score, 0.0) + 0.25,
        "Bearish": max(-combined_score, 0.0) + 0.25,
        "Neutral": max(1.0 - abs(combined_score), 0.25),
    }
    heuristic_total = sum(heuristic_probability_map.values())
    heuristic_probability_map = {
        label: value / heuristic_total
        for label, value in heuristic_probability_map.items()
    }

    probability_map = {}
    for label in artifacts.impact_model.classes_:
        probability_map[label] = 0.50 * model_probability_map.get(label, 0.0) + 0.50 * heuristic_probability_map.get(label, 0.0)

    normalized_total = sum(probability_map.values())
    probability_map = {label: value / normalized_total for label, value in probability_map.items()}
    prediction = max(probability_map, key=probability_map.get)

    return {
        "headline": headline,
        "company": company,
        "event_category": event_category,
        "market_direction": prediction,
        "confidence": float(max(probability_map.values())),
        "probabilities": probability_map,
    }


def print_training_summary(artifacts: PipelineArtifacts) -> None:
    """Print the requested model evaluation outputs."""
    metrics = artifacts.impact_metrics
    feature_importance = metrics["feature_importance"]

    print("\n=== Event-Driven Stock Market Intelligence System ===")
    print(f"News records: {len(artifacts.news_df)}")
    print(f"Stock rows: {len(artifacts.stock_df)}")
    print(f"Merged rows: {len(artifacts.merged_df)}")
    print(f"Impact model accuracy: {metrics['accuracy']:.4f}")

    print("\nConfusion Matrix")
    print(pd.DataFrame(metrics["confusion_matrix"], index=metrics["labels"], columns=metrics["labels"]))

    print("\nTop Feature Importances")
    print(feature_importance.head(10).to_string(index=False))


def save_outputs(artifacts: PipelineArtifacts, output_dir: str | Path = "outputs") -> None:
    """Persist merged data and a lightweight report for inspection."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts.latest_news_df.to_csv(output_dir / "latest_news.csv", index=False)
    artifacts.merged_df.to_csv(output_dir / "merged_event_stock_data.csv", index=False)

    report = {
        "accuracy": artifacts.impact_metrics["accuracy"],
        "confusion_matrix": artifacts.impact_metrics["confusion_matrix"],
        "labels": artifacts.impact_metrics["labels"],
        "feature_importance": artifacts.impact_metrics["feature_importance"].to_dict("records"),
    }
    (output_dir / "model_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    """Run the complete pipeline from the command line."""
    export_multi_stock_dataset(output_path="multi_stock_dataset.csv")
    artifacts = prepare_pipeline(news_csv_path="financial_news.csv")
    print_training_summary(artifacts)
    save_outputs(artifacts)

    sample_headline = "Reliance announces a major renewable energy investment and expansion plan"
    sample_prediction = predict_market_impact(sample_headline, "RELIANCE.NS", artifacts)

    print("\nSample Prediction")
    print(json.dumps(sample_prediction, indent=2))
    print("\nOutputs saved under ./outputs")


if __name__ == "__main__":
    main()
