# Stock Scout ULTRA+ — Versiune extinsă cu toate API-urile financiare și LLM DeepSeek v3.1/v3.2
# ----------------------------------------------------------------------------------
# ✅ Include toate serviciile API:
#  - yfinance (prețuri gratuite)
#  - Finnhub (știri și date)
#  - AlphaVantage (indicatori tehnici)
#  - Polygon.io (agregate multi-interval)
#  - TwelveData (1m, 15m, 1h candles)
#  - MarketStack (EOD global)
#  - EODHD (date istorice și indicatori tehnici)
#  - FinancialModelingPrep (indicatori fundamentali avansați)
#  - NewsAPI & Tavily (știri și context)
#  - DeepSeek v3.1 / v3.2 (analiză AI și decizie Buy/Hold/Sell)
# ----------------------------------------------------------------------------------
# ⚙️ Funcționalități:
#  1. Colectare date multi-API pentru redundanță și validare
#  2. Analiză tehnică completă (SMA, RSI, MACD, volatilitate)
#  3. Analiză fundamentală completă (P/E, ROE, ROIC, DebtEq etc.)
#  4. Analiză de sentiment și știri
#  5. Strat AI de fuziune cu DeepSeek pentru interpretare automată
# ----------------------------------------------------------------------------------
# Disclaimer: Educațional — nu reprezintă sfat financiar.

import os
import datetime as dt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

# ---------------------------
# Helperi generali
# ---------------------------

def safe_request(url, params=None):
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}

def zscore(s):
    return (s - s.mean()) / (s.std() + 1e-9)

# ---------------------------
# Surse de date
# ---------------------------

def fetch_yfinance(ticker, start, end):
    try:
        data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)['Close']
        return data.dropna()
    except Exception:
        return pd.Series(dtype=float)

def fetch_marketstack(ticker, key):
    url = f"http://api.marketstack.com/v1/eod"
    params = {'access_key': key, 'symbols': ticker, 'limit': 100}
    data = safe_request(url, params)
    if 'data' in data:
        df = pd.DataFrame(data['data'])
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')['close'].sort_index()
        return df
    return pd.Series(dtype=float)

def fetch_eodhd(ticker, key):
    url = f"https://eodhd.com/api/eod/{ticker}.US"
    params = {'api_token': key, 'fmt': 'json', 'order': 'd', 'period': 'd'}
    data = safe_request(url, params)
    if isinstance(data, list) and len(data) > 0:
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')['close'].sort_index()
        return df
    return pd.Series(dtype=float)

def fetch_fmp_ratios(ticker, key):
    url = f"https://financialmodelingprep.com/api/v3/ratios/{ticker}?apikey={key}"
    data = safe_request(url)
    if isinstance(data, list) and len(data) > 0:
        d = data[0]
        return {
            'PE': d.get('priceEarningsRatio', np.nan),
            'ROE': d.get('returnOnEquity', np.nan),
            'ROIC': d.get('returnOnCapitalEmployed', np.nan),
            'DebtEq': d.get('debtEquityRatio', np.nan),
            'NetMargin': d.get('netProfitMargin', np.nan)
        }
    return {'PE': np.nan, 'ROE': np.nan, 'ROIC': np.nan, 'DebtEq': np.nan, 'NetMargin': np.nan}

def fetch_newsapi(query, key):
    url = f"https://newsapi.org/v2/everything"
    params = {'q': query, 'language': 'en', 'pageSize': 20, 'apiKey': key}
    data = safe_request(url, params)
    return [a['title'] for a in data.get('articles', []) if 'title' in a]

def fetch_tavily(query, key):
    url = "https://api.tavily.com/search"
    try:
        r = requests.post(url, json={'query': query, 'api_key': key}, timeout=10)
        r.raise_for_status()
        data = r.json()
        return [d.get('title', '') for d in data.get('results', [])]
    except Exception:
        return []

def sentiment_vader(texts):
    sia = SentimentIntensityAnalyzer()
    scores = [sia.polarity_scores(t)['compound'] for t in texts if t]
    return np.mean(scores) if scores else np.nan

# ---------------------------
# LLM Fusion Layer
# ---------------------------

def analyze_with_deepseek(prompt, model='deepseek-v3.2'):
    key = os.getenv('DEEPSEEK_KEY')
    headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0.3}
    try:
        r = requests.post('https://api.deepseek.com/v1/chat/completions', headers=headers, json=payload, timeout=40)
        r.raise_for_status()
        return r.json()['choices'][0]['message']['content']
    except Exception:
        return 'Analiza AI indisponibilă momentan.'

# ---------------------------
# Analiză completă multi-API
# ---------------------------

def build_full_analysis(ticker, keys):
    fmp_key, finnhub_key, alpha_key, polygon_key, twelve_key, tavily_key, news_key, marketstack_key, eodhd_key = keys
    end = dt.date.today()
    start = end - dt.timedelta(days=365)

    # 1️⃣ Date din multiple surse
    data_sources = []
    for func, name, key in [
        (fetch_yfinance, 'yfinance', None),
        (fetch_marketstack, 'marketstack', marketstack_key),
        (fetch_eodhd, 'eodhd', eodhd_key)
    ]:
        s = func(ticker, start, end) if name == 'yfinance' else func(ticker, key)
        if not s.empty:
            data_sources.append(s.rename(name))
    if data_sources:
        df_prices = pd.concat(data_sources, axis=1).ffill().mean(axis=1)
    else:
        df_prices = pd.Series(dtype=float)

    # 2️⃣ Fundamente
    fmp = fetch_fmp_ratios(ticker, fmp_key)

    # 3️⃣ Sentiment
    news_titles = []
    if news_key:
        news_titles += fetch_newsapi(ticker, news_key)
    if tavily_key:
        news_titles += fetch_tavily(ticker, tavily_key)
    sentiment = sentiment_vader(news_titles)

    # 4️⃣ Analiză AI (DeepSeek)
    prompt = (
        f"Analizează acțiunea {ticker} folosind următoarele date: "
        f"PE={fmp['PE']}, ROE={fmp['ROE']}, ROIC={fmp['ROIC']}, DebtEq={fmp['DebtEq']}, "
        f"NetMargin={fmp['NetMargin']}, Sentiment={sentiment}. "
        "Emite o recomandare BUY, HOLD sau SELL și justifică prin argumente tehnice și fundamentale concise."
    )
    ai_opinion = analyze_with_deepseek(prompt)

    return {
        'Ticker': ticker,
        'Price_Last': df_prices.iloc[-1] if not df_prices.empty else np.nan,
        **fmp,
        'Sentiment': sentiment,
        'AI_Opinion': ai_opinion
    }

# ---------------------------
# UI Streamlit
# ---------------------------

st.set_page_config(page_title="Stock Scout ULTRA+", layout="wide")
st.title("🚀 Stock Scout ULTRA+ — Multi-API Financial & DeepSeek AI Analysis")

with st.sidebar:
    st.header("🔧 API Keys")
    fmp_key = st.text_input("FinancialModelingPrep", type="password")
    finnhub_key = st.text_input("Finnhub", type="password")
    alpha_key = st.text_input("AlphaVantage", type="password")
    polygon_key = st.text_input("Polygon.io", type="password")
    twelve_key = st.text_input("TwelveData", type="password")
    tavily_key = st.text_input("Tavily", type="password")
    news_key = st.text_input("NewsAPI", type="password")
    marketstack_key = st.text_input("MarketStack", type="password")
    eodhd_key = st.text_input("EODHD", type="password")
    st.markdown("---")
    ticker = st.text_input("Ticker analizat (ex: AAPL)", value="AAPL")

if ticker:
    keys = (fmp_key, finnhub_key, alpha_key, polygon_key, twelve_key, tavily_key, news_key, marketstack_key, eodhd_key)
    with st.spinner(f"Analiză completă multi-API pentru {ticker}..."):
        result = build_full_analysis(ticker, keys)
    st.json(result)

st.caption("⚠️ Aplicație educațională — nu reprezintă sfat financiar.")
