import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import tweepy
from textblob import TextBlob
import re
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import seaborn as sns

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(page_title="Sentiment Analysis on Gold & USD", layout="wide")

st.title("💰 Sentiment Influence on Gold & USD Prices (10-Year Model)")
st.markdown("""
This app analyzes how **human opinions and sentiments** on social media influence **Gold** and **USD** prices 
over time using data from **Twitter** and **Yahoo Finance**.
""")

# -------------------------------
# SIDEBAR CONFIGURATION
# -------------------------------
st.sidebar.header("🔧 Configuration")
BEARER_TOKEN = st.sidebar.text_input("Enter your Twitter Bearer Token:", type="password")

query_topic = st.sidebar.selectbox("Choose Topic", ["Gold", "USD"])
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2013-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2023-12-31"))

# -------------------------------
# FUNCTIONS
# -------------------------------
def fetch_tweets(query, start_date, end_date, max_results=100):
    """Fetch tweets using Twitter API"""
    try:
        client = tweepy.Client(bearer_token=BEARER_TOKEN)
        tweets_list = []
        for tweet in tweepy.Paginator(client.search_recent_tweets,
                                      query=query,
                                      tweet_fields=['created_at', 'text', 'lang'],
                                      start_time=pd.to_datetime(start_date),
                                      end_time=pd.to_datetime(end_date),
                                      max_results=100).flatten(limit=max_results):
            tweets_list.append([tweet.created_at, tweet.text])
        df = pd.DataFrame(tweets_list, columns=['Date', 'Tweet'])
        return df
    except Exception as e:
        st.warning(f"⚠️ Could not fetch tweets: {e}")
        return pd.DataFrame(columns=['Date', 'Tweet'])

def clean_text(text):
    """Clean tweet text"""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def get_sentiment(text):
    """Compute sentiment polarity"""
    return TextBlob(text).sentiment.polarity

# -------------------------------
# FETCH & ANALYZE TWEETS
# -------------------------------
if st.sidebar.button("📥 Fetch & Analyze Tweets"):
    if not BEARER_TOKEN:
        st.error("Please enter your Twitter Bearer Token first.")
    else:
        st.info(f"Fetching recent tweets for {query_topic} ...")
        query = f"{query_topic} -is:retweet lang:en"
        tweets_df = fetch_tweets(query, start_date, end_date, max_results=500)
        
        if len(tweets_df) > 0:
            st.success(f"✅ Fetched {len(tweets_df)} tweets!")
            tweets_df['Cleaned'] = tweets_df['Tweet'].apply(clean_text)
            tweets_df['Sentiment'] = tweets_df['Cleaned'].apply(get_sentiment)
            tweets_df['Date'] = pd.to_datetime(tweets_df['Date']).dt.date
            sentiment_daily = tweets_df.groupby('Date')['Sentiment'].mean()

            st.subheader(f"📊 Sentiment Trend for {query_topic}")
            st.line_chart(sentiment_daily)

            # Save to session state
            st.session_state[f"{query_topic.lower()}_sentiment"] = sentiment_daily
        else:
            st.warning("No tweets found. Try adjusting the date range or topic.")

# -------------------------------
# FETCH MARKET DATA
# -------------------------------
if st.sidebar.button("💹 Fetch Market Prices"):
    st.info("Fetching price data from Yahoo Finance...")
    if query_topic == "Gold":
        ticker = "GC=F"
    else:
        ticker = "DX-Y.NYB"
    
    data = yf.download(ticker, start=start_date, end=end_date)['Close']
    st.session_state[f"{query_topic.lower()}_prices"] = data
    st.success(f"✅ Downloaded {query_topic} price data successfully!")

    st.subheader(f"💰 {query_topic} Price Chart")
    st.line_chart(data)

# -------------------------------
# MERGE SENTIMENT + PRICES
# -------------------------------
if st.sidebar.button("🔗 Merge & Analyze"):
    try:
        price_data = st.session_state[f"{query_topic.lower()}_prices"]
        sentiment_data = st.session_state[f"{query_topic.lower()}_sentiment"]

        df = pd.DataFrame({'Price': price_data})
        df['Sentiment'] = sentiment_data
        df['Sentiment_Lag1'] = df['Sentiment'].shift(1)
        df.dropna(inplace=True)

        st.subheader("📈 Combined Data Preview")
        st.dataframe(df.head())

        corr = df.corr().loc['Price', 'Sentiment_Lag1']
        st.metric("📊 Sentiment vs Next-Day Price Correlation", f"{corr:.4f}")

        plt.figure(figsize=(12,5))
        sns.lineplot(data=df, x=df.index, y='Price', label='Price', color='blue')
        sns.lineplot(data=df, x=df.index, y='Sentiment_Lag1', label='Sentiment (Lag 1)', color='orange')
        plt.title(f"{query_topic} Price vs Sentiment Trend")
        st.pyplot(plt)

        # Predictive Model
        X = df[['Sentiment_Lag1']]
        y = df['Price']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        model = LinearRegression()
        model.fit(X_train, y_train)
        r2 = model.score(X_test, y_test)

        st.subheader("🤖 Predictive Model Performance")
        st.metric("R² Score", f"{r2:.3f}")
    except KeyError:
        st.error("Please fetch both tweets and market prices first!")

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("""
---
**Developed by:** Data Science Project Team  
**Objective:** Explore the influence of human sentiments on financial markets over 10 years.
""")
