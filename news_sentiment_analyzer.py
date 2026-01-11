# ============================================
# News Sentiment Analyzer
# ============================================

import requests
import pandas as pd
import matplotlib.pyplot as plt
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import sys

# Download VADER lexicon (only first time)
nltk.download('vader_lexicon')

# --------------------------------------------
# CONFIGURATION
# --------------------------------------------
API_KEY = "8a8bf012b2464e3b804d75635e656b77"
NEWS_API_URL = "https://newsapi.org/v2/everything"

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()


# --------------------------------------------
# FUNCTION: Fetch news articles
# --------------------------------------------
def fetch_news(topic):
    params = {
        "q": topic,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 20,
        "apiKey": API_KEY
    }

    try:
        response = requests.get(NEWS_API_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data["status"] != "ok" or len(data["articles"]) == 0:
            return None

        return data["articles"]

    except requests.exceptions.RequestException as e:
        print("\n❌ Error fetching news:", e)
        return None


# --------------------------------------------
# FUNCTION: Perform sentiment analysis
# --------------------------------------------
def analyze_sentiment(text):
    scores = sia.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return sentiment, scores["compound"]


# --------------------------------------------
# FUNCTION: Display results
# --------------------------------------------
def display_results(df, topic):
    print("\n" + "=" * 60)
    print(f"NEWS SENTIMENT ANALYSIS FOR TOPIC: {topic.upper()}")
    print("=" * 60)

    # Display table
    print("\n📌 News Headlines & Sentiment:\n")
    print(df[["title", "sentiment", "polarity"]].to_string(index=False))

    # Sentiment counts
    counts = df["sentiment"].value_counts()
    percentages = (counts / len(df)) * 100

    print("\n📊 Sentiment Summary:")
    for sentiment in counts.index:
        print(f"{sentiment}: {counts[sentiment]} articles ({percentages[sentiment]:.2f}%)")

    # Plot bar chart
    plt.figure()
    counts.plot(kind="bar")
    plt.title("Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Articles")
    plt.tight_layout()
    plt.show()

    # Conclusion
    print("\n📝 Conclusion:")
    dominant = counts.idxmax()

    if dominant == "Positive":
        conclusion = "Most of the recent news coverage is positive."
    elif dominant == "Negative":
        conclusion = "The news coverage is largely negative."
    else:
        conclusion = "The sentiment of the news is mixed or neutral."

    print(
        f"{conclusion} This indicates the general public and media tone "
        f"around '{topic}' at present. Such insights are useful for "
        "investors, researchers, policymakers, and individuals who want "
        "to stay informed about public perception and trends."
    )


# --------------------------------------------
# MAIN PROGRAM LOOP
# --------------------------------------------
def main():
    print("\n📢 Welcome to the News Sentiment Analyzer")

    while True:
        topic = input("\nEnter a news topic to analyze (or type 'exit' to quit): ").strip()

        if topic.lower() == "exit":
            print("\n✅ Exiting program. Thank you!")
            sys.exit()

        articles = fetch_news(topic)

        if articles is None:
            print("⚠️ No news found or an error occurred. Try another topic.")
            continue

        # Prepare data
        records = []
        for article in articles:
            title = article.get("title", "")
            description = article.get("description", "")
            text = f"{title}. {description}"

            sentiment, polarity = analyze_sentiment(text)

            records.append({
                "title": title,
                "description": description,
                "sentiment": sentiment,
                "polarity": polarity
            })

        df = pd.DataFrame(records)

        display_results(df, topic)


# --------------------------------------------
# RUN PROGRAM
# --------------------------------------------
if __name__ == "__main__":
    main()
