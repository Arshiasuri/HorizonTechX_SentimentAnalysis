import pandas as pd
from textblob import TextBlob

# Load dataset
df = pd.read_csv("reviews.csv")

# Function to analyze sentiment
def analyze_sentiment(review):
    polarity = TextBlob(str(review)).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Predict sentiment
df["Predicted Sentiment"] = df["Review"].apply(analyze_sentiment)

# Display results
print(df)

# Count sentiments
print("\nSentiment Summary:")
print(df["Predicted Sentiment"].value_counts())