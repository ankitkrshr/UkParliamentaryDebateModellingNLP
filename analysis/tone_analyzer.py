from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

nltk.download("vader_lexicon")

sia = SentimentIntensityAnalyzer()

def get_tone(text):
    scores = sia.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.3:
        return "Positive"
    elif compound <= -0.3:
        return "Negative"
    else:
        return "Neutral"

# tone_analyzer.py
# from transformers import pipeline
# import numpy as np

# # Initialize transformer-based sentiment analysis
# sentiment_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2")

# def get_tone(text):
#     """
#     Analyzes the tone of a speech using transformer-based sentiment analysis.
#     Returns: Positive, Neutral, Negative
#     """
#     # Split text into sentences (simple split)
#     sentences = [s.strip() for s in text.split('.') if s.strip()]
    
#     if not sentences:
#         return "Neutral"

#     scores = []
#     for sent in sentences:
#         result = sentiment_model(sent)[0]
#         # POSITIVE = +score, NEGATIVE = -score
#         score = result["score"] if result["label"] == "POSITIVE" else -result["score"]
#         scores.append(score)
    
#     avg_score = np.mean(scores)

#     # Map average score to categories
#     if avg_score >= 0.3:
#         return "Positive"
#     elif avg_score <= -0.3:
#         return "Negative"
#     else:
#         return "Neutral"

# # Example usage
# if __name__ == "__main__":
#     text = "We must support our citizens. The government's failure is unacceptable."
#     print(get_tone(text))  # Output: Positive/Neutral/Negative
