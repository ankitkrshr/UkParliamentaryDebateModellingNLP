CRITICAL_WORDS = {
    "fail", "failure", "neglect", "incompetent",
    "unacceptable", "shameful", "broken"
}

SUPPORTIVE_WORDS = {
    "support", "commend", "welcome", "improve",
    "success", "progress", "strong"
}

def get_stance(text):
    text_lower = text.lower()

    critical_hits = sum(word in text_lower for word in CRITICAL_WORDS)
    supportive_hits = sum(word in text_lower for word in SUPPORTIVE_WORDS)

    if critical_hits > supportive_hits:
        return "Critical"
    elif supportive_hits > critical_hits:
        return "Supportive"
    else:
        return "Neutral"

# # stance_analyzer.py
# import spacy
# from transformers import pipeline

# # Load SpaCy for dependency parsing
# nlp = spacy.load("en_core_web_sm")

# # Optional: transformer stance classifier (can be fine-tuned later)
# # stance_model = pipeline("text-classification", model="your-fine-tuned-model")

# # Keyword dictionaries
# CRITICAL_WORDS = {"fail", "failure", "neglect", "incompetent", "unacceptable", "shameful", "broken"}
# SUPPORTIVE_WORDS = {"support", "commend", "welcome", "improve", "success", "progress", "strong"}

# def get_stance(text):
#     """
#     Returns the stance of the speech: Supportive, Critical, or Neutral
#     Combines keyword scoring with negation-aware parsing.
#     """
#     text_lower = text.lower()
#     critical_hits = sum(word in text_lower for word in CRITICAL_WORDS)
#     supportive_hits = sum(word in text_lower for word in SUPPORTIVE_WORDS)

#     # Adjust for negations
#     doc = nlp(text)
#     for token in doc:
#         if token.dep_ == "neg" and token.head.text.lower() in SUPPORTIVE_WORDS:
#             supportive_hits = max(0, supportive_hits - 1)
#         if token.dep_ == "neg" and token.head.text.lower() in CRITICAL_WORDS:
#             critical_hits = max(0, critical_hits - 1)

#     # Optional: add transformer-based stance scoring here in future
#     # result = stance_model(text)[0]
#     # Use transformer result to adjust counts

#     if critical_hits > supportive_hits:
#         return "Critical"
#     elif supportive_hits > critical_hits:
#         return "Supportive"
#     else:
#         return "Neutral"

# # Example usage
# if __name__ == "__main__":
#     text = "I welcome the new proposal, but the government's failure to act is unacceptable."
#     print(get_stance(text))  # Output: Supportive/Critical/Neutral
