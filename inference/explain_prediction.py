# import joblib
# import numpy as np
# import pandas as pd

# # ------------------------------
# # Load model and vectorizer
# # ------------------------------
# import joblib
# from utils.paths import MODELS_DIR

# clf = joblib.load(MODELS_DIR / "macro_topic_classifier_smote.pkl")
# vectorizer = joblib.load(MODELS_DIR / "macro_tfidf_vectorizer.pkl")

# feature_names = np.array(vectorizer.get_feature_names_out())

# def explain_prediction(text, top_k=10):
#     """
#     Returns predicted macro topic and top contributing words
#     """
#     X = vectorizer.transform([text])
#     pred = clf.predict(X)[0]

#     # Get coefficients for predicted class
#     class_index = list(clf.classes_).index(pred)
#     coef = clf.coef_[class_index]

#     # Contribution = tfidf * coefficient
#     contributions = X.toarray()[0] * coef
#     top_indices = contributions.argsort()[-top_k:][::-1]

#     top_terms = feature_names[top_indices]
#     top_scores = contributions[top_indices]

#     explanation = list(zip(top_terms, top_scores))

#     return {
#     "predicted_topic": pred,
#     "top_terms": [
#         {"term": word, "score": float(score)}
#         for word, score in explanation
#     ]
# }


# # ------------------------------
# # Example usage
# # ------------------------------
# # sample_text = """
# # The Government must ensure proper funding for hospitals and improve mental health services.
# # """

# # topic, explanation = explain_prediction(sample_text)

# # print(f"\n🟢 Predicted Macro Topic: {topic}\n")
# # print("🔍 Top contributing terms:")
# # for word, score in explanation:
# #     print(f"{word:<30} {score:.4f}")

import joblib
import numpy as np
from utils.paths import MODELS_DIR

# ------------------------------
# Load model and vectorizer
# ------------------------------
clf = joblib.load(MODELS_DIR / "macro_topic_classifier_smote.pkl")
# clf = joblib.load(MODELS_DIR / "sentence_bert_model.pkl")
vectorizer = joblib.load(MODELS_DIR / "macro_tfidf_vectorizer.pkl")
# vectorizer = joblib.load(MODELS_DIR / "topic_classifier_bert_smote.pkl")

feature_names = np.array(vectorizer.get_feature_names_out())
OTHER_TOPIC = "Other"
OTHER_THRESHOLD = 0.5  # optional redistribution threshold

def explain_prediction(text, top_k=10):
    """
    Returns predicted macro topic and top contributing words
    """
    X = vectorizer.transform([text])
    probs = clf.predict_proba(X)[0]
    topics = clf.classes_

    # ------------------------------
    # Reduce 'Other' dominance
    # ------------------------------
    if OTHER_TOPIC in topics:
        other_idx = list(topics).index(OTHER_TOPIC)
        if probs[other_idx] > OTHER_THRESHOLD:
            probs_no_other = probs.copy()
            probs_no_other[other_idx] = 0
            if probs_no_other.sum() > 0:
                probs_no_other /= probs_no_other.sum()
            probs = probs_no_other

    # ------------------------------
    # Predicted topic
    # ------------------------------
    pred_idx = probs.argmax()
    pred = topics[pred_idx]

    # ------------------------------
    # Top contributing terms
    # ------------------------------
    class_index = list(clf.classes_).index(pred)
    coef = clf.coef_[class_index]
    contributions = X.toarray()[0] * coef
    top_indices = contributions.argsort()[-top_k:][::-1]

    top_terms = feature_names[top_indices]
    top_scores = contributions[top_indices]

    explanation = list(zip(top_terms, top_scores))

    return {
        "predicted_topic": pred,
        "top_terms": [
            {"term": word, "score": float(score)}
            for word, score in explanation
        ]
    }

# ------------------------------
# Test
# ------------------------------
if __name__ == "__main__":
    text = "We need to invest in renewable energy and strengthen national security."
    print(explain_prediction(text))
