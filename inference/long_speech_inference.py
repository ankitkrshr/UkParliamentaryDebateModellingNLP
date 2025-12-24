# # # handles long parliamentary speech
# # import joblib
# # import nltk
# # from nltk.tokenize import sent_tokenize
# # from collections import Counter
# # import nltk

# # nltk.download("punkt")
# # nltk.download("punkt_tab")

# # # Load model
# # clf = joblib.load("../models/topic_classifier_smote.pkl")
# # vectorizer = joblib.load("../models/tfidf_vectorizer.pkl")

# # MAX_WORDS = 250

# # def chunk_text(text):
# #     sentences = sent_tokenize(text)
# #     chunks, current = [], []

# #     for sent in sentences:
# #         current.append(sent)
# #         if len(" ".join(current).split()) >= MAX_WORDS:
# #             chunks.append(" ".join(current))
# #             current = []

# #     if current:
# #         chunks.append(" ".join(current))

# #     return chunks


# # def predict_long_speech(text):
# #     chunks = chunk_text(text)
# #     X = vectorizer.transform(chunks)
# #     predictions = clf.predict(X)

# #     return Counter(predictions).most_common(5)


# # if __name__ == "__main__":
# #     sample_text = "mr speaker we must remain steadfast in our commitment to fiscal discipline and economic stability as we navigate global pressures our focus is on lowering inflation while protecting the most vulnerable and driving growth through targeted business investment we refuse to burden future generations with reckless borrowing and instead choose the path of responsibility to secure the long-term prosperity of the united kingdom."
# #     print(predict_long_speech(sample_text))

# import joblib
# import re
# import spacy
# from collections import Counter, defaultdict

# # ------------------------------
# # Load models
# # ------------------------------
# import joblib
# from utils.paths import MODELS_DIR

# clf = joblib.load(MODELS_DIR / "macro_topic_classifier_smote.pkl")
# vectorizer = joblib.load(MODELS_DIR / "macro_tfidf_vectorizer.pkl")

# nlp = spacy.load("en_core_web_sm")

# MAX_WORDS = 250

# # ------------------------------
# # Sentence splitting (robust)
# # ------------------------------
# def split_sentences(text):
#     return re.split(r'(?<=[.!?])\s+', text.strip())

# # ------------------------------
# # Chunk long speeches
# # ------------------------------
# def chunk_text(text):
#     sentences = split_sentences(text)
#     chunks, current = [], []

#     for sent in sentences:
#         current.append(sent)
#         if len(" ".join(current).split()) >= MAX_WORDS:
#             chunks.append(" ".join(current))
#             current = []

#     if current:
#         chunks.append(" ".join(current))

#     return chunks

# # ------------------------------
# # Extract named entities
# # ------------------------------
# def extract_entities(text):
#     doc = nlp(text)
#     entities = defaultdict(list)

#     for ent in doc.ents:
#         entities[ent.label_].append(ent.text)

#     return dict(entities)

# # ------------------------------
# # Explain long speech prediction
# # ------------------------------
# def explain_long_speech(text):
#     chunks = chunk_text(text)
#     X = vectorizer.transform(chunks)
#     predictions = clf.predict(X)

#     explanation = []

#     for i, chunk in enumerate(chunks):
#         ents = extract_entities(chunk)

#         explanation.append({
#             "chunk_id": i + 1,
#             "predicted_topic": predictions[i],
#             "entities": ents,
#             "text_preview": chunk[:200] + "..."
#         })

#     topic_distribution = dict(Counter(predictions))

#     return {
#         "overall_topic_distribution": topic_distribution,
#         "chunk_explanations": explanation
#     }

# # ------------------------------
# # Test
# # ------------------------------
# if __name__ == "__main__":
#     sample_text = """
#     Mr Speaker, we must maintain fiscal discipline while supporting businesses.
#     The Treasury is working closely with the Bank of England to curb inflation.
#     Investment in energy security and transport infrastructure remains vital
#     for long-term growth and national resilience.
#     """

#     result = explain_long_speech(sample_text)

#     print("\n🔹 Overall Topic Distribution:")
#     print(result["overall_topic_distribution"])

#     print("\n🔹 Chunk-wise Explanation:")
#     for chunk in result["chunk_explanations"]:
#         print(f"\nChunk {chunk['chunk_id']}")
#         print("Topic:", chunk["predicted_topic"])
#         print("Entities:", chunk["entities"])


import joblib
import re
import spacy
import numpy as np
from collections import Counter, defaultdict
from utils.paths import MODELS_DIR

# ------------------------------
# Load models
# ------------------------------
clf = joblib.load(MODELS_DIR / "macro_topic_classifier_smote.pkl")
vectorizer = joblib.load(MODELS_DIR / "macro_tfidf_vectorizer.pkl")
nlp = spacy.load("en_core_web_sm")

MAX_WORDS = 250
OTHER_TOPIC = "Other"
OTHER_THRESHOLD = 0.5  # redistribute Other if >50%

# ------------------------------
# Sentence splitting (robust)
# ------------------------------
def split_sentences(text):
    return re.split(r'(?<=[.!?])\s+', text.strip())

# ------------------------------
# Chunk long speeches
# ------------------------------
def chunk_text(text):
    sentences = split_sentences(text)
    chunks, current = [], []

    for sent in sentences:
        current.append(sent)
        if len(" ".join(current).split()) >= MAX_WORDS:
            chunks.append(" ".join(current))
            current = []

    if current:
        chunks.append(" ".join(current))

    return chunks

# ------------------------------
# Extract named entities
# ------------------------------
def extract_entities(text):
    doc = nlp(text)
    entities = defaultdict(list)
    for ent in doc.ents:
        entities[ent.label_].append(ent.text)
    return dict(entities)

# ------------------------------
# Explain long speech prediction
# ------------------------------
def explain_long_speech(text):
    chunks = chunk_text(text)
    X = vectorizer.transform(chunks)
    probs = clf.predict_proba(X)
    topics = clf.classes_

    # ------------------------------
    # Reduce 'Other' dominance
    # ------------------------------
    adjusted_probs = []
    for prob in probs:
        if OTHER_TOPIC in topics:
            other_idx = np.where(topics == OTHER_TOPIC)[0][0]
            if prob[other_idx] > OTHER_THRESHOLD:
                prob_no_other = prob.copy()
                prob_no_other[other_idx] = 0
                if prob_no_other.sum() > 0:
                    prob_no_other /= prob_no_other.sum()
                adjusted_probs.append(prob_no_other)
            else:
                adjusted_probs.append(prob)
        else:
            adjusted_probs.append(prob)
    probs = np.array(adjusted_probs)

    # ------------------------------
    # Chunk-wise prediction
    # ------------------------------
    explanation = []
    predicted_topics = []

    for i, chunk in enumerate(chunks):
        chunk_probs = probs[i]
        pred_idx = chunk_probs.argmax()
        pred_topic = topics[pred_idx]
        predicted_topics.append(pred_topic)
        ents = extract_entities(chunk)

        explanation.append({
            "chunk_id": i + 1,
            "predicted_topic": pred_topic,
            "entities": ents,
            "text_preview": chunk[:200] + "..."
        })

    # ------------------------------
    # Aggregate overall topic distribution
    # ------------------------------
    topic_distribution = dict(Counter(predicted_topics))

    return {
        "overall_topic_distribution": topic_distribution,
        "chunk_explanations": explanation
    }

# ------------------------------
# Test
# ------------------------------
if __name__ == "__main__":
    sample_text = """
    Mr Speaker, we must maintain fiscal discipline while supporting businesses.
    The Treasury is working closely with the Bank of England to curb inflation.
    Investment in energy security and transport infrastructure remains vital
    for long-term growth and national resilience.
    """
    result = explain_long_speech(sample_text)
    print(result)
