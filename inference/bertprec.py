import re
from collections import Counter, defaultdict
import spacy
import joblib
from sentence_transformers import SentenceTransformer

# ------------------------------
# Load models
# ------------------------------
clf = joblib.load("../models/topic_classifier_bert_smote.pkl")
bert_model = joblib.load("../models/sentence_bert_model.pkl")
nlp = spacy.load("en_core_web_sm")

MAX_WORDS = 250  # max words per chunk

# ------------------------------
# Robust sentence splitting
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
# Explain long speech predictions
# ------------------------------
def explain_long_speech(text):
    chunks = chunk_text(text)
    embeddings = bert_model.encode(chunks, show_progress_bar=False)
    predictions = clf.predict(embeddings)

    explanation = []
    for i, chunk in enumerate(chunks):
        ents = extract_entities(chunk)
        explanation.append({
            "chunk_id": i + 1,
            "predicted_topic": predictions[i],
            "entities": ents,
            "text_preview": chunk[:200] + "..."
        })

    topic_distribution = Counter(predictions)
    return {
        "overall_topic_distribution": topic_distribution,
        "chunk_explanations": explanation
    }

# ------------------------------
# Test the script
# ------------------------------
if __name__ == "__main__":
    sample_text = """
    Mr Speaker, we must maintain fiscal discipline while supporting businesses.
    The Treasury is working closely with the Bank of England to curb inflation.
    Investment in energy security and transport infrastructure remains vital
    for long-term growth and national resilience.
    """

    result = explain_long_speech(sample_text)

    print("\n🔹 Overall Topic Distribution:")
    print(result["overall_topic_distribution"])

    print("\n🔹 Chunk-wise Explanation:")
    for chunk in result["chunk_explanations"]:
        print(f"\nChunk {chunk['chunk_id']}")
        print("Topic:", chunk["predicted_topic"])
        print("Entities:", chunk["entities"])
