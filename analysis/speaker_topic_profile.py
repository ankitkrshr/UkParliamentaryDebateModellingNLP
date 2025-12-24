import pandas as pd
import joblib
from collections import Counter, defaultdict

# ------------------------------
# Load data and models (once)
# ------------------------------

import joblib
from utils.paths import MODELS_DIR,DATASET_DIR
df = pd.read_csv(DATASET_DIR / "ukparl_dataset_macro.csv")

clf = joblib.load(MODELS_DIR / "macro_topic_classifier_smote.pkl")
vectorizer = joblib.load(MODELS_DIR / "macro_tfidf_vectorizer.pkl")

# ------------------------------
# Ensure macro topic exists
# ------------------------------
if "macro_topic" not in df.columns:
    X = vectorizer.transform(df["text"])
    df["macro_topic"] = clf.predict(X)

# ------------------------------
# Build in-memory speaker profiles
# ------------------------------
speaker_topics = defaultdict(Counter)

for _, row in df.iterrows():
    speaker = row["speaker"]
    topic = row["macro_topic"]
    speaker_topics[speaker][topic] += 1


# ======================================================
# ✅ FRONTEND-FRIENDLY FUNCTIONS (THIS IS THE KEY)
# ======================================================

def get_all_speakers():
    """
    Returns list of all speakers (for dropdown)
    """
    return sorted(speaker_topics.keys())


def get_speaker_topic_profile(speaker_name):
    """
    Returns topic distribution for a speaker
    """
    if speaker_name not in speaker_topics:
        return None

    counts = speaker_topics[speaker_name]
    total = sum(counts.values())

    return [
        {
            "topic": topic,
            "count": count,
            "percentage": round(count / total * 100, 2)
        }
        for topic, count in counts.most_common()
    ]


def get_speaker_dominance(speaker_name):
    """
    Returns dominant topic & dominance score
    """
    if speaker_name not in speaker_topics:
        return None

    counts = speaker_topics[speaker_name]
    total = sum(counts.values())
    dominant_topic, dominant_count = counts.most_common(1)[0]

    return {
        "speaker": speaker_name,
        "dominant_topic": dominant_topic,
        "dominance_score": round(dominant_count / total, 2),
        "total_speeches": total
    }


# ------------------------------
# OPTIONAL: CLI test (safe)
# ------------------------------
if __name__ == "__main__":
    sample_speaker = get_all_speakers()[0]

    print("🎤 Speaker:", sample_speaker)
    print("📊 Topic Profile:")
    print(get_speaker_topic_profile(sample_speaker))
    print("🔥 Dominance:")
    print(get_speaker_dominance(sample_speaker))
