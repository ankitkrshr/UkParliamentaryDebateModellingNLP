# import pandas as pd
# import joblib
# from collections import defaultdict
# import numpy as np

# from analysis.tone_analyzer import get_tone
# from analysis.stance_analyzer import get_stance

# # ------------------------------
# # Load macro topic model
# # ------------------------------
# from utils.paths import MODELS_DIR, DATASET_DIR

# clf = joblib.load(MODELS_DIR / "macro_topic_classifier_smote.pkl")
# vectorizer = joblib.load(MODELS_DIR / "macro_tfidf_vectorizer.pkl")

# df = pd.read_csv(DATASET_DIR / "ukparl_dataset_macro.csv")

# # ------------------------------
# # Transform text into vectors
# # ------------------------------
# X = vectorizer.transform(df["text"])

# # ------------------------------
# # Predict probabilities instead of hard labels
# # ------------------------------
# probs = clf.predict_proba(X)  # shape: (n_samples, n_topics)
# topics = clf.classes_         # list of topic names

# # ------------------------------
# # Add tone and stance
# # ------------------------------
# df["tone"] = df["text"].apply(get_tone)
# df["stance"] = df["text"].apply(get_stance)

# # ------------------------------
# # Speaker-level aggregation using probabilities
# # ------------------------------
# speaker_profiles = defaultdict(lambda: {
#     "topic_distribution": np.zeros(len(topics)),
#     "tone": defaultdict(int),
#     "stance": defaultdict(int)
# })

# for i, row in df.iterrows():
#     sp = speaker_profiles[row["speaker"]]
#     sp["topic_distribution"] += probs[i]  # sum probabilities across speeches
#     sp["tone"][row["tone"]] += 1
#     sp["stance"][row["stance"]] += 1

# # ------------------------------
# # Normalize topic distributions
# # ------------------------------
# for sp, profile in speaker_profiles.items():
#     total = profile["topic_distribution"].sum()
#     if total > 0:
#         profile["topic_distribution"] = dict(zip(topics, profile["topic_distribution"] / total))
#     else:
#         profile["topic_distribution"] = dict(zip(topics, np.zeros(len(topics))))

# # ===============================
# # FRONTEND-READY FUNCTION
# # ===============================
# def get_speaker_profile(speaker_name):
#     if speaker_name not in speaker_profiles:
#         return None

#     profile = speaker_profiles[speaker_name]
#     total_speeches = sum(profile["tone"].values())  # number of speeches

#     return {
#         "speaker": speaker_name,
#         "total_speeches": total_speeches,
#         "topic_distribution": profile["topic_distribution"],
#         "tone_distribution": profile["tone"],
#         "stance_distribution": profile["stance"]
#     }

# # ------------------------------
# # Example usage
# # ------------------------------
# profile = get_speaker_profile("Ian Lavery")
# print(profile)

import pandas as pd
import joblib
from collections import defaultdict
import numpy as np

from analysis.tone_analyzer import get_tone
from analysis.stance_analyzer import get_stance
from utils.paths import MODELS_DIR, DATASET_DIR

# ------------------------------
# Load macro topic model
# ------------------------------
clf = joblib.load(MODELS_DIR / "macro_topic_classifier_smote.pkl")
vectorizer = joblib.load(MODELS_DIR / "macro_tfidf_vectorizer.pkl")

df = pd.read_csv(DATASET_DIR / "ukparl_dataset_macro.csv")

# ------------------------------
# Transform text into vectors
# ------------------------------
X = vectorizer.transform(df["text"])

# ------------------------------
# Predict probabilities instead of hard labels
# ------------------------------
probs = clf.predict_proba(X)  # shape: (n_samples, n_topics)
topics = clf.classes_         # list of topic names

# ------------------------------
# Optional: Reduce 'Other' dominance
# ------------------------------
OTHER_TOPIC = "Other"
OTHER_THRESHOLD = 0.5  # if a speech has >50% probability for 'Other', redistribute

adjusted_probs = []
for prob in probs:
    if OTHER_TOPIC in topics:
        other_idx = np.where(topics == OTHER_TOPIC)[0][0]
        if prob[other_idx] > OTHER_THRESHOLD:
            # redistribute Other proportionally to remaining topics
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
# Add tone and stance
# ------------------------------
df["tone"] = df["text"].apply(get_tone)
df["stance"] = df["text"].apply(get_stance)

# ------------------------------
# Speaker-level aggregation
# ------------------------------
speaker_profiles = defaultdict(lambda: {
    "topic_distribution": np.zeros(len(topics)),
    "tone": defaultdict(int),
    "stance": defaultdict(int),
    "n_speeches": 0
})

for i, row in df.iterrows():
    sp = speaker_profiles[row["speaker"]]
    sp["topic_distribution"] += probs[i]  # sum probabilities across speeches
    sp["tone"][row["tone"]] += 1
    sp["stance"][row["stance"]] += 1
    sp["n_speeches"] += 1

# ------------------------------
# Normalize topic distributions and convert defaultdicts to dict
# ------------------------------
for sp, profile in speaker_profiles.items():
    total = profile["topic_distribution"].sum()
    if total > 0:
        profile["topic_distribution"] = dict(zip(topics, profile["topic_distribution"] / total))
    else:
        profile["topic_distribution"] = dict(zip(topics, np.zeros(len(topics))))
    
    profile["tone"] = dict(profile["tone"])
    profile["stance"] = dict(profile["stance"])

# ===============================
# FRONTEND-READY FUNCTION
# ===============================
def get_speaker_profile(speaker_name):
    if speaker_name not in speaker_profiles:
        return None

    profile = speaker_profiles[speaker_name]

    return {
        "speaker": speaker_name,
        "total_speeches": profile["n_speeches"],
        "topic_distribution": profile["topic_distribution"],
        "tone_distribution": profile["tone"],
        "stance_distribution": profile["stance"]
    }

# ------------------------------
# Example usage
# ------------------------------
if __name__ == "__main__":
    profile = get_speaker_profile("Ian Lavery")
    print(profile)
