# macro_classification_smote.py

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE

# ------------------------------
# 1️⃣ Load dataset
# ------------------------------
df = pd.read_csv("../dataset/ukparl_dataset_cleaned.csv")

# ------------------------------
# 2️⃣ Macro topic mapping
# ------------------------------
macro_map = {
    "Economy_Finance": [
        "The_Economy", "Budget_Resolutions_and_Economic_Situation",
        "SMEs", "Local_Government_Funding", "Low_Pay",
        "Corporate_Economic_Crime"
    ],
    "Energy_Environment": [
        "UK_Energy_Market", "Oil_and_Gas", "Flood_Defences",
        "Flood_Defence_Schemes", "Biomass_Energy"
    ],
    "Health_Social_Care": [
        "NHS_Financial_Performance", "Mental_Health_(Higher_Education_Institutions)",
        "Homelessness", "Non-hospital_Care"
    ],
    "Education_Youth": [
        "Failing_Schools", "School_Places_Chelmsford",
        "Secondary_School_Pupils_(Kettering)"
    ],
    "Employment_Welfare": [
        "Access_to_Jobs_(Disabled_People)", "Disabilities_Employment_Gap",
        "Benefit_Overpayments"
    ],
    "Defence_Foreign_Affairs": [
        "Military_Assistance_(Ukraine)", "Reserve_Forces",
        "Type_26_Frigates", "Syria_Russian_Redeployment_and_the_Peace_Process"
    ],
    "Governance_Law": [
        "Energy_Bill_[Lords]", "English_Votes_on_English_Laws",
        "European_Union_(Approvals)_Bill_[Lords]"
    ],
    "Transport_Infrastructure": [
        "Southeastern_Train_Services", "Stockton_to_Darlington_Railway",
        "Tyne_and_Wear_Metro"
    ],
    "International_Humanitarian": [
        "Refugee_Crisis", "Syrian_Refugees_Resettlement",
        "Humanitarian_Crisis_in_the_Mediterranean_and_Europe"
    ]
}

def assign_macro(label):
    for macro, topics in macro_map.items():
        if label in topics:
            return macro
    return "Other"

df["macro_label"] = df["label"].apply(assign_macro)

# ------------------------------
# 3️⃣ Features & labels
# ------------------------------
X = df["text"]
y = df["macro_label"]

# ------------------------------
# 4️⃣ Train/test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------
# 5️⃣ TF-IDF
# ------------------------------
vectorizer = TfidfVectorizer(
    max_features=12000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ------------------------------
# 6️⃣ SMOTE (auto k)
# ------------------------------
min_class_size = y_train.value_counts().min()
k_neighbors = max(1, min_class_size - 1)

print(f"Using k_neighbors={k_neighbors} for SMOTE")

smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
X_train_res, y_train_res = smote.fit_resample(X_train_tfidf, y_train)

# ------------------------------
# 7️⃣ Train classifier
# ------------------------------
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_res, y_train_res)

# ------------------------------
# 8️⃣ Evaluate
# ------------------------------
y_pred = clf.predict(X_test_tfidf)

print("\n✅ Macro Topic Classification Report (with SMOTE)\n")
print(classification_report(y_test, y_pred, zero_division=0))

# ------------------------------
# 9️⃣ Save model
# ------------------------------
joblib.dump(clf, "../models/macro_topic_classifier_smote.pkl")
joblib.dump(vectorizer, "../models/macro_tfidf_vectorizer.pkl")

print("\n✅ Macro topic model saved")
