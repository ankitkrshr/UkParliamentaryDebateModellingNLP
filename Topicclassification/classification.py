# classification_smote_auto.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
import joblib

# ------------------------------
# 1️⃣ Load cleaned CSV
# ------------------------------
df = pd.read_csv(r"../dataset/ukparl_dataset_cleaned.csv")

# ------------------------------
# 2️⃣ Remove extremely rare classes (optional)
# ------------------------------
counts = df['label'].value_counts()
df = df[df['label'].isin(counts[counts >= 2].index)]

# ------------------------------
# 3️⃣ Features and labels
# ------------------------------
X = df['text']
y = df['label']

# ------------------------------
# 4️⃣ Train/test split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# 5️⃣ TF-IDF Vectorization
# ------------------------------
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ------------------------------
# 6️⃣ Apply SMOTE with automatic k_neighbors
# ------------------------------
min_class_size = y_train.value_counts().min()
k_neighbors = max(1, min_class_size - 1)  # ensures SMOTE won't crash
print(f"Using k_neighbors={k_neighbors} for SMOTE (min class size: {min_class_size})")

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
print("✅ Classification Report with SMOTE:")
print(classification_report(y_test, y_pred, zero_division=0))

# ------------------------------
# 9️⃣ Save model and vectorizer
# ------------------------------
joblib.dump(clf, "../models/topic_classifier_smote.pkl")
joblib.dump(vectorizer, "../models/tfidf_vectorizer.pkl")

print("✅ Model and vectorizer saved to ../models/")
