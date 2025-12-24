import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from collections import Counter
from imblearn.over_sampling import SMOTE
from sentence_transformers import SentenceTransformer

# ------------------------------
# Load your dataset
# ------------------------------
df = pd.read_csv("../dataset/ukparl_dataset_cleaned.csv")  # replace with your dataset path
print("Original class distribution:\n", df['label'].value_counts())

# ------------------------------
# Optional: Combine extremely rare classes
# ------------------------------
min_samples = 2
df['label'] = df['label'].apply(lambda x: x if df['label'].value_counts()[x] >= min_samples else 'Other')
print("Class distribution after combining rare classes:\n", df['label'].value_counts())

# ------------------------------
# Split into train/test
# ------------------------------
X = df['text'].tolist()  # replace 'text' with your column
y = df['label'].tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# Encode text with BERT
# ------------------------------
print("Encoding text with Sentence-BERT...")
model = SentenceTransformer('all-MiniLM-L6-v2')
X_train_emb = model.encode(X_train, show_progress_bar=True)
X_test_emb = model.encode(X_test, show_progress_bar=True)

# ------------------------------
# Handle class imbalance with SMOTE
# ------------------------------
label_counts = Counter(y_train)
min_class_size = min(label_counts.values())
k_neighbors = max(1, min_class_size - 1)  # Safe k_neighbors for SMOTE

print(f"Using k_neighbors={k_neighbors} for SMOTE")
smote = SMOTE(k_neighbors=k_neighbors, random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_emb, y_train)

# ------------------------------
# Train classifier
# ------------------------------
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_res, y_train_res)

# ------------------------------
# Evaluate
# ------------------------------
y_pred = clf.predict(X_test_emb)
print("✅ Classification Report with BERT + SMOTE:\n")
print(classification_report(y_test, y_pred))

# ------------------------------
# Save model and BERT embeddings
# ------------------------------
import joblib
joblib.dump(clf, "../models/topic_classifier_bert_smote.pkl")
joblib.dump(model, "../models/sentence_bert_model.pkl")

print("✅ Model saved!")
