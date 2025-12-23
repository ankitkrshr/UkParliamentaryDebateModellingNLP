# 🏛️ UK Parliamentary Debate Intelligence System

An end-to-end **NLP-powered political intelligence platform** that analyzes UK parliamentary debates to extract **topics, entities, speaker behavior, tone, stance**, and enables **comparative analysis between Members of Parliament (MPs)**.

This project combines **Machine Learning, NLP, and interactive visualization** to transform raw parliamentary speeches into structured political insights.

---

## 🚀 Features

### 🗣️ Speech Analysis
- Macro-topic classification of speeches
- Chunk-wise analysis for long speeches
- Named Entity Recognition (NER)
- Explainable predictions (top contributing TF-IDF terms)

### 👤 Speaker Profiling
- Topic dominance per speaker
- Tone distribution (Positive / Negative / Neutral)
- Stance distribution (Supportive / Opposed / Neutral)
- Aggregated insights across all speeches by an MP

### ⚖️ Speaker Comparison
- Compare two MPs side-by-side
- Topic dominance comparison using charts
- Behavioral and thematic differences

### 📊 Interactive Frontend
- Streamlit-based UI
- Real-time backend integration
- Visual analytics with bar charts

---

## 🧠 Tech Stack

### Backend
- **FastAPI** – REST API
- **Scikit-learn** – Topic classification
- **TF-IDF Vectorization**
- **spaCy** – Named Entity Recognition
- **NLTK** – Sentiment analysis
- **Joblib** – Model persistence

### Frontend
- **Streamlit** – Interactive dashboard
- **Requests** – API communication
- **Pandas** – Data handling
- **Matplotlib / Streamlit Charts**

---

