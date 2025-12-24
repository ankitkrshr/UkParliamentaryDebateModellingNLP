import os
import re
import pandas as pd
from collections import Counter

# =========================
# CONFIG
# =========================
ROOT_DIR = r"C:\Users\sanki\Desktop\UKPD\dataset\UKParl-v1.6"
OUTPUT_CSV = "ukparl_dataset.csv"

MAX_WORDS_PER_CHUNK = 200
TOP_K_ENTITIES = 30


# =========================
# HELPERS
# =========================
def read_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


def parse_filename(filename, topic):
    """
    Example:
    Ian_Lavery_Access_to_Jobs_(Disabled_People)_[2_July_2015].txt
    """
    name = filename.replace(".txt", "")

    # Extract date
    date_match = re.search(r"\[(.*?)\]", name)
    date = date_match.group(1) if date_match else "Unknown"

    # Remove date
    name = re.sub(r"\[.*?\]", "", name)

    # Remove topic from filename
    topic_clean = topic.replace("(", "").replace(")", "")
    speaker_part = name.replace(topic, "").strip("_")

    # Convert underscores to spaces
    speaker = speaker_part.replace("_", " ").strip()

    return speaker, date



def split_text(text, max_words):
    """
    Simple regex-based sentence splitting.
    No NLTK dependency.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        words = sent.split()
        if current_len + len(words) <= max_words:
            current_chunk.append(sent)
            current_len += len(words)
        else:
            if current_len > 30:
                chunks.append(" ".join(current_chunk))
            current_chunk = [sent]
            current_len = len(words)

    if current_chunk and current_len > 30:
        chunks.append(" ".join(current_chunk))

    return chunks


def clean_entities(entity_text, top_k):
    entities = entity_text.split()
    entities = [e.replace("_", " ") for e in entities]
    common = Counter(entities).most_common(top_k)
    return ", ".join([e for e, _ in common])


# =========================
# MAIN PIPELINE
# =========================
rows = []
sample_id = 0

for year_folder in os.listdir(ROOT_DIR):
    year_path = os.path.join(ROOT_DIR, year_folder)

    if not os.path.isdir(year_path):
        continue

    print(f"\n📁 Year range: {year_folder}")

    for topic in os.listdir(year_path):
        topic_path = os.path.join(year_path, topic)

        if not os.path.isdir(topic_path):
            continue

        text_dir = os.path.join(topic_path, "text")
        entity_dir = os.path.join(topic_path, "entities")

        if not os.path.isdir(text_dir) or not os.path.isdir(entity_dir):
            print(f"⚠️ Skipping {topic} (missing folders)")
            continue

        print(f"   ▶ Topic: {topic}")

        for file_name in sorted(os.listdir(text_dir)):
            text_file = os.path.join(text_dir, file_name)
            entity_file = os.path.join(entity_dir, file_name)

            if not os.path.isfile(text_file) or not os.path.isfile(entity_file):
                continue

            speaker, date = parse_filename(file_name, topic)

            text = read_file(text_file)
            entities = read_file(entity_file)

            chunks = split_text(text, MAX_WORDS_PER_CHUNK)
            clean_ents = clean_entities(entities, TOP_K_ENTITIES)

            for chunk in chunks:
                rows.append({
                    "id": sample_id,
                    "speaker": speaker,
                    "date": date,
                    "text": chunk,
                    "entities": clean_ents,
                    "label": topic,
                    "year_range": year_folder
                })
                sample_id += 1


# =========================
# SAVE
# =========================
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)

print("\n✅ Dataset creation complete!")
print(f"📄 Saved to: {OUTPUT_CSV}")
print(f"📊 Total samples: {len(df)}")
print(f"🏷️ Total topics: {df['label'].nunique()}")
