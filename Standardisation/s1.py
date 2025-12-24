import pandas as pd
import re

# Load CSV safely
df = pd.read_csv(r"C:\Users\sanki\Desktop\UKPD\preprocessing\ukparl_dataset.csv", engine='python')

# 1️⃣ Standardize Dates
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# 2️⃣ Clean Entities
df['entities'] = df['entities'].apply(lambda x: re.sub(r'([a-z])([A-Z])', r'\1, \2', str(x)))
df['entities'] = df['entities'].str.replace(r'\s*,\s*', ', ', regex=True).str.strip(', ')

# 3️⃣ Remove line breaks in text
df['text'] = df['text'].astype(str).str.replace(r'\n+', ' ', regex=True).str.strip()

# 4️⃣ Save cleaned CSV
df.to_csv(r"C:\Users\sanki\Desktop\UKPD\dataset/ukparl_dataset_cleaned.csv", index=False)

print("✅ Data preparation complete!")
print(df[['text','date','entities']].head())
