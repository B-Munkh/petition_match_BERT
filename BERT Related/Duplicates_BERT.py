import pandas as pd
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import csv

# Load the dataset
df = pd.read_csv("Data/no_duplicates.csv")
title_col = "title" if "title" in df.columns else df.columns[0]
titles = df[title_col].astype(str).tolist()

# Load Mongolian BERT
model_name = "tugstugi/bert-base-mongolian-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Encode titles into embeddings
def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()

embeddings = np.vstack([get_embedding(text) for text in tqdm(titles)])

# Compute cosine similarity matrix
cos_sim = cosine_similarity(embeddings)

# Deduplicate: Keep only one per group above similarity threshold
threshold = 0.90
to_keep = []
seen = set()

for i in range(len(titles)):
    if i in seen:
        continue
    to_keep.append(i)
    duplicates = np.where(cos_sim[i] > threshold)[0]
    seen.update(duplicates)

# Extract and save the deduplicated DataFrame
df_dedup = df.iloc[to_keep]
df_dedup.to_csv("Data/deduplicated.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL)

print(f"Original count: {len(df)} → Deduplicated count: {len(df_dedup)}")
