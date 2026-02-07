import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import os

# --- Setup Mongolian BERT model ---
model_name = "tugstugi/bert-base-mongolian-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# --- Embedding function for one row ---
def get_embedding(text):
    try:
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            return outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
    except Exception as e:
        print(f"Embedding failed for: {text[:80]} ... Error: {e}")
        return None

# --- General embedding pipeline for any CSV ---
def embed_csv(input_csv, output_pkl, text_col):
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} rows from {input_csv}")
    texts = df[text_col].astype(str).fillna("").tolist()
    embeddings = []
    for t in tqdm(texts, desc=f"Embedding [{os.path.basename(input_csv)}]"):
        emb = get_embedding(t)
        embeddings.append(emb)
    # Drop rows where embedding failed (None)
    valid_mask = [e is not None for e in embeddings]
    df = df[valid_mask].reset_index(drop=True)
    embeddings = [e for e in embeddings if e is not None]
    embedding_matrix = np.vstack(embeddings)
    df["embedding"] = embeddings
    # Save
    npy_path = output_pkl.replace(".pkl", ".npy")
    np.save(npy_path, embedding_matrix)
    df.to_pickle(output_pkl)
    print(f"✅ Saved: {npy_path} and {output_pkl} ({len(df)} rows)")

# --- Embed MANIFESTO: MAN ---
embed_csv(
    input_csv="Data/MAN_manifesto_cleaned.csv",
    output_pkl="BERT Data/MAN_with_embeddings.pkl",
    text_col="Content"
)

# --- Embed MANIFESTO: AN ---
embed_csv(
    input_csv="Data/AN_manifesto_cleaned.csv",
    output_pkl="BERT Data/AN_with_embeddings.pkl",
    text_col="Content"
)

# --- Embed PETITIONS (or deduplicated file) ---
embed_csv(
    input_csv="Data/deduplicated.csv",
    output_pkl="BERT Data/petitions_with_embeddings.pkl",
    text_col="Description"   # Change to "Content" if needed!
)
