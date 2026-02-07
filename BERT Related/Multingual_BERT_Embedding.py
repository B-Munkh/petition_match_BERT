import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# ---- Set up model ----
model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(model_name)

# ---- Function to embed texts ----
def get_embeddings(texts, batch_size=32):
    # SentenceTransformer handles batching internally
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True)

# ---- Helper to embed one file and save ----
def embed_csv(input_csv, output_pkl, text_col):
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} rows from {input_csv}")
    texts = df[text_col].astype(str).fillna("").tolist()
    embs = get_embeddings(texts)
    df['embedding'] = list(embs)
    df.to_pickle(output_pkl)
    print(f"Saved embeddings to {output_pkl}")

# ---- Manifesto: AN ----
embed_csv(
    input_csv="Data/AN_manifesto_cleaned.csv",
    output_pkl="BERT Data/AN_with_minilm_embeddings.pkl",
    text_col="Content"  # <-- update if your text column name is different!
)

# ---- Manifesto: MAN ----
embed_csv(
    input_csv="Data/MAN_manifesto_cleaned.csv",
    output_pkl="BERT Data/MAN_with_minilm_embeddings.pkl",
    text_col="Content"
)

# ---- Deduplicated/ Petitions ----
embed_csv(
    input_csv="Data/deduplicated.csv",
    output_pkl="BERT Data/petitions_with_minilm_embeddings.pkl",
    text_col="Description"  # Or "Content" or the relevant column in deduplicated.csv
)
