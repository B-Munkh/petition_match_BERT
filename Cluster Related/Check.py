import pandas as pd
import numpy as np

files = [
    ("BERT Data/AN_with_embeddings.pkl", "AN"),
    ("BERT Data/MAN_with_embeddings.pkl", "MAN"),
    ("BERT Data/petitions_with_embeddings.pkl", "Petitions")
]

for fname, label in files:
    print(f"\n--- {label} ({fname}) ---")
    try:
        df = pd.read_pickle(fname)
        print(f"Rows: {len(df)}")
        print("Columns:", list(df.columns))
        if 'embedding' in df.columns:
            valid_mask = df['embedding'].apply(lambda x: isinstance(x, np.ndarray) and x.size > 0)
            n_valid = valid_mask.sum()
            print(f"Valid embeddings: {n_valid} / {len(df)}")
            print("Types:", df['embedding'].apply(lambda x: type(x)).value_counts())
            if n_valid > 0:
                sample = df['embedding'][valid_mask].iloc[0]
                print("Sample embedding shape:", sample.shape)
                print("Sample embedding (first 5):", sample[:5])
        else:
            print("❌ No 'embedding' column present!")
    except Exception as e:
        print(f"❌ Error reading file: {e}")
