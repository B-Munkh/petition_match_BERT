import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# --- Load your new MiniLM-based embeddings ---
man_df = pd.read_pickle("BERT Data/MAN_with_minilm_embeddings.pkl")
an_df = pd.read_pickle("BERT Data/AN_with_minilm_embeddings.pkl")
petitions_df = pd.read_pickle("BERT Data/petitions_with_minilm_embeddings.pkl")

# --- Add Manifesto source for tracing ---
man_df["Manifesto_Source"] = "MAN"
an_df["Manifesto_Source"] = "AN"

# --- Combine all manifesto entries ---
manifesto_df = pd.concat([man_df, an_df], ignore_index=True)
manifesto_embs = np.vstack(manifesto_df["embedding"].tolist())

# --- Prepare petition embeddings ---
petition_embs = np.vstack(petitions_df["embedding"].tolist())

# --- Set a similarity threshold if desired ---
threshold = 0.6  # MiniLM is more robust; 0.6 is a reasonable default. Adjust as needed.

# --- Match each petition to its best manifesto entry ---
best_matches = []
for i, pet_emb in enumerate(petition_embs):
    sims = cosine_similarity(pet_emb.reshape(1, -1), manifesto_embs)
    best_idx = np.argmax(sims)
    best_score = sims[0, best_idx]
    best_row = manifesto_df.iloc[best_idx]
    
    if best_score >= threshold:
        best_matches.append({
            'Petition_Title': petitions_df.iloc[i].get('Title', ''),
            'Petition_Topic': petitions_df.iloc[i].get('Topic', ''),
            'Petition_Description': petitions_df.iloc[i].get('Description', ''),
            'Matched_Manifesto_Source': best_row["Manifesto_Source"],
            'Matched_Major_Section': best_row.get("Major Section", ''),
            'Matched_Subsection_Number': best_row.get("Subsection Number", ''),
            'Matched_Manifesto_Content': best_row.get("Content", ''),
            'Cosine_Similarity': best_score
        })
    else:
        best_matches.append({
            'Petition_Title': petitions_df.iloc[i].get('Title', ''),
            'Petition_Topic': petitions_df.iloc[i].get('Topic', ''),
            'Petition_Description': petitions_df.iloc[i].get('Description', ''),
            'Matched_Manifesto_Source': 'No Good Match',
            'Matched_Major_Section': '',
            'Matched_Subsection_Number': '',
            'Matched_Manifesto_Content': '',
            'Cosine_Similarity': best_score
        })

# --- Save results ---
out_df = pd.DataFrame(best_matches)
out_df.to_csv("Cluster Data/petitions_matched_to_manifesto_minilm.csv", index=False)
print("✅ Output written to Cluster Data/petitions_matched_to_manifesto_minilm.csv")
