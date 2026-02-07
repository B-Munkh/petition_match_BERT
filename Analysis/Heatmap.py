import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

# --- Load Data ---
man_df = pd.read_pickle("BERT Data/MAN_with_minilm_embeddings.pkl")
an_df = pd.read_pickle("BERT Data/AN_with_minilm_embeddings.pkl")
petitions_df = pd.read_pickle("BERT Data/petitions_with_minilm_embeddings.pkl")

# --- Combine manifesto data ---
manifesto_df = pd.concat([man_df, an_df], ignore_index=True)
manifesto_embs = np.vstack(manifesto_df['embedding'].tolist())
manifesto_labels = manifesto_df['Major Section'].tolist()  # or "Title" or whatever is most descriptive

# --- Petition embeddings ---
petition_embs = np.vstack(petitions_df['embedding'].tolist())
petition_labels = petitions_df.get('Title', pd.Series(range(len(petitions_df)))).tolist()

# --- Compute cosine similarity matrix ---
sim_matrix = cosine_similarity(petition_embs, manifesto_embs)  # shape = (num_petitions, num_sections)

# --- Optionally, limit to top-N sections and/or petitions for visualization clarity ---
N_petitions = 30   # e.g., show first 30 petitions
N_sections = 20    # e.g., show top 20 sections by frequency
sim_matrix_vis = sim_matrix[:N_petitions, :N_sections]
petition_labels_vis = petition_labels[:N_petitions]
manifesto_labels_vis = [str(x) for x in manifesto_labels[:N_sections]]

# --- Improved Heatmap ---
plt.figure(figsize=(min(2 + 0.5*len(manifesto_labels_vis), 25), min(2 + 0.35*len(petition_labels_vis), 20)))
ax = sns.heatmap(
    sim_matrix_vis,
    xticklabels=manifesto_labels_vis,
    yticklabels=petition_labels_vis,
    cmap="viridis",              # distinct and colorblind-friendly
    linewidths=0.7,
    linecolor='grey',
    cbar_kws={"label": "Cosine Similarity"},
    annot=False,                 # Set True if matrix is small (e.g., <=15x15)
    fmt=".2f",
    square=True
)

# Beautify x/y ticks
plt.xticks(rotation=45, ha='right', fontsize=14)
plt.yticks(fontsize=14)

# Tighten layout, bigger labels
plt.title("Cosine Similarity Heatmap: Petitions vs. Manifesto Sections", fontsize=18, pad=20)
plt.xlabel("Manifesto Section", fontsize=16, labelpad=15)
plt.ylabel("Petition", fontsize=16, labelpad=15)
plt.tight_layout()

# Optional: adjust colorbar label size
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=14)
cbar.set_label("Cosine Similarity", fontsize=16)

plt.show()
