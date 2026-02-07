import pandas as pd
import numpy as np
import umap
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

# --- Load embeddings from .pkl ---
petitions_mn = pd.read_pickle("BERT Data/petitions_with_embeddings.pkl")
X_mn = np.stack(petitions_mn['embedding'].to_numpy())

petitions_ml = pd.read_pickle("BERT Data/petitions_with_minilm_embeddings.pkl")
X_ml = np.stack(petitions_ml['embedding'].to_numpy())

# --- Load cluster labels from matched CSVs ---
df_mn = pd.read_csv("Cluster Data/petitions_matched_to_manifesto.csv")
labels_mn = df_mn['Matched_Major_Section']

df_ml = pd.read_csv("Cluster Data/petitions_matched_to_manifesto_minilm.csv")
labels_ml = df_ml['Matched_Major_Section']

# --- UMAP embedding ---
umap_model = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
umap_mn = umap_model.fit_transform(X_mn)
umap_ml = umap_model.fit_transform(X_ml)

# --- Color mapping for top-N sections ---
top_n = 10
def section_color_map(labels):
    unique_sections = pd.Series(labels).value_counts().head(top_n).index
    color_list = list(mcolors.TABLEAU_COLORS.values())
    section_colors = {sec: color_list[i % len(color_list)] for i, sec in enumerate(unique_sections)}
    return section_colors, [section_colors.get(l, 'lightgrey') for l in labels]

section_colors_mn, colors_mn = section_color_map(labels_mn)
section_colors_ml, colors_ml = section_color_map(labels_ml)

# --- Helper to truncate legend text ---
def truncate_section(sec, maxlen=16):
    sec = str(sec)
    return (sec[:maxlen] + "...") if len(sec) > maxlen else sec

# --- Build legend handles for Mongolian BERT plot ---
legend_handles_mn = [
    mpatches.Patch(color=col, label=truncate_section(sec))
    for sec, col in section_colors_mn.items()
]

# --- Build legend handles for MiniLM plot ---
legend_handles_ml = [
    mpatches.Patch(color=col, label=truncate_section(sec))
    for sec, col in section_colors_ml.items()
]

fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharex=False, sharey=False, gridspec_kw={'wspace':0.12})

# Mongolian BERT
axes[0].scatter(umap_mn[:, 0], umap_mn[:, 1], c=colors_mn, s=30, alpha=0.95, edgecolor='white', linewidth=0.3)
axes[0].set_title("Clusters (Mongolian BERT)", fontsize=20, fontweight='bold')
axes[0].set_xlabel("UMAP-1", fontsize=14)
axes[0].set_ylabel("UMAP-2", fontsize=14)
axes[0].grid(alpha=0.21, linestyle='--')
axes[0].legend(handles=legend_handles_mn, title="Major Section (Top 10)", 
               bbox_to_anchor=(0.5, -0.20), loc='upper center',
               fontsize=12, title_fontsize=13, ncol=2, frameon=False, borderaxespad=0.)

# MiniLM
axes[1].scatter(umap_ml[:, 0], umap_ml[:, 1], c=colors_ml, s=30, alpha=0.95, edgecolor='white', linewidth=0.3)
axes[1].set_title("Clusters (MiniLM Multilingual BERT)", fontsize=20, fontweight='bold')
axes[1].set_xlabel("UMAP-1", fontsize=14)
axes[1].set_ylabel("UMAP-2", fontsize=14)
axes[1].grid(alpha=0.21, linestyle='--')
axes[1].legend(handles=legend_handles_ml, title="Major Section (Top 10)", 
               bbox_to_anchor=(0.5, -0.20), loc='upper center',
               fontsize=12, title_fontsize=13, ncol=2, frameon=False, borderaxespad=0.)

plt.tight_layout(rect=[0, 0.13, 1, 1])  # leave extra room for legends
plt.show()
