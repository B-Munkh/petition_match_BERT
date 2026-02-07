import pandas as pd
import numpy as np
import hdbscan
import umap
import matplotlib.pyplot as plt


# --- Load Mongolian BERT embeddings ---
petitions_mn = pd.read_pickle("BERT Data/petitions_with_embeddings.pkl")
man_mn = pd.read_pickle("BERT Data/MAN_with_embeddings.pkl")
an_mn = pd.read_pickle("BERT Data/AN_with_embeddings.pkl")
manifestos_mn = pd.concat([man_mn, an_mn], ignore_index=True)

# --- Load Multilingual MiniLM embeddings ---
petitions_ml = pd.read_pickle("BERT Data/petitions_with_minilm_embeddings.pkl")
man_ml = pd.read_pickle("BERT Data/MAN_with_minilm_embeddings.pkl")
an_ml = pd.read_pickle("BERT Data/AN_with_minilm_embeddings.pkl")
manifestos_ml = pd.concat([man_ml, an_ml], ignore_index=True)

# --- Mongolian BERT ---
X_mn_pet = np.vstack(petitions_mn['embedding'].tolist())
X_mn_man = np.vstack(manifestos_mn['embedding'].tolist())
X_mn_all = np.vstack([X_mn_pet, X_mn_man])
labels_mn_src = ['Petition'] * len(X_mn_pet) + ['Manifesto'] * len(X_mn_man)

# --- Multilingual BERT ---
X_ml_pet = np.vstack(petitions_ml['embedding'].tolist())
X_ml_man = np.vstack(manifestos_ml['embedding'].tolist())
X_ml_all = np.vstack([X_ml_pet, X_ml_man])
labels_ml_src = ['Petition'] * len(X_ml_pet) + ['Manifesto'] * len(X_ml_man)

# Mongolian BERT
clusterer_mn = hdbscan.HDBSCAN(min_cluster_size=10, metric='euclidean', prediction_data=True)
labels_mn = clusterer_mn.fit_predict(X_mn_all)

# Multilingual BERT
clusterer_ml = hdbscan.HDBSCAN(min_cluster_size=10, metric='euclidean', prediction_data=True)
labels_ml = clusterer_ml.fit_predict(X_ml_all)

# Mongolian BERT UMAP
umap_model_mn = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
umap_mn = umap_model_mn.fit_transform(X_mn_all)

# Multilingual BERT UMAP
umap_model_ml = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
umap_ml = umap_model_ml.fit_transform(X_ml_all)

#Plotting
fig, axes = plt.subplots(1, 2, figsize=(19, 8), sharex=False, sharey=False)

# Mongolian BERT plot
sc_mn = axes[0].scatter(
    umap_mn[:, 0], umap_mn[:, 1],
    c=labels_mn, cmap='tab20', s=24, alpha=0.80
)
for src, marker, color in [('Petition', 'o', 'none'), ('Manifesto', '*', 'black')]:
    idxs = [i for i, s in enumerate(labels_mn_src) if s == src]
    axes[0].scatter(
        umap_mn[idxs, 0], umap_mn[idxs, 1],
        c=color, edgecolors='red', marker=marker, s=120 if src == 'Manifesto' else 32, alpha=0.45, label=src
    )
axes[0].set_title("HDBSCAN Clusters (Mongolian BERT)", fontsize=15)
axes[0].legend()
axes[0].set_xlabel("UMAP-1")
axes[0].set_ylabel("UMAP-2")

# Multilingual BERT plot
sc_ml = axes[1].scatter(
    umap_ml[:, 0], umap_ml[:, 1],
    c=labels_ml, cmap='tab20', s=24, alpha=0.80
)
for src, marker, color in [('Petition', 'o', 'none'), ('Manifesto', '*', 'black')]:
    idxs = [i for i, s in enumerate(labels_ml_src) if s == src]
    axes[1].scatter(
        umap_ml[idxs, 0], umap_ml[idxs, 1],
        c=color, edgecolors='red', marker=marker, s=120 if src == 'Manifesto' else 32, alpha=0.45, label=src
    )
axes[1].set_title("HDBSCAN Clusters (Multilingual MiniLM)", fontsize=15)
axes[1].legend()
axes[1].set_xlabel("UMAP-1")
axes[1].set_ylabel("UMAP-2")

plt.tight_layout()
plt.show()

print("\n--- Mongolian BERT ---")
print(pd.Series(labels_mn).value_counts())
print("Noise points:", np.sum(np.array(labels_mn) == -1))
print("\n--- Multilingual BERT ---")
print(pd.Series(labels_ml).value_counts())
print("Noise points:", np.sum(np.array(labels_ml) == -1))