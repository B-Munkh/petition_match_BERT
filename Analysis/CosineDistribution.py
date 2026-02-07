import pandas as pd
import matplotlib.pyplot as plt

# --- 1. Load MiniLM Results ---
minilm_csv = "Cluster Data/petitions_matched_to_manifesto_minilm.csv"  # Adjust path as needed
minilm_df = pd.read_csv(minilm_csv)

# --- 2. Quick Check ---
print(minilm_df.columns)  # Make sure 'Cosine_Similarity' exists

# --- 3. Plot Cosine Similarity Distribution ---
plt.figure(figsize=(7,4))
plt.hist(minilm_df['Cosine_Similarity'], bins=25, color='#1f77b4', alpha=0.85, edgecolor='black')
plt.xlabel("Cosine Similarity", fontsize=12)
plt.ylabel("Number of Petitions", fontsize=12)
plt.title("Distribution of Petition–Manifesto Similarity Scores (MiniLM)", fontsize=14)
plt.tight_layout()
plt.show()
