import pandas as pd
import matplotlib.pyplot as plt

# --- Load your matched file ---
df = pd.read_csv("Cluster Data/petitions_matched_to_manifesto_minilm.csv")

# --- Data for bar chart ---
source_counts = df["Matched_Manifesto_Source"].value_counts()

# --- Data for histogram ---
cos_sim = df['Cosine_Similarity']

# --- Plot side-by-side ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

FONT_SIZE_TITLE = 16
FONT_SIZE_LABEL = 14
FONT_SIZE_TICK = 12

# --- Bar chart ---
bars = axes[0].bar(
    source_counts.index,
    source_counts.values,
    color=["#4F8FC9", "#EFA640", "#BDBDBD"]
)
axes[0].set_title("Distribution of Petition Matches by Manifesto Source", fontsize=FONT_SIZE_TITLE)
axes[0].set_xlabel("Manifesto Source", fontsize=FONT_SIZE_LABEL)
axes[0].set_ylabel("Number of Petitions", fontsize=FONT_SIZE_LABEL)
axes[0].tick_params(axis='both', labelsize=FONT_SIZE_TICK)
for bar in bars:
    height = bar.get_height()
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{int(height)}",
        ha='center',
        va='bottom',
        fontsize=FONT_SIZE_LABEL
    )

# --- Histogram ---
axes[1].hist(cos_sim, bins=25, color='#1f77b4', alpha=0.85, edgecolor='black')
axes[1].set_title("Distribution of Petition–Manifesto Similarity Scores (MiniLM)", fontsize=FONT_SIZE_TITLE)
axes[1].set_xlabel("Cosine Similarity", fontsize=FONT_SIZE_LABEL)
axes[1].set_ylabel("Number of Petitions", fontsize=FONT_SIZE_LABEL)
axes[1].tick_params(axis='both', labelsize=FONT_SIZE_TICK)

plt.tight_layout()
plt.show()
