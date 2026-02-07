import pandas as pd
import matplotlib.pyplot as plt

# Load your matched results CSV
df = pd.read_csv("Cluster Data/petitions_matched_to_manifesto_minilm.csv")

# Prepare categories for analysis
def assign_group(src):
    if src == "MAN":
        return "Matched MAN"
    elif src == "AN":
        return "Matched AN"
    else:
        return "Unmatched"
    
df["Match_Group"] = df["Matched_Manifesto_Source"].apply(assign_group)

# Count occurrences by topic and group
topic_manifesto = df.groupby(["Petition_Topic", "Match_Group"]).size().unstack(fill_value=0)

# Sort topics by total count (optional)
topic_manifesto = topic_manifesto.loc[topic_manifesto.sum(axis=1).sort_values(ascending=False).index]

# Plot
topic_manifesto.plot(
    kind="bar",
    figsize=(16, 8),
    width=0.9,
    alpha=0.95,
    colormap="Set1"
)
plt.ylabel("Number of Petitions")
plt.title("Petition Topics by Matched Manifesto (MAN, AN, Unmatched)")
plt.xticks(rotation=40, ha="right")
plt.legend(title="Match Group")
plt.tight_layout()
plt.show()

# Print the summary table for your report
print(topic_manifesto)
