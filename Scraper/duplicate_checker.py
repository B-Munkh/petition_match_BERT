import pandas as pd

# Load the original CSV
df = pd.read_csv("all_petitions_with_authors.csv")

# Clean whitespace and normalize casing just in case
df["Title"] = df["Title"].str.strip()
df["Author"] = df["Author"].str.strip()

# Find duplicate titles
duplicate_titles = df[df.duplicated(subset=["Title"], keep=False)]

# Keep only rows where Title is duplicated AND Author is the same
# This groups by Title and Author and finds duplicates
deduplicated_df = df.groupby(["Title", "Author"], as_index=False).first()

# Save to a new file
deduplicated_df.to_csv("no_duplicates.csv", index=False, encoding="utf-8-sig")

print(f"✅ Done. Original: {len(df)} rows → Deduplicated: {len(deduplicated_df)} rows")
