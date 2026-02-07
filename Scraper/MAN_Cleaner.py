import pandas as pd
import re

# === Step 1: Load Data ===
df = pd.read_csv("Scraper/MAN_manifesto_cleaned.csv")

# === Step 2: Initialize Structures ===
parsed_rows = []
current_major = ""
current_subsection = ""
subsection_pattern = r"^(\d+(\.\d+)*)(.*?)$"

# === Step 3: Parse Each Line ===
for _, row in df.iterrows():
    line = str(row["text"]).strip()
    line_type = row["type"]

    if line_type == "major":
        current_major = line
        continue

    match = re.match(subsection_pattern, line)
    if match:
        current_subsection = match.group(1)
        content = match.group(3).strip()
        parsed_rows.append({
            "major_section": current_major,
            "subsection_number": current_subsection,
            "content": content
        })
    elif current_subsection:
        parsed_rows.append({
            "major_section": current_major,
            "subsection_number": current_subsection,
            "content": line
        })

# === Step 4: Create DataFrame ===
df_parsed = pd.DataFrame(parsed_rows)

# === Step 5: Merge Duplicate Subsections ===
df_merged = (
    df_parsed
    .groupby(["major_section", "subsection_number"], as_index=False)
    .agg({"content": lambda x: " ".join(x).strip()})
)

# === Step 6: Add Sorting Keys ===

# (a) Subsection: Convert '1.2.3' → (1, 2, 3)
def parse_subsection_number(sub_num):
    try:
        return tuple(int(part) for part in str(sub_num).split(".") if part.isdigit())
    except:
        return ()

df_merged["sort_key"] = df_merged["subsection_number"].apply(parse_subsection_number)

# (b) Major Section: Convert 'НЭГ' → 1, 'ХОЁР' → 2, etc.
ordinal_map = {
    "НЭГ": 1, "ХОЁР": 2, "ГУРАВ": 3, "ДӨРӨВ": 4, "ТАВ": 5,
    "ЗУРГАА": 6, "ДОЛОО": 7, "НАЙМ": 8, "ЕС": 9, "АРАВ": 10
}

def get_major_order(title):
    for word, num in ordinal_map.items():
        if title.startswith(word):
            return num
    return 99

df_merged["major_order"] = df_merged["major_section"].apply(get_major_order)

# === Step 7: Sort and Clean Output ===
df_final = (
    df_merged
    .sort_values(by=["major_order", "sort_key"])
    .drop(columns=["sort_key", "major_order"])
)

# === Step 8 (Optional): Save Output ===
df_final.to_csv("Scraper/MAN_manifesto_final_sorted.csv", index=False)
