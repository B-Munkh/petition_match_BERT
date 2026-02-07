import docx
import re
import csv
import os

# Load the DOCX file
doc_path = "2024an_muriinhutulbur.docx"
doc = docx.Document(doc_path)

# Join all paragraphs into one text block
full_text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())

# Step 1: Detect major section headers like НЭГ. ..., ХОЁР. ...
major_section_pattern = re.compile(
    r"^(НЭГ|ХОЁР|ГУРАВ|ДӨРӨВ|ТАВ|ЗУРГАА|ДОЛОО|НАЙМ|ЕС)\.\s+[^\n]+", re.MULTILINE
)
major_matches = list(major_section_pattern.finditer(full_text))

# Step 2: For each major section, find and split subsections by numbering (e.g., 1.1.1.)
rows = []

for i, match in enumerate(major_matches):
    major_title = match.group().strip()
    start = match.end()
    end = major_matches[i + 1].start() if i + 1 < len(major_matches) else len(full_text)
    major_content = full_text[start:end].strip()

    # Use pattern to split by subsections like 1., 1.1., 1.2.3. etc.
    subsection_pattern = re.compile(r"\n?((\d+(\.\d+)*))\.\s", re.MULTILINE)
    parts = subsection_pattern.split(major_content)

    # Structure: parts = [pre-section, num1, full_num1, sub1, content1, num2, full_num2, sub2, content2, ...]
    for j in range(1, len(parts), 4):
        subsection_num = parts[j]
        subsection_text = parts[j + 3].strip() if (j + 3 < len(parts)) else ""
        rows.append([major_title, subsection_num, subsection_text])

# Save to CSV with cleaned structure
output_path = "Data/AN_manifesto_cleaned.csv"
os.makedirs("Data", exist_ok=True)
with open(output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Major Section", "Subsection Number", "Content"])
    writer.writerows(rows)

print("✅ Saved to", output_path)