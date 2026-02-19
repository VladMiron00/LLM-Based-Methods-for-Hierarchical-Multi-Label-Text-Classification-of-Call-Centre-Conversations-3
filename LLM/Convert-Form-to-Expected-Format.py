import pandas as pd
import re
from pathlib import Path

import csv  

# ----- INPUT -----
raw_file = Path(r"<address>")
sheet = "EN form"   # change if needed

# ----- LOAD -----
xls = pd.ExcelFile(raw_file)
df = pd.read_excel(xls, sheet_name=sheet)

# Normalize headers (trim spaces/newlines)
df.columns = (
    df.columns.astype(str)
      .str.replace(r"[\r\n]+", " ", regex=True)
      .str.replace(r"\s+", " ", regex=True)
      .str.strip()
)

# Optional alias mapping → unify to expected names
alias = {
    "call id": "Call_ID", "Call id": "Call_ID", "call_id": "Call_ID",
    "start time": "Start time", "completion time": "Completion time",
}
df.rename(columns={c: alias.get(c, c) for c in df.columns.str.lower()}, inplace=True)

# ----- TOPIC COLUMNS -----
non_topics = {"Start time", "Completion time", "Call_ID", "Filename", "Transcription", "Transcript", "Label"}
topic_cols = [c for c in df.columns if c not in non_topics]

def to_label_cell(row) -> str:
    pairs = []
    for topic in topic_cols:
        cell = row.get(topic)
        if pd.isna(cell):
            continue
        # split subtopics on ; | ,  (tolerant), trim, drop empties
        subs = [p.strip() for p in re.split(r"[;|,]+", str(cell)) if p.strip()]
        for s in subs:
            pairs.append(f"{topic.strip()}-{s}")
    # de-duplicate, preserve order
    seen, uniq = set(), []
    for p in pairs:
        if p not in seen:
            seen.add(p); uniq.append(p)
    return "[" + ", ".join(f"'{p}'" for p in uniq) + "]"

# ----- BUILD LABEL -----
df["Label"] = df.apply(to_label_cell, axis=1)

# ----- SELECT COLUMNS (NOTE: 'Label' with capital L) -----
wanted = ["Start time", "Completion time", "Call_ID", "Label"]
missing = [c for c in wanted if c not in df.columns]
if missing:
    print("Missing columns:", missing)  # will still create blanks so the write succeeds
    for m in missing:
        df[m] = ""

out = df[wanted]



CALL_ID_COL = "Call_ID"

# Use your mapped drive or UNC. If mapped drive might not exist for the process, prefer UNC.
audio_dir = Path(r"<address>")

# 0) Sanity check
if not audio_dir.exists():
    raise FileNotFoundError(f"Audio folder not found: {audio_dir}")

# 1) Index WAV files and precompute a digits-only map for fast matching
wav_paths = [p for p in audio_dir.rglob("*") if p.suffix.lower() == ".wav" and "IRCall_" in p.name]
if not wav_paths:
    print("No .wav files found. Check the path or permissions.")
# filename → all digits in filename (e.g., "IRCall_300135225430251006.wav" → "300135225430251006")
fname_to_digits = {p.name: re.sub(r"\D", "", p.name) for p in wav_paths}

print(f"Indexed {len(fname_to_digits)} wav files under {audio_dir}")

def normalize_call_id(val: object) -> str:
    """Return a 10-digit string from the Call_ID cell."""
    s = re.sub(r"\D", "", str(val))  # keep only digits (handles floats like '3001352254.0')
    if len(s) >= 10:
        return s[-10:]               # take the last 10 digits just in case
    return s.zfill(10)               # pad if leading zeros were lost

def match_files(call_id) -> list[str]:
    key10 = normalize_call_id(call_id)
    if not key10 or len(key10) != 10:
        return []
    # SQL-like %key10% against digits-only filename representation
    return [fname for fname, digits in fname_to_digits.items() if key10 in digits]

# 2) Add columns to your DataFrame
df["Files_list"] = df[CALL_ID_COL].apply(match_files)
df["Files"]      = df["Files_list"].apply(lambda xs: "[" + ", ".join(f"'{x}'" for x in xs) + "]")
df["File_Count"] = df["Files_list"].apply(len)

# 3) Write to Excel and CSV (all original columns + the new ones)
out_dir = Path(r"<address>")
out_dir.mkdir(parents=True, exist_ok=True)
xlsx_path = out_dir / "Form_NL_WithFiles.xlsx"
csv_path  = out_dir / "Form_NL_WithFiles.csv"

with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as writer:
    df.to_excel(writer, index=False, sheet_name="Sheet1")
    ws = writer.sheets["Sheet1"]
    for i, col in enumerate(df.columns):
        width = min(max(df[col].astype(str).map(len).max(), len(col)) + 2, 80)
        ws.set_column(i, i, width)

df.to_csv(csv_path, index=False, encoding="utf-8")
print(f"Saved Excel → {xlsx_path}")
print(f"Saved CSV   → {csv_path}")