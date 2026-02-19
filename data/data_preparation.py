# -*- coding: utf-8 -*-
""" Main code for cleaning and splitting data. """

import pandas as pd
import os, sys
import string
import pickle
import re
import joblib
import ast
import json
from collections import Counter
import numpy as np

from train_test_split import iterative_train_test
from sklearn.preprocessing import MultiLabelBinarizer

def parse_label(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        x=x.strip()
        if x.startswith("[") and x.endswith("]"):
            return ast.literal_eval(x)
        else:
            return [x]
        
    return [x]

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return s
    # Lowercase
    s = s.lower()
    # Remove punctuation (keep letters, numbers, whitespace)
    s = re.sub(r"[^\w\s]", "", s)
    return s

# helpers:

def _norm_label(s: str) -> str:
    """Normalize one Topic-Subtopic string lightly so duplicates collapse."""
    if s is None:
        return ""
    s = str(s)
    s = s.replace("–", "-").replace("—", "-")  # unify dashes
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    s = re.sub(r"[\[\]\(\)]", "", s)          # drop stray brackets
    s = re.sub(r"\s+", " ", s).strip()
    return s

def parse_label(x):
    """
    Return a python list of topic-subtopic strings from a cell.
    Handles real lists, stringified lists, and comma-separated strings.
    """
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []

    # already a list-like
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            if isinstance(item, (list, tuple)):
                out.extend([_norm_label(z) for z in item if str(z).strip()])
            else:
                out.append(_norm_label(item))
        return [s for s in out if s]

    s = str(x).strip()

    # try to parse "['A-B', 'C-D']" safely
    if s.startswith("[") and s.endswith("]"):
        try:
            val = ast.literal_eval(s)
            return parse_label(val)
        except Exception:
            pass  # fall through to regex/split

    # try quoted tokens inside a non-strict list
    found = re.findall(r"'([^']+)'|\"([^\"]+)\"", s)
    if found:
        vals = [_norm_label(a or b) for a, b in found]
        return [v for v in vals if v]

    # last resort: split by comma
    vals = [_norm_label(t) for t in s.split(",")]
    return [v for v in vals if v]

def pair_frequency(df: pd.DataFrame, col: str = "Label") -> pd.DataFrame:
    """
    Build frequency table for Topic-Subtopic pairs in df[col].
    Returns DataFrame with columns ['topic_subtopic', 'count'] sorted desc.
    """
    all_pairs = []
    for v in df[col].values:
        pairs = parse_label(v)
        all_pairs.extend([p for p in pairs if p])

    counts = Counter(all_pairs)
    freq = (
        pd.DataFrame({"topic_subtopic": list(counts.keys()), "count": list(counts.values())})
        .sort_values("count", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    return freq

def compute_ir_metrics(y):
    """
    Compute descriptive statistics on label frequencies and imbalance metrics
    for a multilabel indicator matrix y (n_samples x n_labels).

    IRLbl(j) = max_k n_k / n_j
    MeanIR   = mean_j IRLbl(j)
    CVIR     = std_j(IRLbl(j)) / MeanIR
    """
    # y can be sparse or dense
    counts = np.asarray(y.sum(axis=0)).ravel()  # number of instances per label

    max_count = counts.max()
    irlbl = max_count / counts

    mean_ir = irlbl.mean()
    cvir = irlbl.std(ddof=0) / mean_ir  # population std, as in most papers

    stats = {
        "mean": counts.mean(),
        "std": counts.std(ddof=0),
        "median": float(np.median(counts)),
        "min": counts.min(),
        "max": counts.max(),
        "MeanIR": mean_ir,
        "CVIR": cvir,
    }
    return stats

def print_ir_block(level_name, split_name, stats):
    print(f"\n{level_name} – {split_name}")
    print(f"Mean   : {stats['mean']:.2f}")
    print(f"Std    : {stats['std']:.2f}")
    print(f"Median : {stats['median']:.2f}")
    print(f"Min    : {stats['min']}")
    print(f"Max    : {stats['max']}")
    print(f"MeanIR : {stats['MeanIR']:.2f}")
    print(f"CVIR   : {stats['CVIR']:.2f}")

# Optional cleaner you already had, kept for continuity
def _clean_text(s) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)  # keep letters, numbers, whitespace
    return s

# def to_lvl1(labels):
#     return sorted(set(l.split("-")[0] for l in labels))

if __name__ == "__main__":

    # Set paths
    TEXT_DATA_DIR = r"<address>"

    data_file = os.path.join(TEXT_DATA_DIR, 'final_full_transcriptions.csv')
    #final_full_transcriptions.csv
    #final_full_transcriptions_svm.csv
    #final_full_transcriptions_svm_short.csv
    #transcriptions.csv
    #transcriptions_good.csv

    # Load and clean data
    df = pd.read_csv(data_file)
    df['Label'] = df['Label'].apply(ast.literal_eval)   # you already do this later, move it up here if needed
    df['Label_lvl1'] = df['Label'].apply(
        lambda x: sorted(i.split("-")[0] for i in x)
    )

    label_col = "Label"

    # Build frequency table
    freq = pair_frequency(df, col=label_col)

    # Print all pairs to console, most to least common
    print("\nAll Topic-Subtopic pairs by frequency (desc):")
    for i, row in enumerate(freq.itertuples(index=False), start=1):
        print(f"{i:>4}. {row.topic_subtopic} | {row.count}")

    # Save to CSV next to input file
    out_csv = os.path.join(TEXT_DATA_DIR, "pair_freq.csv")
    # freq.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nSaved frequency table to: {out_csv}")

    df['Transcription'] = df['Transcription'].astype(str).apply(clean_text)
    
    # df['Label']=df['Label'].apply(ast.literal_eval)
    df['Label']=df['Label'].apply(parse_label)

    # Create indicator matrix, where (i,j) is 1 if observation i belongs to category j and 0 otherwise
    enc = MultiLabelBinarizer(sparse_output=True)
    y_data = enc.fit_transform(df['Label'])
    print(f"df['Label'].shape {df['Label'].shape}")
    print(f"df['Label'] {df['Label']}")

    print(f"y_data.shape {y_data.shape}")
    stats_all_lvl2 = compute_ir_metrics(y_data)
    print_ir_block("Topic–Subtopic", "All",   stats_all_lvl2)

    # Split data twice to obtain train, val, and test sets
    # todo: uncomment!!
    df = df.drop(columns = 'Filename')
    X_train_large, y_train_large, X_test, y_test = iterative_train_test(df, y_data, test_size=0.2)
    X_test.to_csv("test_inputs.csv", index=False)

    # X_train, y_train, X_val, y_val = iterative_train_test(df, y_data, test_size=0.4)
    X_train, y_train, X_val, y_val = iterative_train_test(X_train_large, y_train_large, test_size=0.2) #old lin2 

    # Create new MultiLabelBinarizer, fit using the dataset with the fewest unique labels
    # (such that labels not occuring in all three datasets are removed)
    enc_val = MultiLabelBinarizer(sparse_output=True)
    enc_val.fit(X_val['Label'])

    y_train_small2 = enc_val.transform(X_train['Label'])
    
    print(f"y_train_small shape {y_train_small2.shape}")
    y_test2 = enc_val.transform(X_test['Label'])
    y_val2 = enc_val.transform(X_val['Label'])
    stats_train_lvl2 = compute_ir_metrics(y_train_small2)
    stats_val_lvl2   = compute_ir_metrics(y_val2)
    stats_test_lvl2  = compute_ir_metrics(y_test2)
    print_ir_block("Topic–Subtopic", "Train", stats_train_lvl2)
    print_ir_block("Topic–Subtopic", "Val",   stats_val_lvl2)
    print_ir_block("Topic–Subtopic", "Test",  stats_test_lvl2)

    joblib.dump(enc_val, os.path.join(TEXT_DATA_DIR, 'enc_lvl2.joblib'))

    # Create indicator matrices of primary and secondary level labels
    for X in (X_train, X_val, X_test):
        X['Label_lvl1'] = X['Label'].apply(lambda x: sorted({i.split("-")[0] for i in x}))

    enc_val_lvl1 = MultiLabelBinarizer(sparse_output=True)
    enc_val_lvl1.fit(X_val['Label_lvl1'])

    y_train_lvl1 = enc_val_lvl1.transform(X_train['Label_lvl1'])
    y_val_lvl1 = enc_val_lvl1.transform(X_val['Label_lvl1'])
    y_test_lvl1 = enc_val_lvl1.transform(X_test['Label_lvl1'])
    
    enc_all_lvl1 = MultiLabelBinarizer(sparse_output=True)
    y_all_lvl1 = enc_all_lvl1.fit_transform(df['Label_lvl1'])

    stats_all_lvl1   = compute_ir_metrics(y_all_lvl1)
    stats_train_lvl1 = compute_ir_metrics(y_train_lvl1)
    stats_val_lvl1   = compute_ir_metrics(y_val_lvl1)
    stats_test_lvl1  = compute_ir_metrics(y_test_lvl1)

    print_ir_block("Primary (lvl1)", "All",   stats_all_lvl1)
    print_ir_block("Primary (lvl1)", "Train", stats_train_lvl1)
    print_ir_block("Primary (lvl1)", "Val",   stats_val_lvl1)
    print_ir_block("Primary (lvl1)", "Test",  stats_test_lvl1)

    joblib.dump(enc_val_lvl1, os.path.join(TEXT_DATA_DIR, 'enc_lvl1.joblib'))

    # # Save datasets
    with open(os.path.join(TEXT_DATA_DIR, 'y_train_lvl2.pkl'), 'wb') as f:
        pickle.dump(y_train_small2, f)
    with open(os.path.join(TEXT_DATA_DIR, 'y_test_lvl2.pkl'), 'wb') as f:
        pickle.dump(y_test2, f)
    with open(os.path.join(TEXT_DATA_DIR, 'y_val_lvl2.pkl'), 'wb') as f:
        pickle.dump(y_val2, f)

    with open(os.path.join(TEXT_DATA_DIR, 'y_train_lvl1.pkl'), 'wb') as f:
        pickle.dump(y_train_lvl1, f)
    with open(os.path.join(TEXT_DATA_DIR, 'y_test_lvl1.pkl'), 'wb') as f:
        pickle.dump(y_test_lvl1, f)
    with open(os.path.join(TEXT_DATA_DIR, 'y_val_lvl1.pkl'), 'wb') as f:
        pickle.dump(y_val_lvl1, f)

    X_train = X_train[['Transcription', 'Label']]
    X_val = X_val[['Transcription', 'Label']]
    X_test = X_test[['Transcription', 'Label']]

    X_train.to_pickle(os.path.join(TEXT_DATA_DIR, 'df_train.pkl'))
    X_val.to_pickle(os.path.join(TEXT_DATA_DIR, 'df_val.pkl'))
    X_test.to_pickle(os.path.join(TEXT_DATA_DIR, 'df_test.pkl'))








