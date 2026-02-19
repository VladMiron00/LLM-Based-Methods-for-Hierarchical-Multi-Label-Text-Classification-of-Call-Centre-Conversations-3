# -*- coding: utf-8 -*-

import sys, os, ast
os.environ["KERAS_BACKEND"]="torch"
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from scipy.sparse import csr_matrix
from sklearn.metrics import precision_recall_fscore_support
from scipy.special import expit
import pandas as pd
import pickle
from sklearn.preprocessing import MultiLabelBinarizer



sys.path.insert(0, os.path.abspath(r'<address>'))
from metrics.hierarchical_performance_measures import hierarchical_eval, get_performance

model_name = ["gpt-5-mini"
              , "gpt-5-nano"
              , "grok-4-fast-non-reasoning" 
              , "grok-3-mini"
            ]

model_name = "grok-3-mini"
arch = "hierarchical"

df = pd.read_csv(rf"<address>_{arch}_{model_name}.csv")
#classified_transcriptions_full_flat_gpt-5-mini
# \Final_results\classified_transcriptions_full_flat_{model_name}.csv"

#topics col
enc_val_lvl1 = MultiLabelBinarizer(sparse_output=True)
#topics pred
# print(df['topics'])
df['topics']=df['topics'].apply(ast.literal_eval)

# df['topics']=df['topics'].str.strip()
df['topics'] = df['topics'].apply(lambda v: [x for x in v if isinstance(x, str) and x.strip()]
                                  if isinstance(v, list) else v)
# print(df['topics'])
#results_flat={s.strip() for s in results_flat if s and s.strip()}
# 
# print(df['topics'])
y_test_lvl1 = enc_val_lvl1.fit_transform(df['topics'])
#topic-subtopics actual
df["Label"] = df["Label"].apply(ast.literal_eval)
df["true_topics"] = df["Label"].apply(lambda lst: [elem.split('-', 1)[0].strip() for elem in lst]) # for s in (lst or []) if isinstance(s, str)])
#topics actual
y_true_lvl1 = enc_val_lvl1.fit_transform(df["true_topics"])

#topic-subtopics col
enc_val_lvl2 = MultiLabelBinarizer(sparse_output=True)
#topics-subtopics pred
df['result']=df['result'].apply(
    lambda v: ast.literal_eval(v) if isinstance(v, str) and v.strip() else [])
df['result']=df['result'].apply(lambda v: [x for x in v if isinstance(x, str) and x.strip()] if isinstance(v, list) else [])
y_test_lvl2 = enc_val_lvl2.fit_transform(df['result'])
#topics-subtopics actual
y_true_lvl2 = enc_val_lvl2.fit_transform(df["Label"])


###############################debug start
print("y_true_lvl1:", y_true_lvl1.shape)
print("y_test_lvl1:", y_test_lvl1.shape)
print("y_true_lvl2:", y_true_lvl2.shape)
print("y_test_lvl2:", y_test_lvl2.shape)

# --- Debug: detect mismatched indicator dimensions ---
expected_lvl1 = y_true_lvl1.shape[1]
expected_lvl2 = y_true_lvl2.shape[1]

if y_test_lvl1.shape[1] != expected_lvl1:
    print("⚠️ Mismatch at level 1:")
    print(f"Expected {expected_lvl1} classes, got {y_test_lvl1.shape[1]}")
    print("Extra/missing class columns in y_test_lvl1:")
    print(set(range(expected_lvl1)) ^ set(range(y_test_lvl1.shape[1])))

if y_test_lvl2.shape[1] != expected_lvl2:
    print("⚠️ Mismatch at level 2:")
    print(f"Expected {expected_lvl2} classes, got {y_test_lvl2.shape[1]}")
    print("Extra/missing class columns in y_test_lvl2:")
    print(set(range(expected_lvl2)) ^ set(range(y_test_lvl2.shape[1])))



# Flatten lists to sets
labels_flat = set([lbl for sublist in df['Label'] for lbl in sublist])
results_flat = set([lbl for sublist in df['result'] for lbl in sublist])

# Compute the difference
missing_in_predictions = labels_flat - results_flat

missing_in_actuals = results_flat - labels_flat

print("\n⚠️ Labels present in df['Label'] but missing in df['result']:\n")
for lbl in sorted(missing_in_predictions):
    print("-", lbl)
print(f"\nTotal missing: {len(missing_in_predictions)}")

print("\n⚠️ Labels present in df['result'] but missing in df['Label']:\n")
for lbl in sorted(missing_in_actuals):
    print("-", lbl)
print(f"\nTotal missing: {len(missing_in_actuals)}")

print("\n⚠️topics predicted are:\n")
print("Label topics:", sorted({lbl.split("-", 1)[0].strip() for sub in df['Label'] for lbl in sub}))

print("\n⚠️topics in gold set are are:\n")
print("Results topics:", sorted({lbl.split("-", 1)[0].strip() for sub in df['result'] for lbl in sub}))





hier_LLM_performance = get_performance(y_true_lvl1, y_true_lvl2,
                                       y_test_lvl1, y_test_lvl2,
                                       enc_val_lvl1, enc_val_lvl2)

print(f"hier performance for {model_name} {arch} is  {hier_LLM_performance}")

