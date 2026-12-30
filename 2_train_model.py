"""
STEP 2 - TRAIN MODEL
Tested for: Python 3.12.4, scikit-learn 1.7.2, numpy 2.3.4
Run: python 2_train_model.py
"""

import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pickle
import time

DATASET_DIR = "dataset"
MODEL_PATH  = "model.pkl"

def load_dataset():
    X, y = [], []

    if not os.path.exists(DATASET_DIR):
        return np.array(X), np.array(y), []

    classes = sorted([
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ])

    print("Loading dataset...")
    for label in classes:
        label_dir = os.path.join(DATASET_DIR, label)
        files     = [f for f in os.listdir(label_dir) if f.endswith('.npy')]
        loaded    = 0
        for fname in files:
            data = np.load(os.path.join(label_dir, fname))
            if data.shape == (63,):
                X.append(data)
                y.append(label)
                loaded += 1
        print(f"  {label:<12}: {loaded} samples")

    return np.array(X, dtype=np.float32), np.array(y), classes

def train():
    X, y, classes = load_dataset()

    if len(X) == 0:
        print("\nERROR: No data found! Run 1_collect_data.py first.\n")
        return

    print(f"\nTotal samples  : {len(X)}")
    print(f"Classes        : {classes}")
    print(f"Feature size   : {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    print("\nTraining Random Forest (300 trees)...")
    t0 = time.time()
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n{'='*45}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Train time: {elapsed:.1f}s")
    print(f"{'='*45}")
    print("\nPer-class report:")
    print(classification_report(y_test, y_pred, target_names=classes))

    # Confusion matrix summary
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    print("Confusion matrix (rows=actual, cols=predicted):")
    header = f"{'':12}" + "".join(f"{c[:6]:>8}" for c in classes)
    print(header)
    for i, row in enumerate(cm):
        print(f"  {classes[i]:<10}" + "".join(f"{v:>8}" for v in row))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": clf, "classes": classes}, f)

    print(f"\n✅ Model saved → {MODEL_PATH}")
    print("Now run: python 3_realtime.py\n")

if __name__ == "__main__":
    train()
