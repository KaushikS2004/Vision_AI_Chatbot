import glob, csv, numpy as np, os, json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

paths = glob.glob("data/signs/*.csv")
X, y = [], []

for p in paths:
    with open(p, "r") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            *features, label = row
            X.append([float(v) for v in features])
            y.append(label)

if not X:
    raise SystemExit("No training data found. Run collect_sign_data.py first.")

X = np.array(X, dtype=np.float32)
y = np.array(y)
print("Samples:", X.shape[0], "Features:", X.shape[1], "Classes:", len(set(y)))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
clf = RandomForestClassifier(n_estimators=350, random_state=42)
clf.fit(Xtr, ytr)
print(classification_report(yte, clf.predict(Xte)))

os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/sign_model.joblib")
with open("models/sign_labels.json", "w") as f:
    json.dump(sorted(list(set(y))), f)
print("Saved: models/sign_model.joblib, models/sign_labels.json")
