"""Compare the saved model under a random split and a grouped split.

Run from the project root:   python -m src.evaluate
"""
import joblib
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate

from src.tab_athletes import ATHLETES, MEDALLISTS

FEATURES = ["age", "gender", "sport", "country_code", "height"]

df = ATHLETES.copy()
df["sport"] = df["disciplines_list"].str[0]
df = df.dropna(subset=["sport", "gender", "country_code"])

X = df[FEATURES]
y = df["code"].isin(set(MEDALLISTS["code_athlete"])).astype(int)
# athletes with the same country, sport and gender stay in the same fold
groups = df["country_code"] + "|" + df["sport"] + "|" + df["gender"]

model = joblib.load("models/medal_model.joblib")   # settings are reused, then refitted

splits = {
    "random": (StratifiedKFold(5, shuffle=True, random_state=42), None),
    "grouped": (StratifiedGroupKFold(5, shuffle=True, random_state=42), groups),
}
# "average" always answers the medal share of the training folds: the score to beat
candidates = {"model": model, "average": DummyClassifier(strategy="prior")}

for split, (cv, g) in splits.items():
    for name, estimator in candidates.items():
        s = cross_validate(clone(estimator), X, y, cv=cv, groups=g,
                           scoring=["roc_auc", "neg_brier_score"])
        print(f"{split:8s} {name:8s} ROC-AUC = {s['test_roc_auc'].mean():.3f}   "
              f"Brier = {-s['test_neg_brier_score'].mean():.3f}")
