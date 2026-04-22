from src.data_loader import load_all_matches, load_deliveries

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.utils import resample
from xgboost import XGBClassifier
import joblib
import os

# -----------------------------
# LOAD DATA
# -----------------------------
print("📥 Loading data...")
matches = load_all_matches()
deliveries = load_deliveries()

# -----------------------------
# PREPARE DELIVERIES
# -----------------------------
print("⚙️ Preparing deliveries...")

deliveries["total_runs"] = deliveries["batsman_runs"] + deliveries["extras"]

batting = deliveries.groupby("batting_team")["total_runs"].mean()
bowling = deliveries.groupby("bowling_team")["total_runs"].mean()

strength = pd.DataFrame({
    "batting_strength": batting,
    "bowling_strength": bowling
}).fillna(0)

# SAVE strength for backend
os.makedirs("data", exist_ok=True)
strength.to_csv("data/team_strength.csv")

# -----------------------------
# MAP STRENGTH
# -----------------------------
print("⚙️ Mapping strength...")

matches["t1_bat"] = matches["team1"].map(strength["batting_strength"])
matches["t2_bat"] = matches["team2"].map(strength["batting_strength"])

matches["t1_bowl"] = matches["team1"].map(strength["bowling_strength"])
matches["t2_bowl"] = matches["team2"].map(strength["bowling_strength"])

matches.fillna(0, inplace=True)

# -----------------------------
# CORE STRENGTH FEATURES
# -----------------------------
matches["batting_diff"] = (matches["t1_bat"] - matches["t2_bat"]) * 10
matches["bowling_diff"] = (matches["t1_bowl"] - matches["t2_bowl"]) * 10
matches["strength_diff"] = matches["batting_diff"] + matches["bowling_diff"]

# -----------------------------
# REAL MATCH CONTEXT FEATURES
# -----------------------------
print("⚙️ Creating recent form & H2H...")

matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
matches = matches.sort_values("date").reset_index(drop=True)

def get_recent_form(team, df):
    team_matches = df[
        (df["team1"] == team) | (df["team2"] == team)
    ].tail(5)

    if len(team_matches) == 0:
        return 0.5

    return sum(team_matches["winner"] == team) / len(team_matches)


def get_h2h(team1, team2, df):
    h2h = df[
        ((df["team1"] == team1) & (df["team2"] == team2)) |
        ((df["team1"] == team2) & (df["team2"] == team1))
    ]

    if len(h2h) == 0:
        return 0.5

    return sum(h2h["winner"] == team1) / len(h2h)


recent_diff = []
h2h_diff = []

for i, row in matches.iterrows():
    past = matches.iloc[:i]

    r1 = get_recent_form(row["team1"], past)
    r2 = get_recent_form(row["team2"], past)

    h2h = get_h2h(row["team1"], row["team2"], past)

    recent_diff.append((r1 - r2) * 5)
    h2h_diff.append((h2h - 0.5) * 5)

matches["recent_diff"] = recent_diff
matches["h2h_diff"] = h2h_diff

# -----------------------------
# TARGET
# -----------------------------
matches["team1_win"] = (matches["winner"] == matches["team1"]).astype(int)

# -----------------------------
# SELECT FEATURES (CLEAN)
# -----------------------------
features = [
    "strength_diff",
    "recent_diff",
    "h2h_diff",
    "batting_diff",
    "bowling_diff"
]

df_model = matches[features + ["team1_win"]].dropna()

# -----------------------------
# BALANCE DATASET
# -----------------------------
print("⚖️ Balancing dataset...")

df_majority = df_model[df_model.team1_win == 0]
df_minority = df_model[df_model.team1_win == 1]

df_minority_upsampled = resample(
    df_minority,
    replace=True,
    n_samples=len(df_majority),
    random_state=42
)

df_balanced = pd.concat([df_majority, df_minority_upsampled])

X = df_balanced.drop("team1_win", axis=1)
y = df_balanced["team1_win"]

# -----------------------------
# SPLIT
# -----------------------------
print("🔀 Splitting data...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# SCALE
# -----------------------------
print("📏 Scaling...")

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# TRAIN MODEL (BEST FOR THIS)
# -----------------------------
print("🤖 Training model...")

model = XGBClassifier(
    n_estimators=150,        # ↓ reduce trees
    max_depth=3,             # ↓ simpler model
    learning_rate=0.1,       # ↑ faster learning
    subsample=0.7,
    colsample_bytree=0.7,
    reg_alpha=1,             # 🔥 regularization
    reg_lambda=1,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# -----------------------------
# EVALUATE
# -----------------------------
print("\n🎯 Accuracy:", model.score(X_test, y_test))

y_pred = model.predict(X_test)

print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

# -----------------------------
# SAVE
# -----------------------------
print("💾 Saving model...")

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("✅ DONE!")