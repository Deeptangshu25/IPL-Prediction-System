import joblib
import pandas as pd
import numpy as np
import os

# -----------------------------
# PATH SETUP
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "models", "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))

strength = pd.read_csv(
    os.path.join(BASE_DIR, "data", "team_strength.csv"),
    index_col=0
)

matches = pd.read_csv(
    os.path.join(BASE_DIR, "data", "matches_2026.csv")
)

matches['date'] = pd.to_datetime(matches['date'], errors='coerce')
matches = matches.sort_values('date')

# -----------------------------
# FEATURE FUNCTIONS
# -----------------------------
def get_recent_form(team, current_date):
    past = matches[matches["date"] < current_date]

    team_matches = past[
        (past['team1'] == team) | (past['team2'] == team)
    ].tail(5)

    if len(team_matches) == 0:
        return 0.5

    return sum(team_matches['winner'] == team) / len(team_matches)


def get_h2h(team1, team2, current_date):
    past = matches[matches["date"] < current_date]

    h2h_matches = past[
        ((past['team1'] == team1) & (past['team2'] == team2)) |
        ((past['team1'] == team2) & (past['team2'] == team1))
    ]

    if len(h2h_matches) == 0:
        return 0.5

    return sum(h2h_matches['winner'] == team1) / len(h2h_matches)


# -----------------------------
# MAIN LOOP
# -----------------------------
while True:
    print("\n============================")
    print("🏏 IPL MODEL TEST")
    print("============================")

    team1 = input("Enter Team 1: ")
    team2 = input("Enter Team 2: ")

    if team1 == team2:
        print("❌ Teams cannot be same")
        continue

    # -----------------------------
    # GET STRENGTH
    # -----------------------------
    t1_bat = strength.loc[team1]["batting_strength"] if team1 in strength.index else 0
    t1_bowl = strength.loc[team1]["bowling_strength"] if team1 in strength.index else 0

    t2_bat = strength.loc[team2]["batting_strength"] if team2 in strength.index else 0
    t2_bowl = strength.loc[team2]["bowling_strength"] if team2 in strength.index else 0

    # -----------------------------
    # CREATE FEATURES (MATCH TRAINING)
    # -----------------------------
    batting_diff = (t1_bat - t2_bat) * 10
    bowling_diff = (t1_bowl - t2_bowl) * 10
    strength_diff = batting_diff + bowling_diff

    current_date = pd.Timestamp.now()

    recent_diff = (
    get_recent_form(team1, current_date) -
    get_recent_form(team2, current_date)
    ) * 5

    h2h_diff = (
    get_h2h(team1, team2, current_date) - 0.5
    ) * 5

    features = pd.DataFrame([[
        strength_diff,
        recent_diff,
        h2h_diff,
        batting_diff,
        bowling_diff
    ]], columns=[
        "strength_diff",
        "recent_diff",
        "h2h_diff",
        "batting_diff",
        "bowling_diff"
    ])

    # -----------------------------
    # DEBUG PRINT
    # -----------------------------
    print("\n🧠 FEATURES:")
    print(features)

    # -----------------------------
    # SCALE
    # -----------------------------
    features_scaled = scaler.transform(features)

    # -----------------------------
    # PREDICT
    # -----------------------------
    prob = model.predict_proba(features_scaled)[0][1]

    # -----------------------------
    # OUTPUT
    # -----------------------------
    print("\n🎯 RESULT:")
    print(f"{team1}: {round(prob * 100, 2)}%")
    print(f"{team2}: {round((1 - prob) * 100, 2)}%")