from flask import Flask, request, jsonify
import joblib
import numpy as np
from flask_cors import CORS
import pandas as pd
import os

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# LOAD MODEL
model = joblib.load(os.path.join(BASE_DIR, "models", "model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))

# LOAD DATA
strength = pd.read_csv(os.path.join(BASE_DIR, "data", "team_strength.csv"), index_col=0)

matches = pd.read_csv(os.path.join(BASE_DIR, "data", "matches_2026.csv"))
matches['date'] = pd.to_datetime(matches['date'], errors='coerce')
matches = matches.sort_values('date')

# -----------------------------
# FUNCTIONS
# -----------------------------
def get_recent_form(team):
    team_matches = matches[
        (matches['team1'] == team) | (matches['team2'] == team)
    ].tail(5)

    if len(team_matches) == 0:
        return 0.5

    wins = sum(team_matches['winner'] == team)
    return wins / len(team_matches)


def get_h2h(team1, team2):
    h2h_matches = matches[
        ((matches['team1'] == team1) & (matches['team2'] == team2)) |
        ((matches['team1'] == team2) & (matches['team2'] == team1))
    ]

    if len(h2h_matches) == 0:
        return 0.5

    return sum(h2h_matches['winner'] == team1) / len(h2h_matches)


def get_venue_bias(team, venue):
    venue_matches = matches[matches['venue'] == venue]

    if len(venue_matches) == 0:
        return 0.5

    return sum(venue_matches['winner'] == team) / len(venue_matches)


# -----------------------------
# API
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        team1 = data.get("team1")
        team2 = data.get("team2")
        venue = data.get("venue", "Unknown")

        if team1 == team2:
            return jsonify({"error": "Same team selected"}), 400

        # STRENGTH
        t1_bat = strength.loc[team1]["batting_strength"]
        t1_bowl = strength.loc[team1]["bowling_strength"]

        t2_bat = strength.loc[team2]["batting_strength"]
        t2_bowl = strength.loc[team2]["bowling_strength"]

        # REAL FEATURES
        recent_diff = (get_recent_form(team1) - get_recent_form(team2)) * 5
        h2h_diff = (get_h2h(team1, team2) - 0.5) * 5
        venue_diff = (get_venue_bias(team1, venue) - 0.5) * 5

        batting_diff = (t1_bat - t2_bat) * 10
        bowling_diff = (t1_bowl - t2_bowl) * 10
        strength_diff = batting_diff + bowling_diff

        # FEATURE VECTOR
        features = pd.DataFrame([[
            0,
            strength_diff,
            recent_diff,
            0,
            h2h_diff,
            1,
            1,
            venue_diff,
            0,
            batting_diff,
            bowling_diff
        ]], columns=[
            "elo_diff",
            "strength_diff",
            "recent_diff",
            "streak_diff",
            "h2h_diff",
            "toss_team1",
            "toss_decision",
            "toss_bias",
            "venue_encoded",
            "batting_diff",
            "bowling_diff"
        ])

        features_scaled = scaler.transform(features)

        prob = model.predict_proba(features_scaled)[0][1]

        return jsonify({
            "team1_win_probability": round(prob * 100, 2),
            "team2_win_probability": round((1 - prob) * 100, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)