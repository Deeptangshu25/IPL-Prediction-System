import pandas as pd


# -----------------------------
# NORMALIZE TEAM NAMES
# -----------------------------
def normalize_team_names(df):

    team_map = {
        "Delhi Daredevils": "Delhi Capitals",
        "Kings XI Punjab": "Punjab Kings",
        "Royal Challengers Bangalore": "Royal Challengers Bengaluru"
    }

    for col in ["team1", "team2", "winner"]:
        if col in df.columns:
            df[col] = df[col].replace(team_map)

    return df


# -----------------------------
# CREATE MATCHES FROM DELIVERIES
# -----------------------------
def create_matches_from_deliveries(df):

    print("⚙️ Converting deliveries → matches (REAL WINNER)...")

    # Create total_runs
    df["total_runs"] = df["batsman_runs"] + df["extras"]

    # Total runs per team per match
    runs = df.groupby(["matchId", "batting_team"])["total_runs"].sum().reset_index()

    # Pivot → team1 vs team2 runs
    runs_pivot = runs.pivot(index="matchId", columns="batting_team", values="total_runs").fillna(0)

    matches = []

    for match_id, row in runs_pivot.iterrows():

        teams = list(row.index)

        if len(teams) < 2:
            continue

        team1, team2 = teams[0], teams[1]

        runs1 = row[team1]
        runs2 = row[team2]

        winner = team1 if runs1 > runs2 else team2

        matches.append({
            "team1": team1,
            "team2": team2,
            "winner": winner,
            "venue": "Unknown",
            "date": df[df["matchId"] == match_id]["date"].iloc[0],
            "toss_winner": team1,
            "toss_decision": "bat"
        })

    matches_df = pd.DataFrame(matches)

    return matches_df
# -----------------------------
# LOAD ALL MATCHES
# -----------------------------
def load_all_matches():

    print("📂 Loading deliveries-based dataset...")

    df_main = pd.read_csv("data/deliveries_updated_ipl_upto_2025.csv")

    df_main = create_matches_from_deliveries(df_main)

    print("📂 Loading 2026 matches...")
    df_2026 = pd.read_csv("data/matches_2026.csv")

    df_2026.rename(columns={
        "team_1": "team1",
        "team_2": "team2",
        "match_winner": "winner",
        "ground": "venue",
        "match_date": "date"
    }, inplace=True)

    cols = [
        "team1", "team2", "winner",
        "venue", "date",
        "toss_winner", "toss_decision"
    ]

    df_main = df_main[cols]
    df_2026 = df_2026[cols]

    df = pd.concat([df_main, df_2026], ignore_index=True)

    df = normalize_team_names(df)
    df = df.dropna()

    print("✅ Matches ready:", df.shape)

    return df


# -----------------------------
# LOAD DELIVERIES
# -----------------------------
def load_deliveries():

    print("📂 Loading deliveries dataset...")

    df = pd.read_csv("data/deliveries_updated_ipl_upto_2025.csv")

    print("📦 Deliveries loaded:", df.shape)
    print("🔍 Columns:", df.columns)

    return df