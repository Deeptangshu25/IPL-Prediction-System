import pandas as pd

def create_features(df):

    # -----------------------------
    # 1. Convert date & sort
    # -----------------------------
    df['date'] = pd.to_datetime(df['date'], format='mixed', errors='coerce')
    df = df.sort_values('date').reset_index(drop=True)

    # -----------------------------
    # 2. Target
    # -----------------------------
    df['team1_win'] = (df['team1'] == df['winner']).astype(int)

    # -----------------------------
    # 3. Toss features
    # -----------------------------
    df['toss_decision'] = df['toss_decision'].map({'bat': 0, 'field': 1})
    df['toss_team1'] = (df['toss_winner'] == df['team1']).astype(int)

    # -----------------------------
    # 4. Initialize tracking
    # -----------------------------
    teams = list(set(df['team1']).union(set(df['team2'])))

    win_counts = {team: 0 for team in teams}
    match_counts = {team: 0 for team in teams}
    head2head = {}
    recent_results = {team: [] for team in teams}
    win_streak = {team: 0 for team in teams}

    elo = {team: 1500 for team in teams}
    K = 20

    venue_toss_win = {}

    strength_diff = []
    recent_diff = []
    h2h_diff = []
    streak_diff = []
    elo_diff = []
    toss_bias = []

    # -----------------------------
    # 5. Loop through matches
    # -----------------------------
    for _, row in df.iterrows():
        t1, t2, winner = row['team1'], row['team2'], row['winner']
        venue = row['venue']

        # -----------------------------
        # 🔥 USE PRE-COMPUTED STRENGTH
        # -----------------------------
        t1_bat = row.get("team1_batting", 0)
        t2_bat = row.get("team2_batting", 0)

        t1_bowl = row.get("team1_bowling", 0)
        t2_bowl = row.get("team2_bowling", 0)

        strength_diff.append((t1_bat - t2_bat) + (t1_bowl - t2_bowl))

        # -----------------------------
        # Recent form (last 3 matches weighted)
        # -----------------------------
        def weighted_recent(team):
            r = recent_results[team][-3:]
            weights = [3, 2, 1][:len(r)]
            if len(r) == 0:
                return 0.5
            return sum(x*w for x, w in zip(r, weights)) / sum(weights)

        recent_diff.append(weighted_recent(t1) - weighted_recent(t2))

        # -----------------------------
        # Head-to-head
        # -----------------------------
        pair = tuple(sorted([t1, t2]))
        if pair not in head2head:
            head2head[pair] = {t1: 0, t2: 0}

        total = head2head[pair][t1] + head2head[pair][t2]
        h2h = head2head[pair][t1] / total if total > 0 else 0.5
        h2h_diff.append(h2h - 0.5)

        # -----------------------------
        # Win streak
        # -----------------------------
        streak_diff.append(win_streak[t1] - win_streak[t2])

        # -----------------------------
        # ELO rating
        # -----------------------------
        r1 = elo[t1]
        r2 = elo[t2]
        elo_diff.append(r1 - r2)

        exp1 = 1 / (1 + 10 ** ((r2 - r1) / 400))
        s1 = 1 if winner == t1 else 0

        # -----------------------------
        # Toss bias (venue-based)
        # -----------------------------
        if venue not in venue_toss_win:
            venue_toss_win[venue] = {"bat": 0, "field": 0}

        decision = 'bat' if row['toss_decision'] == 0 else 'field'

        total_toss = venue_toss_win[venue]["bat"] + venue_toss_win[venue]["field"]
        bias = venue_toss_win[venue]["field"] / total_toss if total_toss > 0 else 0.5
        toss_bias.append(bias)

        # -----------------------------
        # Update tracking
        # -----------------------------
        match_counts[t1] += 1
        match_counts[t2] += 1
        win_counts[winner] += 1
        head2head[pair][winner] += 1

        recent_results[t1].append(1 if winner == t1 else 0)
        recent_results[t2].append(1 if winner == t2 else 0)

        if winner == t1:
            win_streak[t1] += 1
            win_streak[t2] = 0
        else:
            win_streak[t2] += 1
            win_streak[t1] = 0

        elo[t1] = r1 + K * (s1 - exp1)
        elo[t2] = r2 + K * ((1 - s1) - (1 - exp1))

        venue_toss_win[venue][decision] += 1

    # -----------------------------
    # 6. Add features to dataframe
    # -----------------------------
    df['strength_diff'] = strength_diff
    df['recent_diff'] = recent_diff
    df['h2h_diff'] = h2h_diff
    df['streak_diff'] = streak_diff
    df['elo_diff'] = elo_diff
    df['toss_bias'] = toss_bias

    # -----------------------------
    # 7. Encode venue
    # -----------------------------
    venue_map = {v: i for i, v in enumerate(df['venue'].unique())}
    df['venue_encoded'] = df['venue'].map(venue_map)

    # -----------------------------
    # 8. Final dataset
    # -----------------------------
    df_model = df[[
        'elo_diff',
        'strength_diff',
        'recent_diff',
        'streak_diff',
        'h2h_diff',
        'toss_team1',
        'toss_decision',
        'toss_bias',
        'venue_encoded',
        'team1_win'
    ]]

    return df_model, None