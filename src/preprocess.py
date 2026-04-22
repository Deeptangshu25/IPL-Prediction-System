import pandas as pd

def load_and_clean(path):
    # -----------------------------
    # 1. Load dataset
    # -----------------------------
    df = pd.read_csv(path)

    # -----------------------------
    # 2. Drop useless columns
    # -----------------------------
    df = df.drop(columns=[
        'id', 'umpire1', 'umpire2', 'method'
    ], errors='ignore')

    # -----------------------------
    # 3. Drop rows with critical missing values
    # -----------------------------
    df = df.dropna(subset=['winner', 'toss_winner', 'toss_decision'])

    # -----------------------------
    # 4. Fill non-critical missing values
    # -----------------------------
    df['city'] = df['city'].fillna('Unknown')

    # -----------------------------
    # 5. Normalize text (lowercase + strip)
    # -----------------------------
    for col in ['team1', 'team2', 'winner', 'toss_winner']:
        df[col] = df[col].str.strip().str.lower()

    # -----------------------------
    # 6. Fix ONLY actual name inconsistencies
    # -----------------------------
    team_map = {
        # Delhi rename
        'delhi daredevils': 'Delhi Capitals',
        'delhi capitals': 'Delhi Capitals',

        # Punjab rename
        'kings xi punjab': 'Punjab Kings',
        'punjab kings': 'Punjab Kings',

        # RCB rename
        'royal challengers bangalore': 'Royal Challengers Bengaluru',
        'royal challengers bengaluru': 'Royal Challengers Bengaluru',

        # Rising Pune typo fix
        'rising pune supergiant': 'Rising Pune Supergiants',
        'rising pune supergiants': 'Rising Pune Supergiants'
    }

    for col in ['team1', 'team2', 'winner', 'toss_winner']:
        df[col] = df[col].replace(team_map)

    # -----------------------------
    # 7. Convert to proper title case
    # -----------------------------
    for col in ['team1', 'team2', 'winner', 'toss_winner']:
        df[col] = df[col].str.title()

    # -----------------------------
    # 8. Reset index
    # -----------------------------
    df = df.reset_index(drop=True)

    return df