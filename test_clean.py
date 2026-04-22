from src.preprocess import load_and_clean

# Load cleaned data
df = load_and_clean("data/matches.csv")

# -----------------------------
# 1. Shape
# -----------------------------
print("Shape:", df.shape)

# -----------------------------
# 2. Missing values
# -----------------------------
print("\nMissing values:\n", df.isnull().sum())

# -----------------------------
# 3. Unique teams
# -----------------------------
teams = set(df['team1']).union(set(df['team2']))
print("\nTeams:\n", teams)