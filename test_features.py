from src.preprocess import load_and_clean
from src.feature_engineering import create_features

df = load_and_clean("data/matches.csv")
df_model, team_map = create_features(df)

print(df_model.head())
print("\nShape:", df_model.shape)