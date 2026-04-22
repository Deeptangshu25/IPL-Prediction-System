import pandas as pd

# Load dataset
df = pd.read_csv("data/matches.csv")

# Show basic data
print("FIRST 5 ROWS:\n", df.head())

print("\nSHAPE:", df.shape)

print("\nCOLUMNS:\n", df.columns)

print("\nINFO:\n")
print(df.info())

print("\nMISSING VALUES:\n", df.isnull().sum())