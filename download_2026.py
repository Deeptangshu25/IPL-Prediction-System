import kagglehub
import os
import shutil

# -----------------------------
# 1. Download dataset (cache)
# -----------------------------
path = kagglehub.dataset_download("krishd123/ipl-2026-complete-dataset")

print("✅ Downloaded in cache at:")
print(path)

# -----------------------------
# 2. YOUR TARGET FOLDER
# -----------------------------
dest_folder = r"D:\ipl-prediction-system\data"

# Create folder if not exists
os.makedirs(dest_folder, exist_ok=True)

# -----------------------------
# 3. Copy all files
# -----------------------------
for file in os.listdir(path):
    src_file = os.path.join(path, file)
    dest_file = os.path.join(dest_folder, file)

    if os.path.isfile(src_file):
        shutil.copy(src_file, dest_file)
        print(f"📂 Copied: {file} → {dest_folder}")

# -----------------------------
# 4. Rename matches file
# -----------------------------
matches_path = os.path.join(dest_folder, "matches.csv")

if os.path.exists(matches_path):
    new_path = os.path.join(dest_folder, "matches_2026.csv")

    # If already exists → overwrite
    if os.path.exists(new_path):
        os.remove(new_path)

    os.rename(matches_path, new_path)
    print("🔁 Renamed matches.csv → matches_2026.csv")

print("\n🎯 DONE! Check your data folder 🚀")