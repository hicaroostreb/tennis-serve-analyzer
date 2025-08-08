import os
import pandas as pd

ROOT_DIR = "tennis_pose_dataset"
OLD_SUBSTR = "ATP Tennis Serve Slow Motion Compilation 2020 - Federer - Nadal - Sampras"
NEW_SUBSTR = "serve"

def rename_files():
    print(f"Renaming files in {ROOT_DIR} replacing '{OLD_SUBSTR}' by '{NEW_SUBSTR}'...\n")
    for subdir, dirs, files in os.walk(ROOT_DIR):
        for filename in files:
            if OLD_SUBSTR in filename:
                old_path = os.path.join(subdir, filename)
                new_filename = filename.replace(OLD_SUBSTR, NEW_SUBSTR)
                new_path = os.path.join(subdir, new_filename)

                print(f"Renaming:\n  {old_path}\n  → {new_path}\n")
                os.rename(old_path, new_path)

def update_csv_files():
    # Procura arquivos CSV na pasta annotations e no root
    csv_paths = []
    for subdir, dirs, files in os.walk(ROOT_DIR):
        for file in files:
            if file.endswith(".csv"):
                csv_paths.append(os.path.join(subdir, file))

    for csv_path in csv_paths:
        print(f"Updating CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        if "filename" in df.columns:
            df["filename"] = df["filename"].str.replace(OLD_SUBSTR, NEW_SUBSTR, regex=False)
            df.to_csv(csv_path, index=False)
            print(f"Updated CSV saved: {csv_path}\n")
        else:
            print(f"Skipped CSV (no 'filename' column): {csv_path}\n")

if __name__ == "__main__":
    rename_files()
    update_csv_files()
    print("✅ Renaming and CSV updates complete.")
