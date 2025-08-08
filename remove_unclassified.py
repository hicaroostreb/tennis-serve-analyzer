import os
import shutil
import pandas as pd

# Caminhos
ROOT_DIR = "tennis_pose_dataset"
IMG_DIR = os.path.join(ROOT_DIR, "images")
NPY_DIR = os.path.join(ROOT_DIR, "keypoints")
CSV_PATH = os.path.join(ROOT_DIR, "annotations", "ATP Tennis Serve Slow Motion Compilation 2020 - Federer - Nadal - Sampras_labels.csv")
OUTPUT_DIR = os.path.join(ROOT_DIR, "organized")

# Estágios em inglês com prefixo numérico nas pastas
STAGE_LABELS = {
    1: "1_start",
    2: "2_release",
    3: "3_loading",
    4: "4_cocking",
    5: "5_acceleration",
    6: "6_contact",
    7: "7_deceleration",
    8: "8_finish"
}

# Cria pastas de saída por estágio com prefixo numérico
for label in STAGE_LABELS.values():
    os.makedirs(os.path.join(OUTPUT_DIR, label), exist_ok=True)

# Lê o CSV
df = pd.read_csv(CSV_PATH)

# Remove os "Unclassified"
df = df[df["stage"] != 0].reset_index(drop=True)

# Atualiza o CSV com novos caminhos
new_filenames = []
new_stages = []

for _, row in df.iterrows():
    filename = row["filename"].replace(".npy", "")
    stage = row["stage"]
    stage_name = STAGE_LABELS[stage]
    dest_dir = os.path.join(OUTPUT_DIR, stage_name)

    src_img = os.path.join(IMG_DIR, f"{filename}.jpg")
    src_npy = os.path.join(NPY_DIR, f"{filename}.npy")
    dst_img = os.path.join(dest_dir, f"{filename}.jpg")
    dst_npy = os.path.join(dest_dir, f"{filename}.npy")

    if os.path.exists(src_img) and os.path.exists(src_npy):
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_npy, dst_npy)

        new_filenames.append(os.path.join(stage_name, f"{filename}.npy"))
        new_stages.append(stage)
    else:
        print(f"Warning: Missing file(s) for {filename}")

# Cria novo dataframe com os caminhos atualizados
df_cleaned = pd.DataFrame({
    "filename": new_filenames,
    "stage": new_stages
})

# Salva o novo CSV sobrescrevendo o antigo
df_cleaned.to_csv(CSV_PATH, index=False)
print(f"Dataset organizado e salvo em: {OUTPUT_DIR}")
print(f"Novo CSV salvo em: {CSV_PATH}")
