import os
import cv2
import pandas as pd

# Caminhos
IMG_DIR = "tennis_pose_dataset/images"
CSV_PATH = "tennis_pose_dataset\\annotations\\ATP Tennis Serve Slow Motion Compilation 2020 - Federer - Nadal - Sampras_labels.csv"

# Estágios em inglês organizados por fase biomecânica
STAGE_LABELS = {
    0: "Unclassified",
    1: "Start",           # Phase 1 - Preparation
    2: "Release",
    3: "Loading",
    4: "Cocking",
    5: "Acceleration",    # Phase 2 - Acceleration
    6: "Contact",
    7: "Deceleration",    # Phase 3 - Follow-through
    8: "Finish"
}


def print_instructions():
    print("\nPose Classification Instructions:")
    print("Press the number corresponding to the stage (1-8).")
    print("0 = Unclassified")
    for i in range(1, 9):
        print(f"{i} = {STAGE_LABELS[i]}")
    print("\nControls:")
    print("[s] Save and exit")
    print("[p] Previous frame")
    print("[q] Quit without saving\n")


def display_image_with_label(image_path, stage_text, idx, total):
    img = cv2.imread(image_path)
    if img is None:
        return None

    label_text = f"Frame {idx+1}/{total} - Current stage: {stage_text}"
    cv2.putText(
        img, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 0), 2, cv2.LINE_AA
    )
    return img


def classify_poses():
    df = pd.read_csv(CSV_PATH)

    # Garante que a coluna 'stage_name' exista e esteja sincronizada
    if "stage_name" not in df.columns:
        df["stage_name"] = df["stage"].map(STAGE_LABELS).fillna("Unknown")

    total_frames = len(df)
    idx = 0

    print_instructions()

    while idx < total_frames:
        row = df.iloc[idx]
        filename = row["filename"].replace(".npy", ".jpg")
        image_path = os.path.join(IMG_DIR, filename)

        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            idx += 1
            continue

        current_stage = STAGE_LABELS.get(row["stage"], "Unknown")
        image = display_image_with_label(image_path, current_stage, idx, total_frames)

        if image is None:
            print(f"Could not load image: {image_path}")
            idx += 1
            continue

        cv2.imshow("Manual Pose Classification", image)
        key = cv2.waitKey(0) & 0xFF

        if key == ord('q'):
            print("Exiting without saving...")
            break

        elif key == ord('s'):
            df.to_csv(CSV_PATH, index=False)
            print(f"Saved annotations to: {CSV_PATH}")
            break

        elif key == ord('p'):
            idx = max(0, idx - 1)
            continue

        elif 48 <= key <= 56:  # keys '0' to '8'
            stage_number = key - 48
            stage_name = STAGE_LABELS.get(stage_number, "Unknown")
            df.at[idx, "stage"] = stage_number
            df.at[idx, "stage_name"] = stage_name
            print(f"Frame {idx+1}: Stage set to {stage_name}")
            idx += 1

        else:
            print("Invalid key. Use numbers 0-8, or keys: [s] save, [p] previous, [q] quit.")

    cv2.destroyAllWindows()
    df.to_csv(CSV_PATH, index=False)
    print("Finished. Annotations saved.")


if __name__ == "__main__":
    classify_poses()
