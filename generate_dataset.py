import os
from datetime import timedelta

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Configurações
VIDEO_DIR = "tennis_pose_dataset/videos"
KP_DIR = "tennis_pose_dataset/keypoints"
IMG_DIR = "tennis_pose_dataset/images"
ANNOTATIONS_DIR = "tennis_pose_dataset/annotations"
FRAME_INTERVAL = 10  # processa 1 em cada 10 frames
TARGET_SIZE = 640

# Mapeamento dos estágios para nomes legíveis
STAGE_NAMES_MAP = {
    0: "Não classificado",
    1: "Início",
    2: "Liberação da Bola",
    3: "Carregamento",
    4: "Cocking",
    5: "Aceleração",
    6: "Contato",
    7: "Desaceleração",
    8: "Finalização",
}

# Criar pastas se não existirem
os.makedirs(KP_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

model = YOLO("yolo11x-pose.pt")

SKELETON_CONNECTIONS = [
    # Head
    (0, 1), (0, 2),  # nose → eyes
    (1, 3), (2, 4),  # eyes → ears

    # Upper body
    (5, 6),          # shoulders
    (5, 7), (7, 9),  # left arm
    (6, 8), (8, 10),  # right arm

    # Torso
    (5, 11), (6, 12),  # shoulders → hips
    (11, 12),          # hips

    # Legs
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
]


def resize_and_pad(image, target_size=TARGET_SIZE):
    """Redimensiona mantendo proporção e adiciona padding para target_size x target_size."""
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))

    padded = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    padded[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    return padded, scale, x_offset, y_offset


def draw_pose(image, keypoints):
    keypoints = keypoints.astype(int)
    for i, j in SKELETON_CONNECTIONS:
        if all(keypoints[i] > 0) and all(keypoints[j] > 0):
            cv2.line(image, tuple(keypoints[i]), tuple(keypoints[j]), (0, 255, 255), 2)

    for x, y in keypoints:
        if x > 0 and y > 0:
            cv2.circle(image, (x, y), 3, (0, 0, 255), -1)

    return image


def process_video(video_path):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    labels = []
    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_INTERVAL == 0:
            resized_frame, scale, x_offset, y_offset = resize_and_pad(frame, TARGET_SIZE)

            results = model.predict(source=resized_frame, save=False, verbose=False)
            kpts_obj = results[0].keypoints

            if kpts_obj is not None and len(kpts_obj.xy) > 0:
                keypoints_resized = kpts_obj.xy[0].cpu().numpy()

                # Ajusta keypoints para escala da imagem original
                keypoints_original = (keypoints_resized - np.array([x_offset, y_offset])) / scale

                fname_base = f"{video_name}_frame{saved_idx:04d}"
                np.save(os.path.join(KP_DIR, f"{fname_base}.npy"), keypoints_original)

                timestamp = str(timedelta(seconds=frame_idx / fps))[:11]

                # Inclui o nome do estágio no CSV junto com o número (0 = não classificado)
                labels.append([
                    f"{fname_base}.npy",
                    0,
                    STAGE_NAMES_MAP[0],
                    timestamp,
                    video_name,
                ])

                # Desenha pose na imagem REDIMENSIONADA
                pose_img = draw_pose(resized_frame.copy(), keypoints_resized)
                cv2.imwrite(os.path.join(IMG_DIR, f"{fname_base}.jpg"), pose_img)

                saved_idx += 1

        frame_idx += 1

    cap.release()

    df = pd.DataFrame(labels, columns=["filename", "stage", "stage_name", "timestamp", "video"])
    output_csv = os.path.join(ANNOTATIONS_DIR, f"{video_name}_labels.csv")
    df.to_csv(output_csv, index=False)
    print(f"[✓] Labels salvos em {output_csv}")


def main():
    videos = [f for f in os.listdir(VIDEO_DIR) if f.lower().endswith(".mp4")]
    if not videos:
        print("Nenhum vídeo .mp4 encontrado na pasta", VIDEO_DIR)
        return

    for video_file in videos:
        print(f"Processando vídeo: {video_file}")
        video_path = os.path.join(VIDEO_DIR, video_file)
        process_video(video_path)


if __name__ == "__main__":
    main()
