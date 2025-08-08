import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# --- CONFIGURAÇÕES GLOBAIS ---
MODEL_PATH = "yolo11n-pose.pt"
ROOT_DIR = Path("tennis_pose_dataset")
VIDEOS_DIR = ROOT_DIR / "videos"
LEFT_DATASET = ROOT_DIR / "final_dataset" / "left_handed"
RIGHT_DATASET = ROOT_DIR / "final_dataset" / "right_handed"
OUTPUT_DIR = ROOT_DIR / "analysis_results"

STAGE_NAMES = {
    1: "Start", 2: "Release", 3: "Loading", 4: "Cocking", 
    5: "Acceleration", 6: "Contact", 7: "Deceleration", 8: "Finish"
}

SKELETON_CONNECTIONS = [
    [0, 1], [0, 2], [1, 3], [2, 4], [0, 5], [0, 6], [5, 6], [5, 11], [6, 12], 
    [11, 12], [5, 7], [7, 9], [6, 8], [8, 10], [11, 13], [13, 15], [12, 14], [14, 16]
]

class TennisServeAnalyzer:
    def __init__(self, target_width=640):
        print("🎾 Inicializando Analisador de Saque de Tênis...")
        self.target_width = target_width
        self.pose_model = YOLO(MODEL_PATH)
        print(f"✅ Modelo YOLO carregado: {MODEL_PATH}")
        self.stage_classifier = None
        self.scaler = StandardScaler()
        self.expected_features = None
        OUTPUT_DIR.mkdir(exist_ok=True)
    
    def train_stage_classifier(self):
        print("\n🧠 Treinando classificador de estágios...")
        all_keypoints, all_stages = [], []
        for dataset_dir in [LEFT_DATASET, RIGHT_DATASET]:
            if not dataset_dir.exists(): continue
            annotations_file = dataset_dir / "annotations.csv"
            if not annotations_file.exists(): continue
            df = pd.read_csv(annotations_file)
            for _, row in df.iterrows():
                npy_path = dataset_dir / "keypoints" / Path(row['filename']).name
                if npy_path.exists():
                    keypoints = np.load(npy_path)
                    if keypoints.shape[1] == 3: keypoints = keypoints[:, :2]
                    if keypoints.shape[1] == 2:
                        all_keypoints.append(keypoints.flatten())
                        all_stages.append(row['stage'])
        if not all_keypoints:
            print("❌ Nenhum dado de treinamento encontrado!")
            return False
        X, y = np.array(all_keypoints), np.array(all_stages)
        X_scaled = self.scaler.fit_transform(X)
        self.stage_classifier = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        self.stage_classifier.fit(X_scaled, y)
        self.expected_features = X.shape[1]
        return True

    def extract_keypoints_from_video(self, video_path, is_portrait):
        print(f"\n🎬 Processando vídeo: {video_path.name}...")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Erro ao abrir vídeo: {video_path}")
            return None, None

        frames_for_processing = []
        keypoints_for_processing = []
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            # Padroniza o frame para LANDSCAPE usando métodos universais
            if is_portrait:
                # Equivalente a cv2.ROTATE_90_CLOCKWISE
                frame_landscape = cv2.transpose(frame)
                frame_landscape = cv2.flip(frame_landscape, 1) # Flip 1 = horizontal
            else:
                frame_landscape = frame
            
            h, w, _ = frame_landscape.shape
            aspect_ratio = h / w
            target_h = int(self.target_width * aspect_ratio)
            frame_resized = cv2.resize(frame_landscape, (self.target_width, target_h))
            
            results = self.pose_model(frame_resized, verbose=False)
            
            if (hasattr(results[0], 'keypoints') and results[0].keypoints and len(results[0].keypoints.xy) > 0):
                keypoints_small = results[0].keypoints.xy[0].cpu().numpy()
                if keypoints_small.shape[0] == 17:
                    scale_w, scale_h = w / self.target_width, h / target_h
                    keypoints_rescaled = keypoints_small.copy()
                    keypoints_rescaled[:, 0] *= scale_w
                    keypoints_rescaled[:, 1] *= scale_h
                    
                    frames_for_processing.append(frame_landscape)
                    keypoints_for_processing.append(keypoints_rescaled)
        
        cap.release()
        print(f"✅ Processados {len(frames_for_processing)} frames com pose detectada.")
        return frames_for_processing, keypoints_for_processing

    def predict_stages(self, keypoints_list):
        if not self.stage_classifier: return []
        stages = []
        for keypoints in keypoints_list:
            features = keypoints.flatten()
            if len(features) != self.expected_features: continue
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            stages.append(self.stage_classifier.predict(features_scaled)[0])
        return stages

    def is_left_handed(self, keypoints):
        left_wrist_x, right_wrist_x = keypoints[9, 0], keypoints[10, 0]
        if left_wrist_x == 0 or right_wrist_x == 0: return False
        return left_wrist_x > right_wrist_x

    def draw_pose(self, frame, keypoints, stage_name):
        frame_copy = frame.copy()
        colors = {'head': (0, 255, 255), 'torso': (255, 100, 100), 'arms': (100, 255, 100), 'legs': (100, 100, 255)}
        for pt1_idx, pt2_idx in SKELETON_CONNECTIONS:
            pt1, pt2 = keypoints[pt1_idx], keypoints[pt2_idx]
            if pt1[0] > 1 and pt1[1] > 1 and pt2[0] > 1 and pt2[1] > 1:
                c = colors['legs'];
                if pt1_idx <= 4 or pt2_idx <= 4: c = colors['head']
                elif pt1_idx in [5, 6, 11, 12] or pt2_idx in [5, 6, 11, 12]: c = colors['torso']
                elif any(i in [5,7,9,6,8,10] for i in [pt1_idx, pt2_idx]): c = colors['arms']
                cv2.line(frame_copy, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), c, 3)
        for i, point in enumerate(keypoints):
            if point[0] > 1 and point[1] > 1:
                c = colors['legs'];
                if i <= 4: c = colors['head']
                elif i in [5, 6, 11, 12]: c = colors['torso']
                elif i in [5,7,9,6,8,10]: c = colors['arms']
                cv2.circle(frame_copy, (int(point[0]), int(point[1])), 8, c, -1)
                cv2.circle(frame_copy, (int(point[0]), int(point[1])), 10, (255, 255, 255), 2)
        font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3
        text = f"Stage {stage_name}"
        text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(frame_copy, (10, 10), (20 + text_size[0], 25 + text_size[1]), (0, 0, 0), -1)
        cv2.putText(frame_copy, text, (20, 15 + text_size[1]), font, font_scale, (255, 255, 255), thickness)
        return frame_copy

    def select_representative_frames(self, keypoints_list, predicted_stages):
        stage_frames = {}
        for i, stage in enumerate(predicted_stages):
            if stage not in stage_frames: stage_frames[stage] = i
        missing = [s for s in range(1, 9) if s not in stage_frames]
        if missing:
            print(f"⚠️ Estágios não encontrados: {missing}. Preenchendo com frames distribuídos.")
            total_frames = len(keypoints_list)
            for m_stage in missing:
                frame_idx = min(int((m_stage - 1) / 7.0 * total_frames), total_frames - 1)
                if m_stage not in stage_frames: stage_frames[m_stage] = frame_idx
        return stage_frames

    def analyze_video(self, video_path, is_portrait):
        print(f"\n🎾 === ANÁLISE COMPLETA DO VÍDEO: {video_path.name} ===")
        print(f"Orientação definida: {'PORTRAIT (em pé)' if is_portrait else 'LANDSCAPE (deitado)'}")
        
        if not self.stage_classifier and not self.train_stage_classifier(): return
        
        frames_proc, keypoints_proc = self.extract_keypoints_from_video(video_path, is_portrait)
        
        if not frames_proc:
            print("❌ Nenhum frame com pose foi detectado! Análise encerrada.")
            return

        predicted_stages = self.predict_stages(keypoints_proc)
        if not predicted_stages:
            print("❌ Não foi possível prever estágios. Análise encerrada.")
            return

        handedness = "Destro"
        contact_indices = [i for i, s in enumerate(predicted_stages) if s == 6]
        check_idx = contact_indices[0] if contact_indices else 0
        handedness = "Canhoto" if self.is_left_handed(keypoints_proc[check_idx]) else "Destro"
        print(f"🎯 Jogador identificado como: {handedness}")
        
        stage_frames_indices = self.select_representative_frames(keypoints_proc, predicted_stages)
        
        video_name = Path(video_path).stem
        output_subdir = OUTPUT_DIR / f"{video_name}_analysis"
        output_subdir.mkdir(exist_ok=True)
        print(f"\n💾 Salvando análise em: {output_subdir}")
        
        for stage in sorted(stage_frames_indices.keys()):
            frame_idx = stage_frames_indices[stage]
            frame_to_draw_on = frames_proc[frame_idx]
            keypoints = keypoints_proc[frame_idx]
            stage_name = f"{stage}: {STAGE_NAMES[stage]}"
            
            image_with_pose_landscape = self.draw_pose(frame_to_draw_on, keypoints, stage_name)
            
            # LÓGICA FINAL E CORRETA COM MÉTODOS UNIVERSAIS
            if is_portrait:
                # Equivalente a cv2.ROTATE_90_COUNTER_CLOCKWISE
                final_image_to_save = cv2.transpose(image_with_pose_landscape)
                final_image_to_save = cv2.flip(final_image_to_save, 0) # Flip 0 = vertical
            else:
                final_image_to_save = image_with_pose_landscape
                
            output_path = output_subdir / f"stage_{stage}_{STAGE_NAMES[stage].lower()}.jpg"
            cv2.imwrite(str(output_path), final_image_to_save)
            print(f"✅ Stage {stage} ({STAGE_NAMES[stage]}): Imagem salva.")

        print(f"\n🎉 ANÁLISE CONCLUÍDA! Verifique a pasta {output_subdir}")

def main():
    print("🎾 === INICIANDO ANALISADOR DE SAQUE DE TÊNIS ===\n")
    analyzer = TennisServeAnalyzer()
    
    if not VIDEOS_DIR.exists():
        VIDEOS_DIR.mkdir()
        print(f"❌ Diretório de vídeos não encontrado. Criei em '{VIDEOS_DIR}'. Adicione seus vídeos e rode novamente.")
        return
        
    videos = [p for ext in ['.mp4', '.avi', '.mov', '.mkv'] for p in VIDEOS_DIR.glob(f"*{ext}")]
    if not videos:
        print(f"❌ Nenhum vídeo encontrado em {VIDEOS_DIR}.")
        return

    print("📹 Vídeos encontrados:")
    for i, video in enumerate(videos, 1): print(f"  {i}. {video.name}")
    
    video_to_analyze = videos[0]
    if len(videos) > 1:
        try:
            choice = input(f"\nDigite o número do vídeo para analisar (1-{len(videos)}): ")
            video_to_analyze = videos[int(choice) - 1]
        except (ValueError, IndexError):
            print("⚠️ Escolha inválida. Analisando o primeiro vídeo.")

    is_portrait = False
    print("\n" + "="*50)
    print("IMPORTANTE: Qual a orientação do vídeo original?")
    choice = input("Digite 'p' se o vídeo foi gravado EM PÉ (portrait, como no celular)\n"
                   "Digite 'l' se o vídeo foi gravado DEITADO (landscape, como numa TV)\n"
                   "Sua escolha: ").lower().strip()
    
    if choice == 'p':
        is_portrait = True
    elif choice == 'l':
        is_portrait = False
    else:
        print("⚠️ Escolha inválida. Assumindo que o vídeo é landscape (deitado).")
    print("="*50 + "\n")
    
    analyzer.analyze_video(video_to_analyze, is_portrait)

if __name__ == "__main__":
    main()