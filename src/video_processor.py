# src/video_processor.py
"""
Processador de vídeo para análise biomecânica.
"""
import cv2
import os
from tqdm import tqdm
from src.pose_detector import TennisPoseDetector
from src.angle_calculator import BiomechanicalAnalyzer
from config.settings import config

class VideoProcessor:
    def __init__(self, pose_detector: TennisPoseDetector, angle_calculator: BiomechanicalAnalyzer):
        self.pose_detector = pose_detector
        self.angle_calculator = angle_calculator
        
    def process_video(self, input_path: str, output_path: str):
        """
        Processa um vídeo para detectar poses, calcular ângulos e gerar um vídeo anotado.
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise IOError(f"Não foi possível abrir o vídeo: {input_path}")

        # Configurações do vídeo de saída
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_data_list = []
        
        self.pose_detector.reset_filters()

        with tqdm(total=total_frames, desc="Processando Vídeo") as pbar:
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                timestamp = frame_count / fps
                
                # Detecta pose
                pose_data = self.pose_detector.detect_pose(frame, timestamp)
                
                # Calcula ângulos e métricas
                angles = {}
                if pose_data.landmarks:
                    angles = self.angle_calculator.extract_key_angles(pose_data.landmarks, timestamp)

                # Armazena dados do frame
                frame_data_list.append({
                    'frame': frame_count,
                    'timestamp': timestamp,
                    'pose_data': pose_data,
                    'angles': angles
                })
                
                # Desenha skeleton e informações no frame
                annotated_frame = self.pose_detector.draw_skeleton(frame, pose_data)
                self._draw_info_on_frame(annotated_frame, frame_count, angles)
                
                out.write(annotated_frame)
                pbar.update(1)
                frame_count += 1
        
        cap.release()
        out.release()
        
        return frame_data_list

    def _draw_info_on_frame(self, frame, frame_count, angles):
        """Desenha informações de análise no frame."""
        # Fundo para o texto
        cv2.rectangle(frame, (5, 5), (300, 150), (0, 0, 0, 128), -1)

        # Informações básicas
        cv2.putText(frame, f'Frame: {frame_count}', (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Ângulos
        if angles:
            y_offset = 60
            for angle_name, angle_data in list(angles.items())[:3]: # Mostra os 3 primeiros
                if angle_data.confidence > 0.5:
                    text = f'{angle_data.joint_name}: {angle_data.value:.1f} deg'
                    cv2.putText(frame, text, (10, y_offset), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                    y_offset += 25
