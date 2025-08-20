# src/pose_detector.py
"""
Detector de pose avançado com filtros e validação
"""
import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from mediapipe.framework.formats import landmark_pb2
from config.settings import config

@dataclass
class PoseData:
    """Estrutura para dados de pose"""
    landmarks: Optional[List[Dict]] = None
    confidence: float = 0.0
    visibility_mask: Optional[List[bool]] = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    timestamp: float = 0.0

class KalmanFilter:
    """Filtro Kalman para suavização de landmarks"""
    def __init__(self, process_noise=0.01, measurement_noise=0.1):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.reset()
    
    def reset(self):
        self.x = None  # Estado atual
        self.P = None  # Covariância do erro
        
    def predict_and_update(self, measurement):
        if self.x is None:
            # Inicialização
            self.x = np.array(measurement, dtype=np.float32)
            self.P = np.eye(len(measurement)) * self.measurement_noise
            return self.x
        
        # Predição
        F = np.eye(len(self.x))  # Modelo de transição
        Q = np.eye(len(self.x)) * self.process_noise  # Ruído do processo
        
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q
        
        # Atualização
        H = np.eye(len(self.x))  # Modelo de observação  
        R = np.eye(len(self.x)) * self.measurement_noise  # Ruído da medição
        
        y = np.array(measurement) - H @ x_pred  # Resíduo
        S = H @ P_pred @ H.T + R  # Covariância do resíduo
        K = P_pred @ H.T @ np.linalg.inv(S)  # Ganho de Kalman
        
        self.x = x_pred + K @ y
        self.P = (np.eye(len(self.x)) - K @ H) @ P_pred
        
        return self.x

class TennisPoseDetector:
    """Detector de pose avançado para análise de tênis"""
    
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=config.mediapipe.static_image_mode,
            model_complexity=config.mediapipe.model_complexity,
            smooth_landmarks=config.mediapipe.smooth_landmarks,
            enable_segmentation=config.mediapipe.enable_segmentation,
            min_detection_confidence=config.mediapipe.min_detection_confidence,
            min_tracking_confidence=config.mediapipe.min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Filtros Kalman para cada landmark (x, y, z)
        self.kalman_filters = {}
        
        # Landmark relevantes para tênis
        self.tennis_landmarks = {
            'left_shoulder': 11, 'right_shoulder': 12,
            'left_elbow': 13, 'right_elbow': 14,
            'left_wrist': 15, 'right_wrist': 16,
            'left_hip': 23, 'right_hip': 24,
            'left_knee': 25, 'right_knee': 26,
            'left_ankle': 27, 'right_ankle': 28,
            'nose': 0, 'left_ear': 7, 'right_ear': 8
        }
        
    def detect_pose(self, frame: np.ndarray, frame_time: float = 0.0) -> PoseData:
        """
        Detecta pose com validação e filtros avançados
        """
        # Converter para RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detecção
        results = self.pose.process(rgb_frame)
        
        pose_data = PoseData(timestamp=frame_time)
        
        if results.pose_landmarks:
            # Extrair landmarks
            landmarks = self._extract_landmarks(results.pose_landmarks)
            
            # Aplicar filtro Kalman
            filtered_landmarks = self._apply_kalman_filter(landmarks)
            
            # Validar qualidade
            confidence, visibility_mask = self._validate_pose_quality(filtered_landmarks)
            
            # Calcular bounding box
            bbox = self._calculate_bbox(filtered_landmarks, frame.shape)
            
            pose_data.landmarks = filtered_landmarks
            pose_data.confidence = confidence
            pose_data.visibility_mask = visibility_mask
            pose_data.bbox = bbox
            
        return pose_data
    
    def _extract_landmarks(self, pose_landmarks) -> List[Dict]:
        """Extrai landmarks em formato estruturado"""
        landmarks = []
        for idx, landmark in enumerate(pose_landmarks.landmark):
            landmarks.append({
                'id': idx,
                'x': landmark.x,
                'y': landmark.y, 
                'z': landmark.z,
                'visibility': landmark.visibility
            })
        return landmarks
    
    def _apply_kalman_filter(self, landmarks: List[Dict]) -> List[Dict]:
        """Aplica filtro Kalman para suavização"""
        filtered_landmarks = []
        
        for i, landmark in enumerate(landmarks):
            if i not in self.kalman_filters:
                self.kalman_filters[i] = KalmanFilter(
                    config.analysis.kalman_process_noise,
                    config.analysis.kalman_measurement_noise
                )
            
            # Aplicar filtro apenas em x, y, z (não na visibility)
            coords = [landmark['x'], landmark['y'], landmark['z']]
            filtered_coords = self.kalman_filters[i].predict_and_update(coords)
            
            filtered_landmark = landmark.copy()
            filtered_landmark['x'] = float(filtered_coords[0])
            filtered_landmark['y'] = float(filtered_coords[1])
            filtered_landmark['z'] = float(filtered_coords[2])
            
            filtered_landmarks.append(filtered_landmark)
            
        return filtered_landmarks
    
    def _validate_pose_quality(self, landmarks: List[Dict]) -> Tuple[float, List[bool]]:
        """Valida qualidade da pose detectada"""
        if not landmarks:
            return 0.0, []
            
        # Calcular confidence baseado na visibility dos landmarks importantes
        important_landmarks = [11, 12, 13, 14, 15, 16, 23, 24]  # Ombros, cotovelos, pulsos, quadris
        
        total_confidence = 0.0
        valid_landmarks = 0
        visibility_mask = []
        
        for landmark in landmarks:
            visibility = landmark['visibility']
            is_visible = visibility > 0.5
            visibility_mask.append(is_visible)
            
            if landmark['id'] in important_landmarks and is_visible:
                total_confidence += visibility
                valid_landmarks += 1
        
        # Confidence final baseado nos landmarks importantes
        overall_confidence = total_confidence / len(important_landmarks) if important_landmarks else 0.0
        
        return float(overall_confidence), visibility_mask
    
    def _calculate_bbox(self, landmarks: List[Dict], frame_shape: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
        """Calcula bounding box da pessoa"""
        if not landmarks:
            return (0, 0, 0, 0)
            
        height, width = frame_shape[:2]
        
        # Encontrar min/max coordinates
        x_coords = [lm['x'] * width for lm in landmarks if lm['visibility'] > 0.5]
        y_coords = [lm['y'] * height for lm in landmarks if lm['visibility'] > 0.5]
        
        if not x_coords or not y_coords:
            return (0, 0, 0, 0)
            
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        
        # Adicionar margem
        margin = 20
        x_min = max(0, x_min - margin)
        y_min = max(0, y_min - margin)
        x_max = min(width, x_max + margin)
        y_max = min(height, y_max + margin)
        
        return (x_min, y_min, x_max - x_min, y_max - y_min)
    
    def draw_skeleton(self, frame: np.ndarray, pose_data: PoseData, 
                     show_confidence: bool = True) -> np.ndarray:
        """Desenha skeleton avançado com informações de qualidade"""
        if not pose_data.landmarks:
            return frame
            
        height, width = frame.shape[:2]
        annotated_frame = frame.copy()
        
        # Converter landmarks para formato NormalizedLandmarkList do MediaPipe
        proto_landmarks = landmark_pb2.NormalizedLandmarkList()
        for landmark in pose_data.landmarks:
            proto_landmarks.landmark.add(
                x=landmark['x'],
                y=landmark['y'],
                z=landmark['z'],
                visibility=landmark['visibility']
            )

        # Desenhar conexões
        self.mp_drawing.draw_landmarks(
            annotated_frame,
            proto_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=2, circle_radius=3
            ),
            connection_drawing_spec=self.mp_drawing.DrawingSpec(
                color=(255, 255, 255), thickness=2
            )
        )
        
        # Desenhar bounding box
        if pose_data.bbox and pose_data.bbox != (0, 0, 0, 0):
            x, y, w, h = pose_data.bbox
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
        
        # Mostrar informações de confidence
        if show_confidence:
            confidence_text = f"Confidence: {pose_data.confidence:.2f}"
            cv2.putText(annotated_frame, confidence_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return annotated_frame
    
    def get_landmark_by_name(self, landmarks: List[Dict], name: str) -> Optional[Dict]:
        """Obtém landmark específico por nome"""
        if name not in self.tennis_landmarks:
            return None
            
        landmark_id = self.tennis_landmarks[name]
        if landmark_id < len(landmarks):
            return landmarks[landmark_id]
        return None
    
    def reset_filters(self):
        """Reseta filtros Kalman (usar entre vídeos diferentes)"""
        self.kalman_filters.clear()
    
    def __del__(self):
        """Cleanup"""
        if hasattr(self, 'pose'):
            self.pose.close()
