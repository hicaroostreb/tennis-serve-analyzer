# src/angle_calculator.py
"""
Calculadora avançada de métricas biomecânicas
"""
import numpy as np
import math
from typing import List, Dict, Optional, Tuple
from scipy.signal import savgol_filter
from dataclasses import dataclass
from config.settings import config

@dataclass
class AngleData:
    """Estrutura para dados de ângulo"""
    value: float
    confidence: float
    joint_name: str
    timestamp: float

class BiomechanicalAnalyzer:
    """Analisador biomecânico avançado para tênis"""
    
    def __init__(self):
        # Mapeamento otimizado para análise de saque
        self.key_landmarks = {
            'left_shoulder': 11, 'right_shoulder': 12,
            'left_elbow': 13, 'right_elbow': 14,  
            'left_wrist': 15, 'right_wrist': 16,
            'left_hip': 23, 'right_hip': 24,
            'left_knee': 25, 'right_knee': 26,
            'left_ankle': 27, 'right_ankle': 28,
            'nose': 0
        }
        
        # Buffer para cálculos temporais
        self.angle_history = {}
        
    def calculate_angle_3d(self, point1: np.ndarray, point2: np.ndarray, 
                          point3: np.ndarray) -> float:
        """
        Calcula ângulo 3D entre três pontos com maior precisão
        """
        # Vetores
        vector1 = point1 - point2
        vector2 = point3 - point2
        
        # Produto escalar e normas
        dot_product = np.dot(vector1, vector2)
        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)
        
        # Evitar divisão por zero
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        # Cálculo do ângulo
        cos_angle = dot_product / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Evitar erros numéricos
        
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)
        
        return float(angle_deg)
    
    def calculate_2d_angle(self, point1: Tuple[float, float], 
                          point2: Tuple[float, float],
                          point3: Tuple[float, float]) -> float:
        """
        Calcula ângulo 2D (útil para análises no plano sagital)
        """
        # Converter para arrays numpy
        p1 = np.array(point1)
        p2 = np.array(point2)  
        p3 = np.array(point3)
        
        # Vetores
        v1 = p1 - p2
        v2 = p3 - p2
        
        # Ângulo
        angle = np.arctan2(np.cross(v1, v2), np.dot(v1, v2))
        return float(np.degrees(angle))
    
    def extract_key_angles(self, landmarks: List[Dict], timestamp: float = 0.0) -> Dict[str, AngleData]:
        """
        Extrai todos os ângulos biomecânicos relevantes para tênis
        """
        if not landmarks:
            return {}
            
        angles = {}
        
        # Converter landmarks para pontos 3D
        points_3d = {}
        points_2d = {}
        
        for name, idx in self.key_landmarks.items():
            if idx < len(landmarks):
                lm = landmarks[idx]
                points_3d[name] = np.array([lm['x'], lm['y'], lm['z']])
                points_2d[name] = (lm['x'], lm['y'])
        
        # === ÂNGULOS DO BRAÇO DIREITO (assumindo saque destro) ===
        
        # Ângulo do cotovelo direito (pulso-cotovelo-ombro)
        if all(p in points_3d for p in ['right_wrist', 'right_elbow', 'right_shoulder']):
            angle = self.calculate_angle_3d(
                points_3d['right_wrist'],
                points_3d['right_elbow'], 
                points_3d['right_shoulder']
            )
            confidence = min(landmarks[16]['visibility'], landmarks[14]['visibility'], landmarks[12]['visibility'])
            angles['right_elbow'] = AngleData(angle, confidence, 'Right Elbow', timestamp)
        
        # Ângulo do ombro direito (cotovelo-ombro-quadril)  
        if all(p in points_3d for p in ['right_elbow', 'right_shoulder', 'right_hip']):
            angle = self.calculate_angle_3d(
                points_3d['right_elbow'],
                points_3d['right_shoulder'],
                points_3d['right_hip']
            )
            confidence = min(landmarks[14]['visibility'], landmarks[12]['visibility'], landmarks[24]['visibility'])
            angles['right_shoulder'] = AngleData(angle, confidence, 'Right Shoulder', timestamp)
        
        # === ÂNGULOS DO TRONCO ===
        
        # Ângulo do tronco (ombro-quadril-joelho)
        if all(p in points_3d for p in ['right_shoulder', 'right_hip', 'right_knee']):
            angle = self.calculate_angle_3d(
                points_3d['right_shoulder'],
                points_3d['right_hip'],
                points_3d['right_knee']
            )
            confidence = min(landmarks[12]['visibility'], landmarks[24]['visibility'], landmarks[26]['visibility'])
            angles['trunk'] = AngleData(angle, confidence, 'Trunk', timestamp)
        
        # === ÂNGULOS DAS PERNAS ===
        
        # Ângulo do joelho direito
        if all(p in points_3d for p in ['right_ankle', 'right_knee', 'right_hip']):
            angle = self.calculate_angle_3d(
                points_3d['right_ankle'],
                points_3d['right_knee'],
                points_3d['right_hip'] 
            )
            confidence = min(landmarks[28]['visibility'], landmarks[26]['visibility'], landmarks[24]['visibility'])
            angles['right_knee'] = AngleData(angle, confidence, 'Right Knee', timestamp)
        
        # Ângulo do joelho esquerdo  
        if all(p in points_3d for p in ['left_ankle', 'left_knee', 'left_hip']):
            angle = self.calculate_angle_3d(
                points_3d['left_ankle'],
                points_3d['left_knee'],
                points_3d['left_hip']
            )
            confidence = min(landmarks[27]['visibility'], landmarks[25]['visibility'], landmarks[23]['visibility'])
            angles['left_knee'] = AngleData(angle, confidence, 'Left Knee', timestamp)
        
        # === ÂNGULOS ESPECÍFICOS DO TÊNIS ===
        
        # Separação dos ombros (indicador de rotação do tronco)
        if all(p in points_2d for p in ['left_shoulder', 'right_shoulder', 'nose']):
            # Calcular linha dos ombros vs linha central do corpo
            shoulder_line = np.array(points_2d['right_shoulder']) - np.array(points_2d['left_shoulder'])
            body_center = np.array(points_2d['nose'])  # Aproximação
            
            # Ângulo da linha dos ombros com horizontal
            shoulder_angle = np.degrees(np.arctan2(shoulder_line[1], shoulder_line[0]))
            angles['shoulder_rotation'] = AngleData(abs(shoulder_angle), 0.8, 'Shoulder Rotation', timestamp)
        
        # Armazenar para cálculos temporais
        self._update_history(angles, timestamp)
        
        return angles
    
    def _update_history(self, angles: Dict[str, AngleData], timestamp: float):
        """Atualiza histórico de ângulos para análises temporais"""
        for angle_name, angle_data in angles.items():
            if angle_name not in self.angle_history:
                self.angle_history[angle_name] = []
                
            self.angle_history[angle_name].append((timestamp, angle_data.value))
            
            # Manter apenas últimos N valores
            max_history = config.analysis.angle_smoothing_window * 3
            self.angle_history[angle_name] = self.angle_history[angle_name][-max_history:]
    
    
    def get_smoothed_angles(self, angle_name: str) -> Optional[List[float]]:
        """Retorna ângulos suavizados usando filtro Savitzky-Golay"""
        if angle_name not in self.angle_history or len(self.angle_history[angle_name]) < 5:
            return None
            
        angles = [item[1] for item in self.angle_history[angle_name]]
        
        # A janela deve ser ímpar e menor que o número de pontos
        window_length = min(config.analysis.angle_smoothing_window, len(angles))
        if window_length % 2 == 0:
            window_length -= 1
            
        if window_length < 3:
            return angles
            
        # Aplicar filtro
        smoothed_angles = savgol_filter(angles, window_length, 2) # Polinômio de grau 2
        return smoothed_angles.tolist()
