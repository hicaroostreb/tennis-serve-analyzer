# config/settings.py
"""
Configurações centralizadas do sistema
"""
import os
from dataclasses import dataclass
from typing import Tuple, Dict, Any

@dataclass
class MediaPipeConfig:
    """Configurações otimizadas do MediaPipe"""
    model_complexity: int = 2  # Máxima precisão
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    smooth_landmarks: bool = True
    enable_segmentation: bool = False
    static_image_mode: bool = False

@dataclass
class VideoConfig:
    """Configurações de processamento de vídeo"""
    max_duration: int = 60  # segundos
    min_fps: int = 24
    target_resolution: Tuple[int, int] = (1280, 720)
    supported_formats: Tuple[str, ...] = ('.mp4', '.avi', '.mov', '.mkv')

@dataclass
class AnalysisConfig:
    """Configurações de análise biomecânica"""
    kalman_process_noise: float = 0.01
    kalman_measurement_noise: float = 0.1
    angle_smoothing_window: int = 5
    velocity_calculation_frames: int = 3
    
    # Thresholds para recomendações
    elbow_extension_min: float = 140.0  # graus
    shoulder_stability_max: float = 15.0  # desvio padrão
    trunk_rotation_optimal: Tuple[float, float] = (45.0, 75.0)  # range

@dataclass
class UIConfig:
    """Configurações de interface"""
    primary_color: str = "#2E86AB"
    secondary_color: str = "#A23B72"
    success_color: str = "#F18F01"
    warning_color: str = "#C73E1D"
    
class Config:
    """Configuração principal do sistema"""
    def __init__(self):
        self.mediapipe = MediaPipeConfig()
        self.video = VideoConfig()
        self.analysis = AnalysisConfig()
        self.ui = UIConfig()
        
        # Paths
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = os.path.join(self.base_dir, 'data')
        self.input_dir = os.path.join(self.data_dir, 'input')
        self.output_dir = os.path.join(self.data_dir, 'output') 
        self.reports_dir = os.path.join(self.data_dir, 'reports')
        self.templates_dir = os.path.join(self.base_dir, 'templates')

# Instância global
config = Config()
