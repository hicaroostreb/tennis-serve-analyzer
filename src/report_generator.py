# src/report_generator.py
"""
Gerador de relatórios HTML interativos.
"""
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import plot
from jinja2 import Environment, FileSystemLoader
import os
from datetime import datetime
from config.settings import config

class ReportGenerator:
    def __init__(self):
        self.env = Environment(loader=FileSystemLoader(config.templates_dir))
        self.template = self.env.get_template('report_template.html')
        
    def create_analysis_report(self, frame_data, video_name: str):
        """Gera um relatório HTML completo da análise."""
        df = self._create_dataframe(frame_data)
        
        if df.empty or df['pose_detected'].sum() == 0:
            print("Aviso: Nenhuma pose detectada. Gerando relatório de erro.")
            # Gerar um relatório simplificado indicando o erro
            return self._generate_error_report(video_name)

        plots = self._generate_plots(df)
        stats = self._calculate_statistics(df)
        
        report_path = os.path.join(config.reports_dir, f"{os.path.splitext(video_name)[0]}_report.html")
        
        html_content = self.template.render(
            video_name=video_name,
            analysis_date=datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            stats=stats,
            plots=plots,
            ui_config=config.ui
        )
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        return report_path

    def _create_dataframe(self, frame_data):
        """Converte a lista de dados de frame em um DataFrame do Pandas."""
        rows = []
        for data in frame_data:
            row = {
                'frame': data['frame'],
                'timestamp': data['timestamp'],
                'pose_detected': data['pose_data'].confidence > 0.5,
                'confidence': data['pose_data'].confidence
            }
            
            for angle_name, angle_data in data['angles'].items():
                if angle_data.confidence > 0.5:
                    row[angle_name] = angle_data.value
            
            rows.append(row)
            
        return pd.DataFrame(rows)

    def _generate_plots(self, df):
        """Gera os gráficos interativos para o relatório."""
        plots = {}
        valid_df = df[df['pose_detected']].copy()
        
        # Gráfico de evolução dos ângulos
        angle_cols = ['right_elbow', 'right_shoulder', 'trunk', 'right_knee']
        fig_angles = go.Figure()
        for col in angle_cols:
            if col in valid_df.columns:
                fig_angles.add_trace(go.Scatter(
                    x=valid_df['timestamp'], y=valid_df[col],
                    mode='lines', name=col.replace('_', ' ').title()
                ))
        fig_angles.update_layout(
            title='Evolução dos Ângulos Articulares',
            xaxis_title='Tempo (s)', yaxis_title='Ângulo (°)'
        )
        plots['angle_evolution'] = plot(fig_angles, output_type='div', include_plotlyjs=False)
        
        return plots

    def _calculate_statistics(self, df):
        """Calcula as estatísticas chave da análise."""
        valid_df = df[df['pose_detected']].copy()
        
        stats = {
            'total_frames': len(df),
            'detected_frames': len(valid_df),
            'detection_rate': (len(valid_df) / len(df) * 100) if len(df) > 0 else 0,
            'duration': df['timestamp'].max(),
            'avg_confidence': valid_df['confidence'].mean(),
            'angle_stats': {}
        }
        
        angle_cols = ['right_elbow', 'right_shoulder', 'trunk', 'right_knee', 'left_knee']
        for col in angle_cols:
            if col in valid_df.columns and valid_df[col].notna().any():
                series = valid_df[col].dropna()
                stats['angle_stats'][col] = {
                    'mean': series.mean(),
                    'std': series.std(),
                    'min': series.min(),
                    'max': series.max(),
                    'range': series.max() - series.min()
                }
        return stats

    def _generate_error_report(self, video_name: str):
        """Gera um relatório de erro quando nenhuma pose é detectada."""
        report_path = os.path.join(config.reports_dir, f"{os.path.splitext(video_name)[0]}_error_report.html")
        
        html_content = f"""
        <html>
            <head><title>Erro na Análise</title></head>
            <body>
                <h1>Erro na Análise do Vídeo: {video_name}</h1>
                <p>Não foi possível detectar uma pose válida no vídeo fornecido.</p>
                <p>Possíveis causas:</p>
                <ul>
                    <li>Baixa qualidade ou resolução do vídeo.</li>
                    <li>Iluminação inadequada.</li>
                    <li>A pessoa não está claramente visível ou está muito distante.</li>
                    <li>Formato de vídeo não suportado ou corrompido.</li>
                </ul>
            </body>
        </html>
        """
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        return report_path
