# main.py
import os
import click
from colorama import Fore, Style, init
from config.settings import config
from src.pose_detector import TennisPoseDetector
from src.angle_calculator import BiomechanicalAnalyzer
from src.video_processor import VideoProcessor
from src.report_generator import ReportGenerator

init(autoreset=True)

def list_videos():
    """Lista os vídeos disponíveis no diretório de entrada."""
    try:
        return [f for f in os.listdir(config.input_dir) if f.lower().endswith(config.video.supported_formats)]
    except FileNotFoundError:
        return []

def select_video(video_files):
    """Permite ao usuário selecionar um vídeo da lista."""
    if not video_files:
        return None
    
    for i, video in enumerate(video_files):
        print(f"{Fore.YELLOW}{i + 1}. {video}")
    
    while True:
        try:
            choice = int(input(f"\n{Style.BRIGHT}Escolha o vídeo para analisar (1-{len(video_files)}): {Style.RESET_ALL}"))
            if 1 <= choice <= len(video_files):
                return video_files[choice - 1]
            else:
                print(f"{Fore.RED}Seleção inválida. Tente novamente.")
        except ValueError:
            print(f"{Fore.RED}Por favor, insira um número.")

@click.command()
def run_analysis():
    """Executa o fluxo completo de análise de saque de tênis."""
    print(Fore.CYAN + Style.BRIGHT + "🎾 Bem-vindo ao Tennis Serve Analyzer Pro 🎾")
    print("="*50)

    # Garante que os diretórios existem
    os.makedirs(config.input_dir, exist_ok=True)
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.reports_dir, exist_ok=True)

    video_files = list_videos()
    if not video_files:
        print(f"{Fore.RED}Nenhum vídeo encontrado em '{config.input_dir}'.")
        print(f"{Fore.YELLOW}Por favor, adicione um vídeo ({', '.join(config.video.supported_formats)}) e tente novamente.")
        return

    selected_video = select_video(video_files)
    if not selected_video:
        return

    input_path = os.path.join(config.input_dir, selected_video)
    video_name_base = os.path.splitext(selected_video)[0]
    output_path = os.path.join(config.output_dir, f"{video_name_base}_analyzed.mp4")

    print(f"\n{Fore.GREEN}Analisando '{selected_video}'...")

    try:
        # Inicializa os componentes
        pose_detector = TennisPoseDetector()
        angle_calculator = BiomechanicalAnalyzer()
        video_processor = VideoProcessor(pose_detector, angle_calculator)
        report_generator = ReportGenerator()

        # Processa o vídeo
        frame_data = video_processor.process_video(input_path, output_path)

        # Gera o relatório
        print(f"\n{Fore.BLUE}Gerando relatório interativo...")
        report_path = report_generator.create_analysis_report(frame_data, selected_video)

        print(f"\n{Fore.GREEN}{Style.BRIGHT}🎉 Análise Concluída! 🎉")
        print(f"📹 Vídeo processado salvo em: {output_path}")
        print(f"📋 Relatório salvo em: {report_path}")

    except Exception as e:
        print(f"\n{Fore.RED}{Style.BRIGHT}❌ Ocorreu um erro durante a análise:")
        print(f"{Fore.RED}{e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_analysis()
