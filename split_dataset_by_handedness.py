import shutil
import pandas as pd
import numpy as np
from pathlib import Path
import os

# Diretórios base
ROOT_DIR = Path("tennis_pose_dataset")
ANNOTATIONS_CSV = ROOT_DIR / "annotations" / "serve_labels.csv"
ORGANIZED_DIR = ROOT_DIR / "organized"

FINAL_DATASET_DIR = ROOT_DIR / "final_dataset"
LEFT_DIR = FINAL_DATASET_DIR / "left_handed"
RIGHT_DIR = FINAL_DATASET_DIR / "right_handed"

CONTACT_STAGE = 6

def debug_directory_structure():
    """Função para debug da estrutura de diretórios"""
    print("=== DEBUG: Estrutura de Diretórios ===")
    
    # Verificar se ROOT_DIR existe
    if not ROOT_DIR.exists():
        print(f"❌ ERRO: Diretório raiz não encontrado: {ROOT_DIR}")
        return False
    print(f"✅ Diretório raiz encontrado: {ROOT_DIR}")
    
    # Verificar se CSV existe
    if not ANNOTATIONS_CSV.exists():
        print(f"❌ ERRO: CSV de anotações não encontrado: {ANNOTATIONS_CSV}")
        return False
    print(f"✅ CSV de anotações encontrado: {ANNOTATIONS_CSV}")
    
    # Verificar se diretório organized existe
    if not ORGANIZED_DIR.exists():
        print(f"❌ ERRO: Diretório organized não encontrado: {ORGANIZED_DIR}")
        return False
    print(f"✅ Diretório organized encontrado: {ORGANIZED_DIR}")
    
    # Listar conteúdo do diretório organized
    print(f"\n📁 Conteúdo de {ORGANIZED_DIR}:")
    for item in ORGANIZED_DIR.iterdir():
        if item.is_dir():
            file_count = len(list(item.glob("*")))
            print(f"  📂 {item.name}/ ({file_count} arquivos)")
            # Mostrar alguns arquivos de exemplo
            for i, file in enumerate(item.glob("*")):
                if i < 3:  # Mostrar apenas os primeiros 3
                    print(f"    📄 {file.name}")
        else:
            print(f"  📄 {item.name}")
    
    return True

def extract_stage_and_filename(filepath_str):
    """Extrai pasta de estágio e nome do arquivo"""
    try:
        # Corrige barras para Unix e separa pasta do arquivo
        # Exemplo: "1_start\serve_frame0000.npy" -> ("1_start", "serve_frame0000.npy")
        p = Path(filepath_str.replace("\\", "/"))
        stage_folder = p.parts[0]  # "1_start"
        filename = p.name          # "serve_frame0000.npy"
        print(f"🔍 Processando: {filepath_str} -> pasta: {stage_folder}, arquivo: {filename}")
        return stage_folder, filename
    except Exception as e:
        print(f"❌ Erro ao extrair stage e filename de {filepath_str}: {e}")
        return "", ""

def extract_frame_number(filename: str) -> int:
    """Extrai número do frame do nome do arquivo"""
    try:
        # Exemplo: "serve_frame0000.npy" -> 0
        if "serve_frame" not in filename:
            print(f"⚠️ Padrão 'serve_frame' não encontrado em: {filename}")
            return -1
        
        # Extrai a parte numérica após "serve_frame"
        part = filename.split("serve_frame")[1]  # "0000.npy"
        number_str = part.split(".")[0]          # "0000"
        frame_num = int(number_str)              # 0
        
        # Debug apenas para alguns frames para não poluir muito
        if frame_num % 50 == 0:  # Mostra apenas frames múltiplos de 50
            print(f"🔍 Frame extraído: {filename} -> {frame_num}")
        
        return frame_num
    except Exception as e:
        print(f"❌ Erro ao extrair frame_number de {filename}: {e}")
        return -1

def is_left_handed(npy_path: Path) -> bool:
    """Determina se é canhoto baseado na posição dos punhos"""
    if not npy_path.exists():
        print(f"⚠️ Keypoints não encontrado: {npy_path}")
        return False
    
    try:
        kp = np.load(npy_path)
        print(f"🔍 Shape dos keypoints: {kp.shape}")
        
        # Verificar se tem o formato esperado
        if kp.shape[0] < 8 or kp.shape[1] < 2:
            print(f"⚠️ Formato inesperado de keypoints: {kp.shape}")
            return False
        
        # Punhos: índice 7 (esquerdo) e 4 (direito) no formato COCO
        left_wrist_x = kp[7, 0]
        right_wrist_x = kp[4, 0]
        
        print(f"🔍 Análise de mão - Left wrist X: {left_wrist_x}, Right wrist X: {right_wrist_x}")
        
        # Se algum punho não foi detectado (coordenada 0), usar heurística
        if left_wrist_x == 0 and right_wrist_x == 0:
            print("⚠️ Ambos punhos não detectados, assumindo destro")
            return False
        elif left_wrist_x == 0:
            print("⚠️ Punho esquerdo não detectado, assumindo destro")
            return False
        elif right_wrist_x == 0:
            print("⚠️ Punho direito não detectado, assumindo canhoto")
            return True
        
        # Lógica: se punho esquerdo está mais à direita na imagem, é canhoto
        is_left = left_wrist_x > right_wrist_x
        print(f"🎾 Resultado: {'CANHOTO' if is_left else 'DESTRO'}")
        return is_left
        
    except Exception as e:
        print(f"❌ Erro ao analisar keypoints {npy_path}: {e}")
        return False

def main():
    """Função principal"""
    print("🎾 === ORGANIZADOR DE DATASET DE TÊNIS ===\n")
    
    # Debug da estrutura
    if not debug_directory_structure():
        print("\n❌ Problemas na estrutura de diretórios. Verifique e tente novamente.")
        return
    
    # Criar pastas destino
    print(f"\n📁 Criando diretórios de destino...")
    for d in [LEFT_DIR, RIGHT_DIR]:
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "keypoints").mkdir(parents=True, exist_ok=True)
        print(f"✅ {d}")
    
    # Carregar CSV (COM headers)
    print(f"\n📊 Carregando CSV: {ANNOTATIONS_CSV}")
    try:
        df = pd.read_csv(ANNOTATIONS_CSV)  # Removi names= porque o CSV já tem headers
        print(f"✅ CSV carregado com {len(df)} linhas")
        print(f"📊 Primeiras 5 linhas:")
        print(df.head())
        print(f"📊 Colunas: {list(df.columns)}")
    except Exception as e:
        print(f"❌ Erro ao carregar CSV: {e}")
        return
    
    # Processar dados
    print(f"\n🔄 Processando dados...")
    df[["stage_folder", "filename_only"]] = df["filename"].apply(
        lambda x: pd.Series(extract_stage_and_filename(x))
    )
    
    df["frame_number"] = df["filename_only"].apply(extract_frame_number)
    
    # Remover linhas com erro na extração do frame
    valid_frames = df["frame_number"] != -1
    print(f"📊 Frames válidos: {valid_frames.sum()}/{len(df)}")
    df = df[valid_frames].reset_index(drop=True)
    
    if len(df) == 0:
        print("❌ Nenhum frame válido encontrado após processamento")
        return
    
    # Ordenar por número do frame
    df = df.sort_values(by="frame_number").reset_index(drop=True)
    print(f"✅ Dados ordenados por frame_number")
    
    # Analisar estágios disponíveis
    print(f"\n📊 Análise de estágios disponíveis:")
    stage_counts = df['stage'].value_counts().sort_index()
    for stage, count in stage_counts.items():
        print(f"   • Estágio {stage}: {count} frames")
    
    print(f"\n🔍 Verificando distribuição de estágios por frame:")
    print(f"   • Primeiro frame: {df['frame_number'].min()}")
    print(f"   • Último frame: {df['frame_number'].max()}")
    print(f"   • Range de frames: {df['frame_number'].max() - df['frame_number'].min()}")
    
    # Mostrar alguns exemplos de dados
    print(f"\n📋 Primeiros 10 registros processados:")
    print(df[['filename_only', 'stage', 'frame_number']].head(10).to_string(index=False))
    
    print(f"\n📋 Últimos 10 registros processados:")
    print(df[['filename_only', 'stage', 'frame_number']].tail(10).to_string(index=False))
    
    # Agrupar em saques
    print(f"\n🎾 Agrupando frames em saques...")
    serves = []
    current_serve = []
    
    for idx, row in df.iterrows():
        if row["stage"] == 1 and current_serve:
            # Debug: mostrar onde está terminando um saque
            serve_df_temp = pd.DataFrame(current_serve)
            print(f"📝 Finalizando saque com {len(current_serve)} frames (frames {serve_df_temp['frame_number'].min()}-{serve_df_temp['frame_number'].max()})")
            print(f"   Estágios: {sorted(serve_df_temp['stage'].unique())}")
            serves.append(serve_df_temp)
            current_serve = []
        current_serve.append(row)
    
    if current_serve:
        serve_df_temp = pd.DataFrame(current_serve)
        print(f"📝 Saque final com {len(current_serve)} frames (frames {serve_df_temp['frame_number'].min()}-{serve_df_temp['frame_number'].max()})")
        print(f"   Estágios: {sorted(serve_df_temp['stage'].unique())}")
        serves.append(serve_df_temp)
    
    print(f"✅ Total de saques detectados: {len(serves)}")
    
    # Processar cada saque
    left_rows = []
    right_rows = []
    processed_serves = 0
    
    for i, serve_df in enumerate(serves, 1):
        print(f"\n🎾 Processando saque {i}/{len(serves)}...")
        print(f"   📊 Frames: {len(serve_df)} | Range: {serve_df['frame_number'].min()}-{serve_df['frame_number'].max()}")
        print(f"   📊 Estágios presentes: {sorted(serve_df['stage'].unique())}")
        
        # Verificar se tem estágio de contato (6)
        contact_rows = serve_df[serve_df["stage"] == CONTACT_STAGE]
        if contact_rows.empty:
            print(f"⚠️ Saque {i} descartado: não possui estágio {CONTACT_STAGE} (contact)")
            print(f"   📋 Estágios disponíveis para este saque: {sorted(serve_df['stage'].unique())}")
            continue
        
        contact_row = contact_rows.iloc[0]
        contact_filename = contact_row["filename_only"]
        contact_stage_folder = contact_row["stage_folder"]
        contact_npy_path = ORGANIZED_DIR / contact_stage_folder / contact_filename
        
        print(f"🔍 Analisando arquivo de contato (estágio 6): {contact_npy_path}")
        
        # Determinar mão dominante
        left_handed = is_left_handed(contact_npy_path)
        side = "left" if left_handed else "right"
        print(f"🎾 Saque {i} classificado como {side}_handed")
        
        base_dir = LEFT_DIR if left_handed else RIGHT_DIR
        target_list = left_rows if left_handed else right_rows
        
        # Copiar todos os arquivos do saque
        copied_files = 0
        for _, row in serve_df.iterrows():
            stage_folder = row["stage_folder"]
            filename_only = row["filename_only"]
            stage = row["stage"]
            
            # Caminhos dos arquivos
            img_src = ORGANIZED_DIR / stage_folder / filename_only.replace(".npy", ".jpg")
            npy_src = ORGANIZED_DIR / stage_folder / filename_only
            
            img_dst = base_dir / "images" / filename_only.replace(".npy", ".jpg")
            npy_dst = base_dir / "keypoints" / filename_only
            
            # Verificar se arquivos existem
            if not img_src.exists():
                print(f"⚠️ Imagem não encontrada: {img_src}")
                continue
            if not npy_src.exists():
                print(f"⚠️ Keypoints não encontrados: {npy_src}")
                continue
            
            # Copiar arquivos
            try:
                shutil.copy2(img_src, img_dst)
                shutil.copy2(npy_src, npy_dst)
                copied_files += 1
                
                # Adicionar à lista para CSV
                target_list.append([f"{stage_folder}/{filename_only}", stage])
                
            except Exception as e:
                print(f"❌ Erro ao copiar {filename_only}: {e}")
        
        print(f"✅ Saque {i}: {copied_files} arquivos copiados")
        processed_serves += 1
    
    # Salvar CSVs finais
    print(f"\n💾 Salvando CSVs finais...")
    
    left_df = pd.DataFrame(left_rows, columns=["filename", "stage"])
    right_df = pd.DataFrame(right_rows, columns=["filename", "stage"])
    
    left_df.to_csv(LEFT_DIR / "annotations.csv", index=False)
    right_df.to_csv(RIGHT_DIR / "annotations.csv", index=False)
    
    print(f"✅ CSV canhotos: {len(left_df)} linhas -> {LEFT_DIR / 'annotations.csv'}")
    print(f"✅ CSV destros: {len(right_df)} linhas -> {RIGHT_DIR / 'annotations.csv'}")
    
    print(f"\n🎉 CONCLUÍDO!")
    print(f"📊 Estatísticas:")
    print(f"   • Saques processados: {processed_serves}/{len(serves)}")
    print(f"   • Jogadores canhotos: {len(left_df)} frames")
    print(f"   • Jogadores destros: {len(right_df)} frames")
    print(f"   • Dataset final em: {FINAL_DATASET_DIR}")

if __name__ == "__main__":
    main()