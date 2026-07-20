import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import re
import joblib

print("Iniciando o pipeline de Engenharia de Features (versão corrigida)...")

# --- ETAPA 1: LIMPEZA E ESTRUTURAÇÃO ---
try:
    df_orig = pd.read_csv('rgb2gray.csv', header=None)
    print("Etapa 1: Arquivo original 'rgb2gray.csv' carregado com sucesso.")
except FileNotFoundError:
    print("ERRO CRÍTICO: O arquivo 'rgb2gray.csv' não foi encontrado.")
    exit()

# Funções de conversão (mantidas)
def convert_cpu(cpu_str):
    cpu_str = str(cpu_str); return int(re.sub(r'm', '', cpu_str)) if 'm' in cpu_str else int(float(cpu_str)) * 1000
def convert_memory(mem_str):
    mem_str = str(mem_str); return int(re.sub(r'Gi', '', mem_str)) * 1024 if 'Gi' in mem_str else (int(re.sub(r'Mi', '', mem_str)) if 'Mi' in mem_str else int(mem_str))

df_orig[0] = df_orig[0].apply(convert_cpu)
df_orig[1] = df_orig[1].apply(convert_memory)
df_orig.rename(columns={0: 'CPU_millicores', 1: 'Memory_MiB', 2: 'Replicas'}, inplace=True)
df_resources = df_orig[['CPU_millicores', 'Memory_MiB', 'Replicas']].reset_index(drop=True)
df_timeseries = df_orig.drop(columns=['CPU_millicores', 'Memory_MiB', 'Replicas'])
df_frames = df_timeseries.iloc[:, 0::2].reset_index(drop=True)
df_proc_time = df_timeseries.iloc[:, 1::2].reset_index(drop=True)
df_frames.columns = [f'frames_t{i+1}' for i in range(df_frames.shape[1])]
df_proc_time.columns = [f'proc_time_t{i+1}' for i in range(df_proc_time.shape[1])]
df_cleaned = pd.concat([df_resources, df_frames, df_proc_time], axis=1)
print("-> Limpeza e Estruturação concluída.")


# --- ETAPA 2: CRIAÇÃO DAS FEATURES ESTATÍSTICAS ---
print("\nEtapa 2: Calculando novas features estatísticas...")
proc_time_cols = [col for col in df_cleaned.columns if 'proc_time_t' in col]
frames_cols = [col for col in df_cleaned.columns if 'frames_t' in col]
df_featured = df_cleaned[['CPU_millicores', 'Memory_MiB', 'Replicas']].copy()
df_featured['proc_time_mean'] = df_cleaned[proc_time_cols].mean(axis=1)
df_featured['proc_time_std'] = df_cleaned[proc_time_cols].std(axis=1)
df_featured['proc_time_min'] = df_cleaned[proc_time_cols].min(axis=1)
df_featured['proc_time_max'] = df_cleaned[proc_time_cols].max(axis=1)
df_featured['proc_time_p95'] = df_cleaned[proc_time_cols].quantile(0.95, axis=1)
df_featured['frames_mean'] = df_cleaned[frames_cols].mean(axis=1)
df_featured['frames_std'] = df_cleaned[frames_cols].std(axis=1)
df_featured['frames_min'] = df_cleaned[frames_cols].min(axis=1)
df_featured['frames_max'] = df_cleaned[frames_cols].max(axis=1)
df_featured['frames_p95'] = df_cleaned[frames_cols].quantile(0.95, axis=1)
print("-> 10 novas features criadas com sucesso.")


# --- ETAPA 3: ADIÇÃO DA CLASSE ALVO ---
print("\nEtapa 3: Adicionando a classe alvo (performance_class)...")
def classify_performance(row):
    max_time = row['proc_time_max']
    if max_time > 0.15: return 2
    if max_time > 0.07: return 1
    return 0
df_featured['performance_class'] = df_featured.apply(classify_performance, axis=1)
print("-> Classe alvo adicionada.")


# --- ETAPA 4: NORMALIZAÇÃO (VERSÃO CORRIGIDA) ---
print("\nEtapa 4: Normalizando APENAS as features estatísticas...")
resource_cols = ['CPU_millicores', 'Memory_MiB', 'Replicas']
stats_cols = [col for col in df_featured.columns if col not in resource_cols and col != 'performance_class']
target = df_featured['performance_class']
df_resources_final = df_featured[resource_cols]
df_stats_to_normalize = df_featured[stats_cols]

scaler = MinMaxScaler()
stats_scaled = scaler.fit_transform(df_stats_to_normalize)
df_stats_scaled = pd.DataFrame(stats_scaled, columns=stats_cols)

# Recombina as colunas na ordem correta: Recursos (originais) + Stats (normalizadas) + Alvo
df_final = pd.concat([df_resources_final.reset_index(drop=True), df_stats_scaled.reset_index(drop=True), target.reset_index(drop=True)], axis=1)
print("-> Normalização corrigida concluída.")


# --- ETAPA 5: SALVAR E VERIFICAR ---
output_filename = 'rgb2gray_featured_final.csv'
df_final.to_csv(output_filename, index=False)
print(f"\nArquivo final '{output_filename}' salvo com sucesso.")

print("\n--- VERIFICAÇÃO FINAL ---")
print("Amostra do novo dataset (5 primeiras linhas):")
print(df_final.head())

scaler_filename = 'feature_scaler.joblib'
joblib.dump(scaler, scaler_filename)
print(f"\nScaler salvo em: {scaler_filename}")