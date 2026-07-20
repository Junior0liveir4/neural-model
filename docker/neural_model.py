# autoscaler_agent.py

import os
import time
import re
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
from tensorflow import keras
from kubernetes import client, config
import requests
from is_wire.core import Channel, Message

# --- CONFIGURAÇÃO LIDA A PARTIR DAS VARIÁVEIS DE AMBIENTE ---
NAMESPACE = os.getenv("NAMESPACE", "default")
POD_LABEL_SELECTOR = os.getenv("POD_LABEL_SELECTOR") # Ex: "rgb2gray" (o valor da label 'app' do pod)
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME")   # Ex: "rgb2gray"
ZIPKIN_URL = os.getenv("ZIPKIN_URL")             # Ex: "http://zipkin.default.svc.cluster.local:9411"
ZIPKIN_SERVICES = os.getenv("ZIPKIN_SERVICES", "").split(',')
PUBSUB_BROKER_URI = os.getenv("PUBSUB_BROKER_URI") # Ex: "amqp://user:password@rabbitmq..."
PUBSUB_TOPIC_NAME = os.getenv("PUBSUB_TOPIC_NAME") # Nome base para o tópico, ex: "RGB2Gray"
LOOP_INTERVAL = int(os.getenv("LOOP_INTERVAL", 300)) # 5 minutos

# Caminhos para os artefactos do modelo dentro do contêiner
MODEL_PATH = 'transformer_classifier_featured.h5'
SCALER_PATH = 'feature_scaler.joblib'

# --- LÓGICA DE ESCALONAMENTO ---
CPU_LEVELS = [20, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000]
MEM_LEVELS = [64, 128, 256, 512, 1024]
MAX_REPLICAS = 3
CLASS_MAP = {0: "Estável", 1: "Sob_Pressão", 2: "Instável/Crítico"}

# --- FUNÇÕES DE COLETA DE DADOS ---

def get_pod_resources(api_instance, namespace, label_selector):
    """Obtém os limites de CPU e memória do primeiro contêiner de um pod usando labels."""
    pods = api_instance.list_namespaced_pod(namespace, label_selector=f"app={label_selector}")
    if not pods.items:
        raise RuntimeError(f"Nenhum pod encontrado com o seletor 'app={label_selector}'")
    
    container = pods.items[0].spec.containers[0]
    cpu = container.resources.limits.get("cpu", "0")
    mem = container.resources.limits.get("memory", "0Mi")
    return cpu, mem

def get_deployment_replicas(apps_api, namespace, deployment_name):
    deployment = apps_api.read_namespaced_deployment(deployment_name, namespace)
    return deployment.spec.replicas

def collect_metrics_from_zipkin(lookback_ms):
    all_traces = []
    end_ts = int(time.time() * 1000)
    for service in ZIPKIN_SERVICES:
        if not service: continue
        try:
            params = {'serviceName': service, 'endTs': end_ts, 'lookback': lookback_ms, 'limit': 10000}
            response = requests.get(f'{ZIPKIN_URL}/api/v2/traces', params=params, timeout=10)
            response.raise_for_status()
            all_traces.extend(response.json())
        except requests.RequestException as e:
            print(f"AVISO: Falha ao obter métricas para o serviço '{service}': {e}")
            
    metrics_data = [{'proc_time': span.get('duration', 0) / 1e6, 'frames': int(span.get('tags', {}).get('frames', 1))}
                    for trace in all_traces for span in trace]
    
    if not metrics_data:
        return pd.DataFrame()

    df_metrics = pd.DataFrame(metrics_data)
    proc_time = df_metrics['proc_time'].reindex(range(52), method='ffill').fillna(df_metrics['proc_time'].mean())
    frames = df_metrics['frames'].reindex(range(52), method='ffill').fillna(df_metrics['frames'].mean())
    
    df_window = pd.DataFrame()
    for i in range(52):
        df_window[f'proc_time_t{i+1}'] = [proc_time[i]]
        df_window[f'frames_t{i+1}'] = [frames[i]]
    return df_window

# --- FUNÇÕES DE PROCESSAMENTO E PREVISÃO ---

def process_and_predict(live_metrics_df, current_resources, model, scaler):
    proc_cols = [c for c in live_metrics_df.columns if 'proc_time_t' in c]
    frames_cols = [c for c in live_metrics_df.columns if 'frames_t' in c]

    stats = {
        'proc_time_mean': live_metrics_df[proc_cols].mean(axis=1).iloc[0],
        'proc_time_std': live_metrics_df[proc_cols].std(axis=1).iloc[0],
        'proc_time_min': live_metrics_df[proc_cols].min(axis=1).iloc[0],
        'proc_time_max': live_metrics_df[proc_cols].max(axis=1).iloc[0],
        'proc_time_p95': live_metrics_df[proc_cols].quantile(0.95, axis=1).iloc[0],
        'frames_mean': live_metrics_df[frames_cols].mean(axis=1).iloc[0],
        'frames_std': live_metrics_df[frames_cols].std(axis=1).iloc[0],
        'frames_min': live_metrics_df[frames_cols].min(axis=1).iloc[0],
        'frames_max': live_metrics_df[frames_cols].max(axis=1).iloc[0],
        'frames_p95': live_metrics_df[frames_cols].quantile(0.95, axis=1).iloc[0],
    }
    
    feature_vector = pd.DataFrame([{**current_resources, **stats}]).fillna(0)
    
    res_cols = ['CPU_millicores', 'Memory_MiB', 'Replicas']
    stats_cols = [c for c in feature_vector.columns if c not in res_cols]
    
    feature_vector[stats_cols] = scaler.transform(feature_vector[stats_cols])
    
    prediction = model.predict(feature_vector)
    return np.argmax(prediction, axis=1)[0]

# --- FUNÇÃO DE AÇÃO ---

def publish_decision(channel, topic_name, decision):
    """Publica a decisão no formato e tópico legados."""
    # Converte os valores numéricos para o formato de string esperado pelo orquestrador
    formatted_decision = {
        "cpu": f"{decision['CPU_millicores']}m",
        "memory": f"{decision['Memory_MiB']}Mi",
        "replicas": str(decision['Replicas'])
    }
    
    topic = f"Metrics.{topic_name}"
    message = Message()
    message.metadata = formatted_decision
    message.reply_to = topic_name # Mantém o padrão do metricsender
    channel.publish(message, topic=topic)
    print(f"Decisão publicada no tópico '{topic}': {formatted_decision}")

# --- LOOP PRINCIPAL ---

if __name__ == "__main__":
    print("Configurando o agente de auto-scaling...")
    config.load_incluster_config()
    core_api, apps_api = client.CoreV1Api(), client.AppsV1Api()
    model, scaler = keras.models.load_model(MODEL_PATH), joblib.load(SCALER_PATH)
    pubsub_channel = Channel(PUBSUB_BROKER_URI)
    print("Agente iniciado. Entrando no loop de monitoramento...")

    while True:
        try:
            # 1. Coleta do estado atual
            cpu_str, mem_str = get_pod_resources(core_api, NAMESPACE, POD_LABEL_SELECTOR)
            replicas = get_deployment_replicas(apps_api, NAMESPACE, DEPLOYMENT_NAME)
            
            cpu_m = int(re.sub(r'm', '', cpu_str)) if 'm' in cpu_str else int(cpu_str) * 1000
            mem_mib = int(re.sub(r'Gi', '', mem_str)) * 1024 if 'Gi' in mem_str else int(re.sub(r'Mi', '', mem_str))
            current_res = {'CPU_millicores': cpu_m, 'Memory_MiB': mem_mib, 'Replicas': replicas}
            print("\n" + "="*50 + f"\n[{time.ctime()}] Estado atual: {current_res}")

            # 2. Coleta de métricas
            live_metrics = collect_metrics_from_zipkin(lookback_ms=LOOP_INTERVAL * 1000)
            if live_metrics.empty:
                print("AVISO: Dados de métricas insuficientes. A aguardar o próximo ciclo.")
                time.sleep(LOOP_INTERVAL)
                continue

            # 3. Previsão
            pred_class = process_and_predict(live_metrics, current_res, model, scaler)
            print(f"Modelo previu a classe: {pred_class} ({CLASS_MAP.get(pred_class, 'Desconhecida')})")
            
            # 4. Lógica de Decisão
            new_res = current_res.copy()
            action_taken = False

            if pred_class == 1: # Sob_Pressão
                if new_res['Replicas'] < MAX_REPLICAS: new_res['Replicas'] += 1
                else:
                    cpu_idx = CPU_LEVELS.index(new_res['CPU_millicores']) if new_res['CPU_millicores'] in CPU_LEVELS else -1
                    if 0 <= cpu_idx < len(CPU_LEVELS) - 1: new_res['CPU_millicores'] = CPU_LEVELS[cpu_idx + 1]
            elif pred_class == 2: # Crítico
                if new_res['Replicas'] < MAX_REPLICAS: new_res['Replicas'] += 1
                cpu_idx = CPU_LEVELS.index(new_res['CPU_millicores']) if new_res['CPU_millicores'] in CPU_LEVELS else -1
                if 0 <= cpu_idx < len(CPU_LEVELS) - 1: new_res['CPU_millicores'] = CPU_LEVELS[cpu_idx + 1]
                mem_idx = MEM_LEVELS.index(new_res['Memory_MiB']) if new_res['Memory_MiB'] in MEM_LEVELS else -1
                if 0 <= mem_idx < len(MEM_LEVELS) - 1: new_res['Memory_MiB'] = MEM_LEVELS[mem_idx + 1]
            
            # 5. Ação (publica a decisão se houver alteração)
            if new_res != current_res:
                print(f"Ação de scaling necessária. Nova configuração: {new_res}")
                publish_decision(pubsub_channel, PUBSUB_TOPIC_NAME, new_res)
            else:
                print("Nenhuma ação de scaling necessária.")

        except Exception as e:
            print(f"ERRO no loop principal: {e}")
        
        time.sleep(LOOP_INTERVAL)
