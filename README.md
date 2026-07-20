readme_content = """# 🧠 Modelo Preditivo para Dimensionamento de Recursos

Projeto de pesquisa desenvolvido no âmbito da Engenharia Elétrica, associado ao **LabSEA (Laboratório de Soluções e Estudos Avançados)** do IFES - Campus Guarapari. 

Este repositório contém os códigos, modelos e manifestos de infraestrutura para um sistema inteligente de orquestração de recursos (CPU, Memória e Réplicas) em clusters Kubernetes, otimizado para aplicações de visão computacional em tempo real.

---

## 📖 Sobre a Pesquisa

O gerenciamento de infraestrutura em "Espaços Inteligentes" enfrenta o desafio constante de alocar recursos de forma precisa. Superalocar recursos gera desperdício financeiro, enquanto subalocar causa gargalos de processamento. 

Este estudo propõe e valida uma arquitetura preditiva baseada em **Séries Temporais e Transformers**, substituindo a orquestração reativa tradicional por um agente autônomo de aprendizado de máquina. O modelo monitora o desempenho da aplicação, classifica o estado atual do sistema e aciona decisões de dimensionamento (*scaling*) proativamente.

---

## 🎯 A Aplicação Específica: `RGB2Gray`

O modelo foi projetado e treinado para monitorar e orquestrar uma aplicação específica de visão computacional denominada **`RGB2Gray`**.

* **O que é:** Um microsserviço que consome fluxos de vídeo de câmeras e realiza o processamento de imagens (conversão de RGB para tons de cinza).
* **Por que foi escolhida:** Aplicações de visão computacional têm uma demanda altíssima e flutuante de CPU e Memória dependendo do fluxo de quadros. A `RGB2Gray` expõe métricas vitais como *Frames Por Segundo (FPS)* e *Tempo de Processamento*, tornando-se o cenário ideal para testar a elasticidade do cluster.
* **Comportamento:** Opera com um número variável de réplicas (1 a 3) e limites escalonáveis de CPU (50m a 1 core) e RAM (64Mi a 1Gi).

---

## ⚙️ Desenvolvimento do Modelo Neural

O coração do sistema é uma rede neural profunda adaptada da arquitetura **Temporal Fusion Transformer (TFT)**, desenhada para capturar dependências complexas em séries temporais. Devido à natureza discreta do provisionamento de infraestrutura, o problema de regressão foi convertido em **classificação**.

### 1. Engenharia de Features
Em vez de alimentar a rede com dados temporais brutos e ruidosos, o script `preprocess.py` transforma janelas de tempo de 52 passos em **10 features estatísticas de alto nível** para o tempo de processamento e contagem de frames:
* Média, Desvio Padrão, Mínimo, Máximo e Percentil 95 (P95).

### 2. Classes de Desempenho (Target)
O estado do microsserviço é rotulado em 3 classes baseadas no pico máximo de tempo de processamento:
* **Classe 0 (Estável):** Tempo $\le$ 0.07s
* **Classe 1 (Sob Pressão):** Tempo > 0.07s e $\le$ 0.15s
* **Classe 2 (Crítico):** Tempo > 0.15s

### 3. Arquitetura e Treinamento
* Construído com `TensorFlow` e `Keras`.
* Utiliza camadas de **Multi-Head Attention** para aprender a correlação entre as métricas da aplicação e a carga de recursos.
* **Otimização:** A biblioteca `Keras Tuner` (algoritmo Hyperband) automatizou a busca pelos melhores hiperparâmetros (1 camada oculta de 192 dimensões, 4 heads de atenção, dropout de 0.3 e learning rate de 0.0004).
* **Resultado:** O modelo alcançou **95,51% de acurácia** no conjunto de testes.

---

## 🚀 O Agente Autoscaler (Saída e Decisão)

O script `neural_model.py` é a materialização do modelo dentro do cluster Kubernetes. 

### Para que serve?
Ele atua como um observador passivo-ativo. A cada ciclo (ex: 5 minutos), ele:
1. Interroga a API do Kubernetes para saber os limites atuais de CPU/Memória e o número de réplicas da `RGB2Gray`.
2. Consome os rastreios (*traces*) do **Zipkin** para calcular o desempenho recente.
3. Submete os dados ao modelo neural treinado (`.h5`), que prevê se o sistema continuará *Estável*, entrará *Sob Pressão* ou ficará *Crítico*.

### Saída do Agente
Com base na previsão, o agente calcula a nova matriz de recursos necessários:
* **Se Sob Pressão (Scale-Up Moderado):** Adiciona +1 Réplica. Se o limite de réplicas foi atingido, aumenta a CPU para o próximo nível.
* **Se Crítico (Scale-Up Agressivo):** Aumenta CPU **e** Memória para o próximo nível, além de adicionar +1 Réplica.

A saída final do agente é uma mensagem publicada via **RabbitMQ** (utilizando a biblioteca `is_wire`) formatada como um manifesto de recursos que o orquestrador do LabSEA compreende nativamente:

```json
// Tópico: Metrics.RGB2Gray
{
  "cpu": "200m",
  "memory": "256Mi",
  "replicas": "2"
}
