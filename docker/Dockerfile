FROM python:3.11-slim

# Defina o diretório de trabalho dentro do contêiner
WORKDIR /app

# Copie o ficheiro de dependências primeiro para aproveitar o cache do Docker
COPY requirements.txt .

# Instale as dependências
# A flag --no-cache-dir reduz o tamanho final da imagem
RUN pip install --no-cache-dir -r requirements.txt

# Copie os artefactos do modelo e o script da aplicação
COPY transformer_classifier_featured.h5 .
COPY feature_scaler.joblib .
COPY neural_model.py .

# Comando para executar a aplicação quando o contêiner iniciar
CMD ["python", "neural_model.py"]
