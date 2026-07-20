# train_model.py
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import keras_tuner as kt
from sklearn.model_selection import train_test_split
import os
import shutil

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'

# --- PARTE 1: PREPARAÇÃO DOS DADOS ---
df = pd.read_csv('rgb2gray_featured_final.csv')
X = df.drop('performance_class', axis=1)
y = df['performance_class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)

print(f"Dados carregados e divididos. Shape de treino: {X_train.shape}")

# --- PARTE 2: BUSCA DE HIPERPARÂMETROS E TREINAMENTO ---
def build_model(hp):
    num_features = X_train.shape[1]
    num_layers = hp.Int("num_layers", 1, 3)
    embed_dim = hp.Choice("embed_dim", [32, 64, 128])
    ff_dim = hp.Int("ff_dim", 64, 256, step=64)
    num_heads = hp.Choice("num_heads", [2, 4, 8])
    learning_rate = hp.Float("learning_rate", 1e-4, 1e-2, sampling="log")
    dropout_rate = hp.Float("dropout_rate", 0.1, 0.5, step=0.1)
    
    inputs = keras.Input(shape=(num_features,))
    x = layers.Reshape((num_features, 1))(inputs)
    x = layers.Dense(embed_dim)(x)
    
    for _ in range(num_layers):
        key_dim = max(1, embed_dim // num_heads)
        attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(x, x)
        x = layers.LayerNormalization()(x + attn_output)
        ffn = keras.Sequential([layers.Dense(ff_dim, activation="relu"), layers.Dropout(dropout_rate), layers.Dense(embed_dim)])
        x = layers.LayerNormalization()(x + ffn(x))
    
    x = layers.Flatten()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(ff_dim, activation="relu")(x)
    outputs = layers.Dense(3, activation="softmax")(x)
    
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

tuner_dir = "keras_tuner_featured"
if os.path.exists(tuner_dir): shutil.rmtree(tuner_dir)
tuner = kt.Hyperband(build_model, objective="val_accuracy", max_epochs=50, factor=3, directory=tuner_dir, project_name="transformer_featured")

print("\nIniciando a busca por hiperparâmetros...")
tuner.search(X_train, y_train, epochs=50, validation_split=0.2, callbacks=[keras.callbacks.EarlyStopping('val_loss', patience=5)])

best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print("\n--- Melhores Hiperparâmetros Encontrados ---")
for hp in ['num_layers', 'embed_dim', 'ff_dim', 'num_heads', 'dropout_rate', 'learning_rate']: print(f" - {hp}: {best_hps.get(hp)}")

print("\nTreinando o modelo final...")
final_model = tuner.hypermodel.build(best_hps)
early_stopping = keras.callbacks.EarlyStopping('val_loss', patience=10, restore_best_weights=True)
final_model.fit(X_train, y_train, validation_split=0.2, epochs=150, batch_size=64, callbacks=[early_stopping], verbose=2)

# --- PARTE 3: AVALIAÇÃO E SALVAMENTO ---
print("\nAvaliando o modelo final no conjunto de teste...")
test_loss, test_accuracy = final_model.evaluate(X_test, y_test)
print(f"\n--- Resultado Final com Engenharia de Features ---")
print(f"  - Perda (Loss) no Teste: {test_loss:.4f}")
print(f"  - Acurácia (Accuracy) no Teste: {test_accuracy*100:.2f}%")

model_filename_h5 = 'transformer_classifier_featured.h5'
final_model.save(model_filename_h5)
print(f"\nModelo completo salvo no formato H5 em: {model_filename_h5}")