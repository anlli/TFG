from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
import lime
import lime.lime_tabular
from src.entrenamiento_modelos.entrenamiento_RL import base_RL
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def lime_RL(data=None):
    """Función para generar explicaciones LIME para Regresión Lineal"""
    
    # Cargar datos
    X_train, X_val, y_train, y_val = base_RL()

    # Cargar modelos entrenados
    with open("modelos/modelos_generados/modelo_RegresionLineal.pkl", "rb") as f:
        rl = joblib.load(f) #rl es el modelo entrenado

    # Función de predicción híbrida para LIME (no se puede importar ya probe)
    def predict_function_hybrid(X):
        """Función de predicción híbrida que combina clasificación y regresión"""
        import statsmodels.api as sm
        # Asegurar que X tenga la forma correcta
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        # Agregar constante como se hizo durante el entrenamiento
        X_with_const = sm.add_constant(X, prepend=True, has_constant='add')
        y_pred = rl.predict(X_with_const) #aquí es donde se usa el modelo entrenado
        return y_pred

    # Generar predicciones para evaluación
    y_pred = predict_function_hybrid(X_train)
    # --- Métricas de regresión ---
    mse = mean_squared_error(y_train, y_pred)
    mae = mean_absolute_error(y_train, y_pred)
    r2 = r2_score(y_train, y_pred)

    # --- LIME explicación local (regresión) ---
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train.values,
        feature_names=list(X_train.columns),
        mode='regression',
        random_state=42
    )

    # Asegurar que exista el directorio de salida
    base_dir = os.path.join("resultados", "lime", "RL")
    os.makedirs(base_dir, exist_ok=True)

    # Explicar una instancia específica
    idx = 0  # Primera instancia del conjunto de validación
    instance = X_val.iloc[idx].values.reshape(1, -1)

    explanation = explainer.explain_instance(
        X_val.iloc[idx].values,
        predict_function_hybrid,
        num_features=10
    )

    file_path = os.path.join(base_dir, 'lime_explanation.html')
    explanation.save_to_file(file_path)

    # Insertar cabecera con valor real y predicción
    with open(file_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    html_content = html_content.replace(
        "<body>",
        f"<body><h2>Instancia {idx} - Valor real: {y_val.iloc[idx]:.4f} | Predicción: {predict_function_hybrid(instance)[0]:.4f}</h2><br>"
    )

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    # Explicar múltiples instancias (hasta 5 o el tamaño del conjunto)
    n_to_explain = min(5, len(X_val))

    for i in range(n_to_explain):
        instance = X_val.iloc[i].values.reshape(1, -1)
        pred = float(predict_function_hybrid(instance)[0])
        real = float(y_val.iloc[i])

        explanation = explainer.explain_instance(
            X_val.iloc[i].values,
            predict_function_hybrid,
            num_features=5
        )

        file_path_i = os.path.join(base_dir, f"lime_explanation_{i}.html")
        explanation.save_to_file(file_path_i)

        with open(file_path_i, "r", encoding="utf-8") as f:
            html_content = f.read()

        html_content = html_content.replace(
            "<body>",
            f"<body><h2>Instancia {i} - Valor real: {real:.4f} | Predicción: {pred:.4f}</h2><br>"
        )

        with open(file_path_i, "w", encoding="utf-8") as f:
            f.write(html_content)

    return file_path  