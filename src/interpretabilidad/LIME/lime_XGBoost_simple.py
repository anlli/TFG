from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
import lime
import lime.lime_tabular
from src.entrenamiento_modelos.entrenamiento_XGBoost_simple import base_XGBoost_simple
import joblib
import os
import numpy as np
import pandas as pd


def lime_XGBoost_Simple(data=None):
# Cargar datos
    X_train, X_val, y_train, y_val = base_XGBoost_simple()

    # Cargar modelos entrenados
    with open("modelos/modelos_generados/modelo_XGBoost_simple.pkl", "rb") as f:
        modelo = joblib.load(f) #clf es el modelo entrenado

# Función de predicción  para LIME (no se puede importar ya probe)
    def predict_function_lime(X):
        y_pred = modelo.predict(X)
        y_pred = np.maximum(0, y_pred)  # Asegurar que no haya predicciones negativas
        return y_pred

    y_pred = predict_function_lime(X_val)

    # --- LIME explicación local ---
# Crear el explicador LIME
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train.values,
        feature_names=X_train.columns,
        mode='regression',
        random_state=42
    )

# Explicar una instancia específica
    idx = 0  # Primera instancia del conjunto de validación
    instance = X_val.iloc[idx].values.reshape(1, -1)

# Generar explicación
    explanation = explainer.explain_instance(
        X_val.iloc[idx].values, 
        predict_function_lime, 
        num_features=10  # Mostrar las 10 características más importantes
    )

# Guardar la explicación como HTML con valor real y predicción
    file_path = 'resultados/lime/XGBoost_simple/lime_explanation.html'
    explanation.save_to_file(file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    html_content = html_content.replace(
        "<body>",
        f"<body><h2>Instancia {idx} - Valor real: {y_val.iloc[idx]:.2f} | Predicción: {predict_function_lime(instance)[0]:.2f}</h2><br>"
    )

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)

# Si quieres explicar múltiples instancias
    for i in range(5):  # Explicar las primeras 5 instancias
        instance = X_val.iloc[i].values.reshape(1, -1)
        pred = predict_function_lime(instance)[0]
        real = y_val.iloc[i]

        explanation = explainer.explain_instance(
            X_val.iloc[i].values, 
            predict_function_lime, 
            num_features=5
        )

        file_path = f"resultados/lime/XGBoost_simple/lime_explanation_{i}.html"
        explanation.save_to_file(file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            html_content = f.read()

        html_content = html_content.replace(
            "<body>",
            f"<body><h2>Instancia {i} - Valor real: {real:.2f} | Predicción: {pred:.2f}</h2><br>"
        )

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(html_content)

    return file_path

#-- SHAP clasificacion ---


