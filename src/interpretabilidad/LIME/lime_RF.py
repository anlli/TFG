from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
import lime
import lime.lime_tabular
from src.entrenamiento_modelos.entrenamiento_RF import base_RF
import joblib
import os
import numpy as np
import pandas as pd

def lime_RF(data=None):
    """Función para generar explicaciones LIME para Random Forest"""
    
    # Cargar datos
    X_train, X_val, y_train, y_val = base_RF()

    # Cargar modelos entrenados
    with open("modelos/modelos_generados/modelo_RandomForest_clasificacion.pkl", "rb") as f:
        clf = joblib.load(f) #clf es el modelo entrenado

    with open("modelos/modelos_generados/modelo_RandomForest_regresion.pkl", "rb") as f:
        reg = joblib.load(f) #reg es el modelo entrenado

    # Función de predicción híbrida para LIME (no se puede importar ya probe)
    def predict_function_hybrid(X):
        """Función de predicción híbrida que combina clasificación y regresión"""
        p_clasificacion = clf.predict_proba(X)[:, 1]
        p_regresion = reg.predict(X)
        umbral = 0.5
        y_pred = np.where(p_clasificacion > umbral, p_regresion, 0)
        return y_pred

    # Generar predicciones para evaluación
    y_pred = predict_function_hybrid(X_val)

    #--- Métricas ---
    y_test_bin = (y_val > 0).astype(int)
    y_pred_bin = (y_pred > 0).astype(int)
    f1 = f1_score(y_test_bin, y_pred_bin, average="macro")

    # --- LIME explicación local ---
    # Crear el explicador LIME
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train.values,
        feature_names=X_train.columns,
        mode='regression',
        random_state=42
    )

    # Asegurar que el directorio existe
    os.makedirs('resultados/lime/RF', exist_ok=True)

    # Explicar una instancia específica
    idx = 0  # Primera instancia del conjunto de validación
    instance = X_val.iloc[idx].values.reshape(1, -1)

    # Generar explicación
    explanation = explainer.explain_instance(
        X_val.iloc[idx].values, 
        predict_function_hybrid, 
        num_features=10  # Mostrar las 10 características más importantes
    )

    # Guardar la explicación como HTML con valor real y predicción
    file_path = 'resultados/lime/RF/lime_explanation.html'
    explanation.save_to_file(file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    html_content = html_content.replace(
        "<body>",
        f"<body><h2>Instancia {idx} - Valor real: {y_val.iloc[idx]:.2f} | Predicción: {predict_function_hybrid(instance)[0]:.2f}</h2><br>"
    )

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    # Si quieres explicar múltiples instancias
    print("\nExplicando múltiples instancias...")
    for i in range(5):  # Explicar las primeras 5 instancias
        instance = X_val.iloc[i].values.reshape(1, -1)
        pred = predict_function_hybrid(instance)[0]
        real = y_val.iloc[i]

        explanation = explainer.explain_instance(
            X_val.iloc[i].values, 
            predict_function_hybrid, 
            num_features=5
        )

        file_path_i = f"resultados/lime/RF/lime_explanation_{i}.html"
        explanation.save_to_file(file_path_i)

        with open(file_path_i, "r", encoding="utf-8") as f:
            html_content = f.read()

        html_content = html_content.replace(
            "<body>",
            f"<body><h2>Instancia {i} - Valor real: {real:.2f} | Predicción: {pred:.2f}</h2><br>"
        )

        with open(file_path_i, "w", encoding="utf-8") as f:
            f.write(html_content)
    
    return file_path  # Retorna la ruta del archivo principal







#-- SHAP clasificacion ---


