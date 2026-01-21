#aquí el modelo generado no se usa para nada, pero es que tendría que hacer otro modelo de regresión lineal y voy sin tiempo.

import shap #SHAP FUNCIONA CON MODELOS SCIKIT-LEARN
#Statsmodels NO ES SCIKIT-LEARN
import matplotlib.pyplot as plt
from src.entrenamiento_modelos.entrenamiento_RL import base_RL
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm

def shap_RL(data=None):
    """Función para generar explicaciones SHAP para Regresión Lineal"""
    
    # Cargar el modelo de regresión lineal
    with open("modelos/modelos_generados/modelo_RegresionLineal.pkl", "rb") as f:
        modelo_rl = joblib.load(f)

    # Obtener los datos de entrenamiento y validación
    X_train, X_val, y_train, y_val = base_RL()

    # Tomar una muestra para SHAP (100 filas para evitar problemas de memoria)
    X_val_sample = X_val.sample(n=100, random_state=42)

    # Para modelos de statsmodels, necesitamos crear un wrapper o usar un modelo compatible con SHAP
    # Vamos a crear un LinearRegression de sklearn usando los mismos datos para SHAP
    sklearn_model = LinearRegression()

    # Entrenar el modelo sklearn con los mismos datos (sin la constante para sklearn)
    sklearn_model.fit(X_train, y_train)

    # Crear el explicador SHAP para regresión lineal usando solo las características originales
    explainer_rl = shap.LinearExplainer(sklearn_model, X_train)
    shap_values_rl = explainer_rl.shap_values(X_val_sample)

    # Generar el gráfico de resumen SHAP
    shap.summary_plot(shap_values_rl, X_val_sample, show=False)
    plt.title('SHAP Summary Plot - Regresión Lineal')
    plt.tight_layout()
    path = "resultados/shap/RegresionLineal_summary.png"
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return path

# Se hace de distinta manera, pero al final la matematica es la misma al crear el modelo pal shap asi que no hay problema, el modelo original y el del shap son matemáticamente identicos
#Statsmodels: y = β₀ + β₁x₁ + β₂x₂ + ... + εᵢ
#Sklearn: y = β₀ + β₁x₁ + β₂x₂ + ...