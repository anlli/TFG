import shap
import matplotlib.pyplot as plt
from torch import lt
from src.entrenamiento_modelos.entrenamiento_XGBoost_hibrido import base_XGBoost_Hibrido
import joblib

def shap_XGBoost_Hibrido(data=None):

    with open("modelos/modelos_generados/modelo_XGBoost_clasificacion.pkl", "rb") as c:
        modelo_clf = joblib.load(c)

    with open("modelos/modelos_generados/modelo_XGBoost_regresion.pkl", "rb") as r:
        modelo_reg = joblib.load(r)

    X_train, X_val, y_train, y_val = base_XGBoost_Hibrido()

    X_val_sample = X_val.sample(n=100, random_state=42) #100 filas para que no me pete

#Crear el explicador SHAP
    explainer_clf = shap.TreeExplainer(modelo_clf)
    shap_values_clf = explainer_clf.shap_values(X_val_sample)

# Si es clasificación binaria, shap_values devuelve lista [clase_0, clase_1]
# Generalmente interesa la clase positiva (clase_1)
    if isinstance(shap_values_clf, list):
        shap_values_to_plot = shap_values_clf[1]
    else:
        shap_values_to_plot = shap_values_clf

    shap.summary_plot(shap_values_to_plot, X_val_sample, show=False)
    plt.title('SHAP Summary Plot - XGBoost Híbrido Clasificación')
    plt.tight_layout()
    clasificacion_path = "resultados/shap/XGBoost_Hibrido_Clasificacion_summary.png"
    plt.savefig(clasificacion_path, dpi=300, bbox_inches='tight')
    plt.close()


# --- SHAP Regresión ---
    explainer_reg = shap.TreeExplainer(modelo_reg)
    shap_values_reg = explainer_reg.shap_values(X_val_sample)

    shap.summary_plot(shap_values_reg, X_val_sample, show=False)
    plt.title('SHAP Summary Plot - XGBoost Híbrido Regresión')
    plt.tight_layout()
    regresion_path = "resultados/shap/XGBoost_Hibrido_Regresion_summary.png"
    plt.savefig(regresion_path, dpi=300, bbox_inches='tight')
    plt.close()

    return clasificacion_path, regresion_path