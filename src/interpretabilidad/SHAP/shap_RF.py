import shap
import matplotlib.pyplot as plt
from src.entrenamiento_modelos.entrenamiento_RF import base_RF
import joblib

def shap_RF(data=None):
    """Función para generar explicaciones SHAP para Random Forest"""
    
    with open("modelos/modelos_generados/modelo_RandomForest_clasificacion.pkl", "rb") as c:
        modelo_clf = joblib.load(c)

    with open("modelos/modelos_generados/modelo_RandomForest_regresion.pkl", "rb") as r:
        modelo_reg = joblib.load(r)

    X_train, X_val, y_train, y_val = base_RF()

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

    shap.summary_plot(shap_values_to_plot, X_val_sample, plot_type="dot", show=False)
    plt.title('SHAP Summary Plot - Random Forest Clasificación')
    plt.tight_layout()
    clasificacion_path = "resultados/shap/RandomForest_Clasificacion_summary.png"
    plt.savefig(clasificacion_path, dpi=300, bbox_inches='tight')
    plt.close()

    # --- SHAP Regresión ---
    explainer_reg = shap.TreeExplainer(modelo_reg)
    shap_values_reg = explainer_reg.shap_values(X_val_sample)

    shap.summary_plot(shap_values_reg, X_val_sample, show=False)
    plt.title('SHAP Summary Plot - Random Forest Regresión')
    plt.tight_layout()
    regresion_path = "resultados/shap/RandomForest_Regresion_summary.png"
    plt.savefig(regresion_path, dpi=300, bbox_inches='tight')
    plt.close()
    print("hola")

    # Retornar la ruta de la imagen de clasificación (o podrías retornar ambas)
    return clasificacion_path, regresion_path

