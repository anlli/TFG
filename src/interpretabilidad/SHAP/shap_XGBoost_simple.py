import shap
import matplotlib.pyplot as plt
from src.entrenamiento_modelos.entrenamiento_XGBoost_simple import base_XGBoost_simple
import joblib

def shap_XGBoost_simple():

    with open("modelos/modelos_generados/modelo_XGBoost_simple.pkl", "rb") as c:
        modelo = joblib.load(c)

    X_train, X_val, y_train, y_val = base_XGBoost_simple()

    X_val_sample = X_val.sample(n=100, random_state=42) #100 filas para que no me pete

    #Crear el explicador SHAP
    explainer = shap.TreeExplainer(modelo)
    shap_values = explainer.shap_values(X_val_sample)

    # Si es clasificación binaria, shap_values devuelve lista [clase_0, clase_1]
    # Generalmente interesa la clase positiva (clase_1)
    if isinstance(shap_values, list):
        shap_values_to_plot = shap_values[1]
    else:
        shap_values_to_plot = shap_values

    shap.summary_plot(shap_values_to_plot, X_val_sample, show=False)
    plt.title('SHAP Summary Plot - XGBoost Simple')
    plt.tight_layout()
    path = "resultados/shap/XGBoost_simple_summary.png"
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    

    return path
    



