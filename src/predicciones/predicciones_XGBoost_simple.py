import pandas as pd
import numpy as np
from src.entrenamiento_modelos.entrenamiento_XGBoost_simple import entrenar_XGBoost_simple, base_XGBoost_simple
from src.metricas import evaluar_modelo

modelo = entrenar_XGBoost_simple()
X_train, X_val, y_train, y_val = base_XGBoost_simple()

def generar_predicciones_XGBoost_simple():

    #Calculo y_pred
    y_pred = modelo.predict(X_val)
    y_pred = np.maximum(0, y_pred)  # Asegurar que no haya predicciones negativas

    #Lo evaluo
    #evaluar_modelo(y_val, y_pred)

    df_pred = pd.DataFrame({"pred": y_pred})
    df_pred.to_csv(f"resultados/predicciones/predicciones_XGBoost_simple.csv", index=False)

    return y_pred #que devuelva las predicciones por si lo necesito (AL FINAL LIME NO)

    #ahora mismo no esta devolviendo nada la función en sí pero va a devolver todo lo que definí en métricas

if __name__ == "__main__":
    generar_predicciones_XGBoost_simple()
