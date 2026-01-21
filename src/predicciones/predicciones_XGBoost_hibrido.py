import pandas as pd
import numpy as np
from src.entrenamiento_modelos.entrenamiento_XGBoost_hibrido import base_XGBoost_Hibrido, entrenar_XGBoost_Hibrido
from src.metricas import evaluar_modelo

modelo_clasificacion, modelo_regresion = entrenar_XGBoost_Hibrido()
X_train, X_val, y_train, y_val = base_XGBoost_Hibrido()

def generar_predicciones_XGBoost_hibrido():

    #Calculo y_pred (hibridamente)
    proba_val = modelo_clasificacion.predict_proba(X_val)[:, 1]  # probabilidad de que haya ventas
    umbral = 0.5  # se puede ajustar
    y_pred = np.where(proba_val < umbral, 0, modelo_regresion.predict(X_val))

    df_pred = pd.DataFrame({"pred": y_pred})
    df_pred.to_csv(f"resultados/predicciones/predicciones_XGBoost_hibrido.csv", index=False)

    #Lo evaluo
    #evaluar_modelo(y_val, y_pred)

    return y_pred #que devuelva las predicciones por si lo necesito (AL FINAL LIME NO)

    #ahora mismo no esta devolviendo nada la función en sí pero va a devolver todo lo que definí en métricas

if __name__ == "__main__":
    generar_predicciones_XGBoost_hibrido()
