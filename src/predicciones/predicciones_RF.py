import pandas as pd
import numpy as np
from src.entrenamiento_modelos.entrenamiento_RF import entrenar_RandomForest, base_RF
from src.metricas import evaluar_modelo

modelo_clasificacion, modelo_regresion = entrenar_RandomForest()
X_train, X_val, y_train, y_val = base_RF()

def generar_predicciones_RF():

    #Calculo y_pred (hibridamente)
    p_clasificacion = modelo_clasificacion.predict_proba(X_val)[:, 1]
    p_regresion = modelo_regresion.predict(X_val)
    umbral = 0.5
    y_pred = np.where(p_clasificacion > umbral, p_regresion, 0)

    #df_pred = pd.DataFrame({"pred": y_pred})
    #df_pred.to_csv(f"resultados/predicciones/predicciones_RF.csv", index=False)

    #Lo evaluo
    evaluar_modelo(y_val, y_pred)

    return y_pred #que devuelva las predicciones por si lo necesito (AL FINAL LIME NO)

    #ahora mismo no esta devolviendo nada la función en sí pero va a devolver todo lo que definí en métricas

if __name__ == "__main__":
    generar_predicciones_RF()
