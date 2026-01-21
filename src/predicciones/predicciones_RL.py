import pandas as pd
import numpy as np
from src.entrenamiento_modelos.entrenamiento_RL import entrenar_RegresionLineal, base_RL
from src.metricas import evaluar_modelo
import statsmodels.api as sm

modelo = entrenar_RegresionLineal()
X_train, X_val, y_train, y_val = base_RL()

def generar_predicciones_RL():

    X_val_const = sm.add_constant(X_val, prepend=True)
    y_pred = modelo.predict(X_val_const)

    #df_pred = pd.DataFrame({"pred": y_pred})
    #df_pred.to_csv(f"resultados/predicciones/predicciones_RL.csv", index=False)

    #Lo evaluo
    #evaluar_modelo(y_val, y_pred)

    return y_pred #que devuelva las predicciones por si lo necesito (AL FINAL LIME NO)

    #ahora mismo no esta devolviendo nada la función en sí pero va a devolver todo lo que definí en métricas


if __name__ == "__main__":
    generar_predicciones_RL()
