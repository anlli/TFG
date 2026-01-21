import numpy as np
import joblib
from src.preprocesado import split_entrenamientoyvalidacion, merge_datasets, filtrarPorCiudades, extraer_fechas, hacer_label_encoding, dropear_columna, hacer_dummy_encoding, hacer_onehot
from src.metricas import evaluar_modelo
from modelos.RandomForest import crear_RandomForest
from modelos.RegresorLineal import crear_RegresorLineal
from modelos.XGBoost import crear_XGBoost_simple, crear_XGBoost_Hibrido
import os

def base_RL():
    df = merge_datasets()
    
    #Filtro por ciudad
    ciudad_df = filtrarPorCiudades(df, "Quito")

    #Quito las fechas y me quedo con dias meses etc
    ciudad_df = extraer_fechas(ciudad_df)

    #Dropear columnas  
    ciudad_df = dropear_columna(ciudad_df, "id")
    ciudad_df = dropear_columna(ciudad_df, "city")
    ciudad_df = dropear_columna(ciudad_df, "state")
    ciudad_df = dropear_columna(ciudad_df, "store_nbr")
    ciudad_df = dropear_columna(ciudad_df, "is_weekend")

    #Dummies
    ciudad_df = hacer_dummy_encoding(ciudad_df, ['family', 'type', 'weekday'])

    #Onehot
    ciudad_df = hacer_onehot(ciudad_df)
    
    X_train, X_val, y_train, y_val = split_entrenamientoyvalidacion(ciudad_df)

    return X_train, X_val, y_train, y_val


def entrenar_RegresionLineal():
    # Se supone que ya se han realizado los pasos de preprocesamiento
    X_train, X_val, y_train, y_val = base_RL()

    # Creo el modelo de regresión lineal
    modelo = crear_RegresorLineal(X_train, y_train)

    # Lo entreno (fit the model)
    modelo = modelo.fit()

    return modelo

def generar_modelo_RegresionLineal():
    modelo = entrenar_RegresionLineal()
    # Guardar el modelo entrenado
    joblib.dump(modelo, "modelos/modelos_generados/modelo_RegresionLineal.pkl")


if __name__ == "__main__":
    generar_modelo_RegresionLineal()