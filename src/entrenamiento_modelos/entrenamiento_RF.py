import numpy as np
import joblib
from src.preprocesado import split_entrenamientoyvalidacion, merge_datasets, filtrarPorCiudades, extraer_fechas, hacer_label_encoding, dropear_columna, hacer_dummy_encoding, hacer_onehot
from src.metricas import evaluar_modelo
from modelos.RandomForest import crear_RandomForest
from modelos.RegresorLineal import crear_RegresorLineal
from modelos.XGBoost import crear_XGBoost_simple, crear_XGBoost_Hibrido
import os

def base_RF():
    """Esta función prepara los datos para el modelo Random Forest."""
    df = merge_datasets()
    
    #Filtro por ciudad
    ciudad_df = filtrarPorCiudades(df, "Quito")

    #Quito las fechas y me quedo con dias meses etc
    ciudad_df = extraer_fechas(ciudad_df)
    ciudad_df = dropear_columna(ciudad_df, "city")
    ciudad_df = dropear_columna(ciudad_df, "state")

    #LABELENCODER
    ciudad_df = hacer_dummy_encoding(ciudad_df, ['family', 'type'])
    
    X_train, X_val, y_train, y_val = split_entrenamientoyvalidacion(ciudad_df)

    return X_train, X_val, y_train, y_val


def entrenar_RandomForest():
    """Esta función devuelve los modelos de clasificación y regresión entrenados."""
    X_train, X_val, y_train, y_val = base_RF()
    
    #Creo el modelo randomForest
    modelo_clasificacion, modelo_regresion = crear_RandomForest()

    #Lo entreno (hibridamente)
    modelo_clasificacion = modelo_clasificacion.fit(X_train, (y_train > 0).astype(int))
    modelo_regresion = modelo_regresion.fit(X_train[y_train > 0], y_train[y_train > 0]) 
    
    return modelo_clasificacion, modelo_regresion

def generar_modelo_RandomForest():
    modelo_clasificacion, modelo_regresion = entrenar_RandomForest()
    # Guardar el modelo
    joblib.dump(modelo_clasificacion, "modelos/modelos_generados/modelo_RandomForest_clasificacion.pkl")
    joblib.dump(modelo_regresion, "modelos/modelos_generados/modelo_RandomForest_regresion.pkl")
    


if __name__ == "__main__":
    generar_modelo_RandomForest()

    #Estoy no metiendo nada por referencia y tal vez esto pueda ser un error