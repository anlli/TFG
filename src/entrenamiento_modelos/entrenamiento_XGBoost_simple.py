import numpy as np
import joblib
from src.preprocesado import split_entrenamientoyvalidacion, merge_datasets, filtrarPorCiudades, extraer_fechas, hacer_label_encoding, dropear_columna, hacer_dummy_encoding, hacer_onehot
from src.metricas import evaluar_modelo
from modelos.RandomForest import crear_RandomForest
from modelos.RegresorLineal import crear_RegresorLineal
from modelos.XGBoost import crear_XGBoost_simple, crear_XGBoost_Hibrido

def base_XGBoost_simple():
    #Se carga el df ya mergeado y todo
    df = merge_datasets()

    #Filtro por ciudad
    ciudad_df = filtrarPorCiudades(df, "Quito")

    #Quito las fechas y me quedo con dias meses etc
    ciudad_df = extraer_fechas(ciudad_df)

    #Dropear columnas  
    ciudad_df = dropear_columna(ciudad_df, "city")
    ciudad_df = dropear_columna(ciudad_df, "state")

    #Dummies
    ciudad_df = hacer_dummy_encoding(ciudad_df, ['family', 'type'])

    #Onehot
    ciudad_df = hacer_onehot(ciudad_df)
    # Se supone que ya se han realizado los pasos de preprocesamiento
    X_train, X_val, y_train, y_val = split_entrenamientoyvalidacion(ciudad_df)

    return X_train, X_val, y_train, y_val

def entrenar_XGBoost_simple():
    X_train, X_val, y_train, y_val = base_XGBoost_simple()

    # Creo el modelo XGBoost
    modelo = crear_XGBoost_simple()

    # Lo entreno
    modelo = modelo.fit(X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=True)

    #Calculo y_pred
    #y_pred = modelo.predict(X_val)
    #y_pred = np.maximum(0, y_pred)  # Asegurar que no haya predicciones negativas

    #Lo evaluo
    #evaluar_modelo(y_val, y_pred)
    return modelo

def generar_modelo_XGBoost_simple():
    modelo = entrenar_XGBoost_simple()
    # Guardar el modelo
    joblib.dump(modelo, "modelos/modelos_generados/modelo_XGBoost_simple.pkl")

if __name__ == "__main__":
    generar_modelo_XGBoost_simple()