import numpy as np
import joblib
from src.preprocesado import entrenar_validar_deep, merge_datasets, filtrarPorCiudades, extraer_fechas, hacer_label_encoding, dropear_columna, hacer_dummy_encoding, hacer_onehot
from src.metricas import evaluar_modelo
from modelos.LSTM import crear_LSTM
from modelos.XGBoost import crear_XGBoost_simple, crear_XGBoost_Hibrido
import os

def base_LSTM():
    """Esta función prepara los datos para el modelo LSTM."""
    df = merge_datasets()
    
    #Filtro por ciudad
    ciudad_df = filtrarPorCiudades(df, "Quito")

    ciudad_df = dropear_columna(ciudad_df, "city")
    ciudad_df = dropear_columna(ciudad_df, "state")

    #LABELENCODER
    ciudad_df = hacer_label_encoding(ciudad_df, ['type'])

    train_target, val_target, train_future_covs, val_future_covs = entrenar_validar_deep(ciudad_df)

    return train_target, val_target, train_future_covs, val_future_covs


def entrenar_LSTM():
    """Esta función devuelve los modelos de clasificación y regresión entrenados."""
    train_target, val_target, train_future_covs, val_future_covs = base_LSTM()

    #Creo el modelo LSTM
    modelo = crear_LSTM()

    #Lo entreno 
    n_series = min(10, len(train_target))  # Solo las primeras 10 series de familias (porque sino peta)

    train_subset = train_target[:n_series]
    val_subset = val_target[:n_series]
    future_covs_subset = train_future_covs[:n_series]
    val_future_covs_subset = val_future_covs[:n_series]
#solo se tiene en cuenta el futuro no el pasado, hay que revisarlo
    modelo = modelo.fit(
        series=train_subset,
        future_covariates=future_covs_subset,
        verbose=True,
        val_series=val_subset,
        val_future_covariates=val_future_covs_subset
    )

    return modelo 
    





def generar_modelo_LSTM():
    modelo= entrenar_LSTM()
    # Guardar el modelo
    joblib.dump(modelo, "modelos/modelos_generados/modelo_LSTM.pkl")
    



if __name__ == "__main__":
    generar_modelo_LSTM()