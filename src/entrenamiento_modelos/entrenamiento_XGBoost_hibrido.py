import numpy as np
import joblib
from src.preprocesado import split_entrenamientoyvalidacion, merge_datasets, filtrarPorCiudades, extraer_fechas, hacer_label_encoding, dropear_columna, hacer_dummy_encoding, hacer_onehot
from src.metricas import evaluar_modelo
from modelos.RandomForest import crear_RandomForest
from modelos.RegresorLineal import crear_RegresorLineal
from modelos.XGBoost import crear_XGBoost_simple, crear_XGBoost_Hibrido

def base_XGBoost_Hibrido():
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

def entrenar_XGBoost_Hibrido():
    X_train, X_val, y_train, y_val = base_XGBoost_Hibrido()

    # Creo el modelo XGBoost
    clf, reg = crear_XGBoost_Hibrido()

    # Etiquetas binarias para clasificador
    y_train_clf = (y_train > 0).astype(int)
    y_val_clf = (y_val > 0).astype(int)

    # Modelo Regresor (solo ventas > 0)
    mask_train = y_train > 0
    mask_val = y_val > 0

    # Lo entreno (hibridamente)
    clf = clf.fit(
    X_train, y_train_clf,
    eval_set=[(X_val, y_val_clf)],
    verbose=True
    )

    reg = reg.fit(
    X_train[mask_train], y_train[mask_train],
    eval_set=[(X_val[mask_val], y_val[mask_val])],
    verbose=True
    )

    #Calculo y_pred (hibridamente)
    #proba_val = clf.predict_proba(X_val)[:, 1]  # probabilidad de que haya ventas
    #umbral = 0.5  # se puede ajustar
    # y_pred = np.where(proba_val < umbral, 0, reg.predict(X_val))
    
    #Lo evaluo
    #evaluar_modelo(y_val, y_pred)
    return clf, reg

def generar_modelo_XGBoost_Hibrido():
    clf, reg = entrenar_XGBoost_Hibrido()
    # Guardar el modelo
    joblib.dump(clf, "modelos/modelos_generados/modelo_XGBoost_clasificacion.pkl")
    joblib.dump(reg, "modelos/modelos_generados/modelo_XGBoost_regresion.pkl")



if __name__ == "__main__":
    generar_modelo_XGBoost_Hibrido()