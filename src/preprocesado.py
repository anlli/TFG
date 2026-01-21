from darts import TimeSeries
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import TRAIN_RAW, STORES_RAW, OIL_RAW, HOLIDAYS_RAW, TRANSACTIONS_RAW, TRAIN_MERGED
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import LabelEncoder
from darts.dataprocessing.transformers import Scaler


def cargar_datos():
    """Carga los CSVs originales en dataframes."""
    train = pd.read_csv(TRAIN_RAW, parse_dates=["date"])
    stores = pd.read_csv(STORES_RAW)
    oil = pd.read_csv(OIL_RAW, parse_dates=["date"])
    holidays = pd.read_csv(HOLIDAYS_RAW, parse_dates=["date"])
    transactions = pd.read_csv(TRANSACTIONS_RAW, parse_dates=["date"])
    return train, stores, oil, holidays, transactions


def merge_datasets():
    """

    Aplica merges comunes a todos los modelos.
    
    
    """
    train, stores, oil, holidays, transactions = cargar_datos()

    # merge con stores
    df = train.merge(stores, on="store_nbr", how="left")

    # merge con oil
    df = df.merge(oil, on="date", how="left")

    # merge con holidays
    holidays['holiday_flag'] = 1
    holidays = holidays[(holidays['type'] == 'Holiday') & (holidays['locale'] == 'National')]
    df = df.merge(holidays[['date', 'holiday_flag']], on='date', how='left')

    # merge con transactions
    df = df.merge(transactions, on=["date", "store_nbr"], how="left")

    # Rellenar valores faltantes
    df['holiday_flag'] = df['holiday_flag'].fillna(0)
    df['transactions'] = df['transactions'].fillna(0)

    df['date'] = pd.to_datetime(df['date'])

    rellenar_valores_oil_con_interative_imputer(df)
    
    # guardar versión procesada
    #df.to_csv(TRAIN_MERGED, index=False)
    return df


def fill_missing_values(df):
    """Rellena los valores faltantes en el DataFrame."""
    return df.fillna(0)

def decodificar_fechas(df): #probablemente me lo carge
    """Convierte los strings de fecha en objetos datetime."""
    df['date'] = pd.to_datetime(df['date'])
    return df

def extraer_fechas(df):
    """Extrae características de fecha en el DataFrame (luego borra el date)"""
    df = df.copy() 
    
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['weekday'] = df['date'].dt.weekday
    df['is_weekend'] = df['weekday'].isin([5, 6]).astype(int)

    df = df.drop(columns=['date'])

    return df

def rellenar_valores_oil_con_interative_imputer(df):
    imputer = IterativeImputer(random_state=42)
    #Si sabes cuántas ventas hubo, cuántas transacciones se hicieron, 
    #y cuántos productos estaban en promoción en un día dado, 
    #esa información puede ayudar a inferir cuál fue el precio del petróleo en esa fecha, 
    #cuando está faltante.
    columasParaImputación = ['dcoilwtico', 'transactions', 'sales', 'onpromotion']
    columnasUsadas = [col for col in columasParaImputación if col in df.columns]

    df_temporal  = df[columnasUsadas]
    arrayImputado = imputer.fit_transform(df_temporal)

    df['dcoilwtico'] = arrayImputado[:, columnasUsadas.index('dcoilwtico')]
    return df


def hacer_label_encoding(df, columnas=None):
    """
    Aplica Label Encoding a las columnas indicadas de un DataFrame.
    
    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame de entrada
    columnas : list, opcional
        Lista de columnas a codificar. Si no se pasa, se detectan automáticamente
        las columnas de tipo object/category.
    
    Returns
    -------
    df_encoded : pd.DataFrame
        Copia del DataFrame con las columnas codificadas
    encoders : dict
        Diccionario con {columna: LabelEncoder}
    """
    df_encoded = df.copy()
    #encoders = {}
    
    if columnas is None:
        # detectar columnas categóricas automáticamente
        columnas = df_encoded.select_dtypes(include=["object", "category"]).columns.tolist()

    for col in columnas:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))  # por si hay NaN
        #encoders[col] = le
    
    return df_encoded

import pandas as pd

def hacer_dummy_encoding(df, columnas=None, drop_first=True):
    """
    Aplica Dummy Encoding a las columnas indicadas de un DataFrame.
    
    Parámetros
    ----------
    df : pd.DataFrame
        DataFrame de entrada
    columnas : list, opcional
        Lista de columnas a codificar. Si no se pasa, se detectan automáticamente
        las columnas categóricas (object o category).
    drop_first : bool, default=True
        Si True, elimina la primera categoría (para evitar colinealidad).
    
    Returns
    -------
    df_encoded : pd.DataFrame
        Copia del DataFrame con las columnas codificadas
    """
    df_encoded = df.copy()
    if columnas is None:
        columnas = df_encoded.select_dtypes(include=["object", "category"]).columns.tolist()

    df_encoded = pd.get_dummies(df_encoded, columns=columnas, drop_first=drop_first)
    return df_encoded

def hacer_onehot(df, columnas=None):
    df_encoded = df.copy()

    # Si no se especifican columnas, seleccionamos object, category y bool
    if columnas is None:
        columnas = df_encoded.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # Pasar booleanas a int (0/1)
    bool_cols = df_encoded.select_dtypes(include=["bool"]).columns
    if len(bool_cols) > 0:
        df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)
        # y las quitamos de la lista para no hacer one-hot sobre ellas
        columnas = [c for c in columnas if c not in bool_cols]

    # One-hot encoding solo a object/category
    if columnas:
        df_encoded = pd.get_dummies(df_encoded, columns=columnas, drop_first=False)

    # Asegurar que todo es numérico y sin NaNs
    df_encoded = df_encoded.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Convertir a float64 (para evitar mezcla de tipos raros)
    df_encoded = df_encoded.astype("float64")

    return df_encoded


def dropear_columna(df, col):
    """Función drop columnas en un dataframe"""
    df = df.drop(columns=[col])
    return df

def filtrarPorCiudades(df, ciudad):
    """Función para reducir el df a los datos de una ciudad en concreto (se pasa por referencia)"""
    ciudad_df = df[df["city"] == ciudad]
    return ciudad_df


def split_entrenamientoyvalidacion(df):
    """
    Para hacer la división entre datos de entrenamiento y validación
    
    Se da a entender que en cada modelo se eliminan algunas columnas (features) 
    Y ya una vez esté todo limpiado se hace la separación
    
    """
    X = df.drop(columns='sales')
    y = df['sales']

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_val, y_train, y_val

def agruparPorTiendaFamilia(df):
    df_agrupado = df.groupby(["store_nbr", "family"]).get_group((1, 'AUTOMOTIVE'))
    df_agrupado = df_agrupado.sort_values("date")
    return df_agrupado

def crear_series(df):
    objetivo = []
    past_covs = []
    future_covs = []

    for (store, family), df_agrupado in df.groupby(["store_nbr", "family"]):
        df_agrupado = df_agrupado.sort_values("date")

        # Objetivo (variable a predecir): ventas
        target_series = TimeSeries.from_dataframe(
            df_agrupado, 
            time_col="date", 
            value_cols="sales",
            fill_missing_dates=True,  # Rellenar fechas faltantes
            freq='D',  # Frecuencia diaria
            fillna_value=0  # Rellenar NaN con 0
        )
        objetivo.append(target_series)

        # Covariables pasadas: transacciones, promociones, petróleo
        past_series = TimeSeries.from_dataframe(
            df_agrupado, 
            time_col="date", 
            value_cols=["transactions", "onpromotion", "dcoilwtico"],
            fill_missing_dates=True,
            freq='D',
            fillna_value=0  # Rellenar NaN con 0
        )
        past_covs.append(past_series)

        # Future covariates: calendario y características de tienda
        future_series = TimeSeries.from_dataframe(
            df_agrupado, 
            time_col="date", 
            value_cols=["holiday_flag", "type", "cluster"],
            fill_missing_dates=True,
            freq='D',
            fillna_value=0  # Rellenar NaN con 0
        )
        future_covs.append(future_series)

    return objetivo, past_covs, future_covs

def escalado_deep(objetivo, past_covs, future_covs):
    """Función para escalar las series temporales"""
    scaler_target = Scaler()
    scaler_past_covs = Scaler()
    scaler_future_covs = Scaler()

    # Escalar las series objetivo
    target_scaled = scaler_target.fit_transform(objetivo)

    # Escalar las covariables pasadas
    past_covs_scaled = scaler_past_covs.fit_transform(past_covs)

    # Escalar las covariables futuras
    future_covs_scaled = scaler_future_covs.fit_transform(future_covs)

    return target_scaled, past_covs_scaled, future_covs_scaled


def split_deep(target_scaled, past_covs_scaled, future_covs_scaled):
    """
    División especial para modelos deep learning (LSTM, GRU)
    Devuelve listas de series de entrenamiento y validación
    
    """
    split_date = pd.Timestamp("2016-01-01")

    train_target = []
    val_target = []
    train_past_covs = []
    val_past_covs = []
    train_future_covs = []
    val_future_covs = []

    for i in range(len(target_scaled)):
        # Dividir series objetivo
        train_t, val_t = target_scaled[i].split_before(split_date)
        train_target.append(train_t)
        val_target.append(val_t)
    
        # Dividir covariables pasadas
        train_pc, val_pc = past_covs_scaled[i].split_before(split_date)
        train_past_covs.append(train_pc)
        val_past_covs.append(val_pc)
    
        # Dividir covariables futuras
        train_fc, val_fc = future_covs_scaled[i].split_before(split_date)
        train_future_covs.append(train_fc)
        val_future_covs.append(val_fc)

    return train_target, val_target, train_past_covs, val_past_covs, train_future_covs, val_future_covs

def entrenar_validar_deep(df):
    """Función para entrenar y validar modelos de deep learning"""
    df_agrupado = agruparPorTiendaFamilia(df)
    objetivo, past_covs, future_covs = crear_series(df_agrupado)
    target_scaled, past_covs_scaled, future_covs_scaled = escalado_deep(objetivo, past_covs, future_covs)
    train_target, val_target, train_past_covs, val_past_covs, train_future_covs, val_future_covs = split_deep(target_scaled, past_covs_scaled, future_covs_scaled)

    return train_target, val_target, train_future_covs, val_future_covs #solo nos sirven 4 de estas variables

if __name__ == "__main__":
    df = merge_datasets()