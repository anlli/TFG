import os

# raíz del proyecto (TFG/)
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

# rutas de datos
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "Favoria")
MERGED_DIR = os.path.join(DATA_DIR, "Merged")

# archivos raw
TRAIN_RAW = os.path.join(RAW_DIR, "train.csv")
STORES_RAW = os.path.join(RAW_DIR, "stores.csv")
OIL_RAW = os.path.join(RAW_DIR, "oil.csv")
HOLIDAYS_RAW = os.path.join(RAW_DIR, "holidays_events.csv")
TRANSACTIONS_RAW = os.path.join(RAW_DIR, "transactions.csv")

# archivos mergeados
TRAIN_MERGED = os.path.join(MERGED_DIR, "train_merged.csv")
