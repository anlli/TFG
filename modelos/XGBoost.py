import xgboost
from xgboost import XGBRegressor, XGBClassifier

def crear_XGBoost_Hibrido():
    clf = XGBClassifier(
    n_estimators=500,
    objective="binary:logistic",
    eval_metric="logloss",
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
    )

    reg = XGBRegressor(
    n_estimators=1000,
    objective="reg:squarederror",
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
    )

    return clf, reg

def crear_XGBoost_simple():
    modelo = XGBRegressor(    
    n_estimators=1000,
    objective='reg:squarederror'
    )

    return modelo