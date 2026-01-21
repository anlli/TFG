from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

def crear_RandomForest():
    modelo_clasificacion = RandomForestClassifier(
    n_estimators=100,     # mismo número de árboles
    max_depth=None,       # sin limitar profundidad
    n_jobs=-1,            # usar todos los núcleos disponibles
    random_state=42       # para reproducibilidad
    )

    modelo_regresion = RandomForestRegressor(
    n_estimators=100,     # menos árboles
    max_depth=None,        # reduce la profundidad
    #max_samples=0.2,     # usa 20% del dataset por árbol (aún cubre todo en conjunto)
    n_jobs=-1,           # usa los 2 núcleos que da Kaggle
    random_state=42      # Semilla para trackearlo
    )
    return modelo_clasificacion, modelo_regresion