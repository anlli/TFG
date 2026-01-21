import statsmodels.api as sm

def crear_RegresorLineal(X_train, y_train):
    X_train = sm.add_constant(X_train, prepend=True)
    modelo = sm.OLS(endog=y_train, exog=X_train)
    
    return modelo