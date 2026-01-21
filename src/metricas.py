from sklearn.metrics import mean_squared_log_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_log_error

def evaluar_modelo(y_real, y_pred):
    
    #RMSLE
    #Sin una máquina virtual no puedo usar esta función porque no tengo la versión suficiente
    #Se va porque hay 0 y es sensible a los valores 0
    rmsle = root_mean_squared_log_error(y_real, y_pred)
    print(f"El error (RMSLE) en validación es: {rmsle}")

    #MAE
    mae = mean_absolute_error(y_real, y_pred)
    print(f"El error (MAE) en validación es: {mae}")

    mask = y_real == 0
    mae_igual0 = mean_absolute_error(y_real[mask], y_pred[mask])
    print(f"MAE en ventas reales (=0): {mae_igual0:.2f}")

    mask = y_real > 0
    mae_mas0 = mean_absolute_error(y_real[mask], y_pred[mask])
    print(f"MAE en ventas reales (>0): {mae_mas0:.2f}")

    #MAPE
    mape = mean_absolute_percentage_error(y_real, y_pred)
    print(f"El error (MAPE) en validación es: {mape}")

    #MSE
    #Explota por definición si en y_val hay un 0, o valores cercanos al 0, porque no se puede dividir por 0.
    mse = mean_squared_error(y_real, y_pred)
    print(f"El error (MSE) en validación es: {mse}")

    #MSLE
    #Se va porque hay 0 y es sensible a los valores 0
    msle = mean_squared_log_error(y_real, y_pred)
    print(f"El error (MSLE) en validación es: {msle}")

    return {"RMSLE": rmsle, "MAE": mae, "MAE (=0)": mae_igual0, "MAE (>0)": mae_mas0, "MAPE": mape, "MSE": mse,  "MSLE": msle}
