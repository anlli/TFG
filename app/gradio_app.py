import gradio as gr
import pandas as pd
import sys
import os
import glob

# Agregar el directorio raíz al path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#funcionar lo que es funcionar no funciona bien, tengo que repasarlo.
from src.predicciones.predicciones_RL import generar_predicciones_RL
from src.predicciones.predicciones_RF import generar_predicciones_RF
from src.predicciones.predicciones_XGBoost_simple import generar_predicciones_XGBoost_simple
from src.predicciones.predicciones_XGBoost_hibrido import generar_predicciones_XGBoost_hibrido
from src.interpretabilidad.LIME.lime_RF import lime_RF
from src.interpretabilidad.LIME.lime_RL import lime_RL
from src.interpretabilidad.LIME.lime_XGBoost_simple import lime_XGBoost_Simple
from src.interpretabilidad.LIME.lime_XGBoost_hibrido import lime_XGBoost_Hibrido
from src.interpretabilidad.SHAP.shap_RF import shap_RF
from src.interpretabilidad.SHAP.shap_RL import shap_RL
from src.interpretabilidad.SHAP.shap_XGBoost_simple import shap_XGBoost_simple
from src.interpretabilidad.SHAP.shap_XGBoost_hibrido import shap_XGBoost_Hibrido


# Mapeo de nombres de modelos a carpetas LIME
modelo_to_lime_folder = {
    "Random Forest": "RF",
    "Regresión Lineal": "RL", 
    "XGBoost Individual": "XGBoost_simple",
    "XGBoost Híbrido": "XGBoost_hibrido"
}

# Función para obtener archivos HTML de LIME
def obtener_archivos_lime(nombre_modelo):
    """Retorna lista de archivos HTML de LIME para el modelo dado"""
    carpeta = modelo_to_lime_folder.get(nombre_modelo)
    if not carpeta:
        return []
    
    lime_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                           "resultados", "lime", carpeta)
    
    if not os.path.exists(lime_dir):
        return []
    
    # Buscar todos los archivos HTML
    html_files = glob.glob(os.path.join(lime_dir, "*.html"))
    # Ordenar para tener un orden consistente
    html_files.sort()
    return html_files

# Función para abrir archivo HTML en nueva pestaña
def abrir_html_lime(ruta_archivo):
    """Abre un archivo HTML de LIME en una nueva pestaña del navegador"""
    try:
        if not ruta_archivo or not os.path.exists(ruta_archivo):
            return None
        
        # Convertir a URL local para abrir en el navegador
        import urllib.parse
        file_url = 'file:///' + urllib.parse.quote(ruta_archivo.replace('\\', '/'))
        return file_url
    except Exception as e:
        print(f"Error al abrir archivo HTML: {str(e)}")
        return None

# Funciones para abrir archivos LIME específicos
def abrir_lime_0(nombre_modelo):
    """Abre el primer archivo LIME en nueva pestaña"""
    archivos = obtener_archivos_lime(nombre_modelo)
    if len(archivos) > 0:
        import webbrowser
        webbrowser.open('file:///' + archivos[0].replace('\\', '/'))
        return f"Abriendo: {os.path.basename(archivos[0])}"
    return "No hay archivos LIME disponibles"

def abrir_lime_1(nombre_modelo):
    """Abre el segundo archivo LIME en nueva pestaña"""
    archivos = obtener_archivos_lime(nombre_modelo)
    if len(archivos) > 1:
        import webbrowser
        webbrowser.open('file:///' + archivos[1].replace('\\', '/'))
        return f"Abriendo: {os.path.basename(archivos[1])}"
    return "Archivo no disponible"

def abrir_lime_2(nombre_modelo):
    """Abre el tercer archivo LIME en nueva pestaña"""
    archivos = obtener_archivos_lime(nombre_modelo)
    if len(archivos) > 2:
        import webbrowser
        webbrowser.open('file:///' + archivos[2].replace('\\', '/'))
        return f"Abriendo: {os.path.basename(archivos[2])}"
    return "Archivo no disponible"

def abrir_lime_3(nombre_modelo):
    """Abre el cuarto archivo LIME en nueva pestaña"""
    archivos = obtener_archivos_lime(nombre_modelo)
    if len(archivos) > 3:
        import webbrowser
        webbrowser.open('file:///' + archivos[3].replace('\\', '/'))
        return f"Abriendo: {os.path.basename(archivos[3])}"
    return "Archivo no disponible"

def abrir_lime_4(nombre_modelo):
    """Abre el quinto archivo LIME en nueva pestaña"""
    archivos = obtener_archivos_lime(nombre_modelo)
    if len(archivos) > 4:
        import webbrowser
        webbrowser.open('file:///' + archivos[4].replace('\\', '/'))
        return f"Abriendo: {os.path.basename(archivos[4])}"
    return "Archivo no disponible"

def abrir_lime_5(nombre_modelo):
    """Abre el sexto archivo LIME en nueva pestaña"""
    archivos = obtener_archivos_lime(nombre_modelo)
    if len(archivos) > 5:
        import webbrowser
        webbrowser.open('file:///' + archivos[5].replace('\\', '/'))
        return f"Abriendo: {os.path.basename(archivos[5])}"
    return "Archivo no disponible"

# Función para actualizar botones LIME según el modelo
def actualizar_botones_lime(nombre_modelo):
    """Actualiza la visibilidad y labels de los botones LIME"""
    archivos = obtener_archivos_lime(nombre_modelo)
    
    updates = []
    for i in range(6):  # Máximo 6 botones
        if i < len(archivos):
            filename = os.path.basename(archivos[i])
            # Hacer visible y actualizar label
            updates.append(gr.update(visible=True, value=f"Ver {filename}"))
        else:
            # Ocultar botón
            updates.append(gr.update(visible=False))
    
    return updates

# Diccionario de funciones
predicciones_funcs = {
    "Random Forest": generar_predicciones_RF,
    "Regresión Lineal": generar_predicciones_RL,
    "XGBoost Individual": generar_predicciones_XGBoost_simple,
    "XGBoost Híbrido": generar_predicciones_XGBoost_hibrido
}

shap_funcs = {
    "Random Forest": shap_RF,
    "Regresión Lineal": shap_RL,
    "XGBoost Individual": shap_XGBoost_simple,
    "XGBoost Híbrido": shap_XGBoost_Hibrido
}

lime_funcs = {
    "Random Forest": lime_RF,
    "Regresión Lineal": lime_RL,
    "XGBoost Individual": lime_XGBoost_Simple,
    "XGBoost Híbrido": lime_XGBoost_Hibrido
}

# === Función principal ===
def ejecutar_pipeline(nombre_modelo):
    try:
        # Predicciones
        y_pred = predicciones_funcs[nombre_modelo]()

        # SHAP - puede retornar una o dos rutas
        shap_result = shap_funcs[nombre_modelo]()
        if isinstance(shap_result, tuple) and len(shap_result) == 2:
            # Para Random Forest que retorna clasificación y regresión
            shap_path_1, shap_path_2 = shap_result
        else:
            # Para un solo path
            shap_path_1 = shap_result
            shap_path_2 = None

        # LIME - generar archivos (sin mostrar HTML en la interfaz)
        if nombre_modelo in lime_funcs:
            lime_funcs[nombre_modelo]()

        # Actualizar botones LIME
        botones_updates = actualizar_botones_lime(nombre_modelo)

        return (
            pd.DataFrame({"Predicciones": y_pred}), 
            shap_path_1,  # Primera imagen SHAP
            shap_path_2,  # Segunda imagen SHAP (o None)
            *botones_updates  # Updates para los 6 botones
        )
    
    except Exception as e:
        error_msg = f"Error: {str(e)}"
        # En caso de error, ocultar todos los botones
        botones_error = [gr.update(visible=False) for _ in range(6)]
        return (
            pd.DataFrame({"Error": [error_msg]}),
            None,
            None, 
            *botones_error
        )

# === Interfaz ===
with gr.Blocks() as demo:
    gr.Markdown("# Predicción de Ventas con Interpretabilidad")

    modelo_selector = gr.Dropdown(
        choices=list(predicciones_funcs.keys()),
        label="Selecciona un modelo",
        value="Random Forest"
    )

    boton = gr.Button("Predecir")

    # Outputs
    salida_pred = gr.Dataframe(label="Predicciones")
    
    # SHAP outputs - múltiples imágenes
    with gr.Row():
        with gr.Column():
            salida_shap_1 = gr.Image(label="SHAP - Imagen Principal")
        with gr.Column():
            salida_shap_2 = gr.Image(label="SHAP - Imagen Secundaria", visible=True)
    
    # Sección de archivos LIME adicionales
    gr.Markdown("## Archivos LIME Adicionales")
    gr.Markdown("Haz clic en los botones para abrir las explicaciones LIME individuales en nuevas pestañas:")
    
    # Crear botones para archivos LIME (inicialmente ocultos)
    with gr.Row():
        with gr.Column():
            boton_lime_0 = gr.Button("Archivo LIME 0", visible=False)
            boton_lime_1 = gr.Button("Archivo LIME 1", visible=False)
            boton_lime_2 = gr.Button("Archivo LIME 2", visible=False)
        with gr.Column():
            boton_lime_3 = gr.Button("Archivo LIME 3", visible=False)
            boton_lime_4 = gr.Button("Archivo LIME 4", visible=False)
            boton_lime_5 = gr.Button("Archivo LIME 5", visible=False)
    
    botones_lime = [boton_lime_0, boton_lime_1, boton_lime_2, boton_lime_3, boton_lime_4, boton_lime_5]

    # Configurar el botón principal
    boton.click(
        fn=ejecutar_pipeline,
        inputs=[modelo_selector],
        outputs=[salida_pred, salida_shap_1, salida_shap_2, *botones_lime]
    )
    
    # Configurar eventos para cada botón LIME
    boton_lime_0.click(fn=abrir_lime_0, inputs=[modelo_selector])
    boton_lime_1.click(fn=abrir_lime_1, inputs=[modelo_selector])
    boton_lime_2.click(fn=abrir_lime_2, inputs=[modelo_selector])
    boton_lime_3.click(fn=abrir_lime_3, inputs=[modelo_selector])
    boton_lime_4.click(fn=abrir_lime_4, inputs=[modelo_selector])
    boton_lime_5.click(fn=abrir_lime_5, inputs=[modelo_selector])

if __name__ == "__main__":
    try:
        # Try to launch with share=True first
        demo.launch(share=True)
    except Exception as e:
        print(f"Could not create share link: {e}")
        print("Launching locally only...")
        # Fallback to local launch
        demo.launch(share=False)
