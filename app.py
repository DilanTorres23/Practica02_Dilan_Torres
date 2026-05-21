from flask import Flask, request, jsonify
import mlflow
import mlflow.sklearn
import pandas as pd

# 1. Configuración de la conexión a tu servidor MLflow
mlflow.set_tracking_uri("http://127.0.0.1:9090")

# Nombre y versión del modelo según tu enlace: MLflow_model/versions/1
nombre_modelo = "MLflow_model"
version_modelo = 1
model_uri = f"models:/{nombre_modelo}/{version_modelo}"

try:
    # Carga el modelo directamente desde el registro de MLflow
    model = mlflow.sklearn.load_model(model_uri)
    print(f"Modelo '{nombre_modelo}' versión {version_modelo} cargado correctamente.")
except Exception as e:
    print(f"Error al cargar el modelo desde MLflow: {e}")
    model = None

app = Flask(__name__)

# Lista de columnas exactas que el modelo espera (según el entrenamiento con get_dummies)
COLUMNAS_ENTRENAMIENTO = [
    'edad', 'promedio', 'asistencias', 'carrera_Computacion', 
    'carrera_Derecho', 'carrera_Economia', 'carrera_Industrial', 
    'carrera_Medicina', 'modalidad_Presencial', 'modalidad_Virtual', 'beca_Si'
]

@app.route("/", methods=["GET"])
def home():
    return "API de Predicción conectada a MLflow (Puerto 9090). Usa la ruta /predecir."

@app.route("/predecir", methods=["POST"])
def predecir():
    if model is None:
        return jsonify({"error": "El modelo no está cargado. Verifica el servidor MLflow."}), 500

    datos = request.get_json()
    if not datos:
        return jsonify({"error": "No se enviaron datos en el cuerpo de la solicitud"}), 400

    try:
        # Convertimos el JSON recibido en un DataFrame
        df_entrada = pd.DataFrame([datos])
        
        # Aseguramos que todas las columnas necesarias existan
        # Si falta alguna carrera o modalidad en el JSON, se rellena con 0 (Falso)
        for col in COLUMNAS_ENTRENAMIENTO:
            if col not in df_entrada.columns:
                df_entrada[col] = 0
        
        # Reordenamos las columnas para que tengan el mismo orden que cuando se entrenó
        df_entrada = df_entrada[COLUMNAS_ENTRENAMIENTO]

        # Realizamos la predicción
        pred = model.predict(df_entrada)[0]
        resultado = "Aprobado" if pred == 1 else "Reprobado"

        return jsonify({
            "status": "exitoso",
            "prediccion": resultado,
            "valor_binario": int(pred)
        })

    except Exception as e:
        return jsonify({"error": f"Error al procesar la predicción: {str(e)}"}), 500

if __name__ == "__main__":
    # Ejecutamos Flask en el puerto 5050 para evitar conflicto con el 9090 de MLflow
    app.run(debug=True, port=5050)