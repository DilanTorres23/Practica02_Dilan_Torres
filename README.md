# Práctica 02 - MLflow y Flask

Este proyecto corresponde a la actividad de la clase 06.

Se generó un dataset de estudiantes, se entrenó un modelo de Machine Learning usando Random Forest, se registraron los experimentos en MLflow y luego se consumió el modelo mediante una API con Flask.

## Archivos principales

- `crear_dataset.py`: genera el dataset.
- `entrenamiento.ipynb`: contiene el entrenamiento del modelo y el registro en MLflow.
- `app.py`: permite consumir el modelo con Flask.
- `requirements.txt`: contiene las librerías necesarias.
- `data/estudiantes.csv`: dataset generado.
- `models/modelo.pkl`: modelo entrenado.

## Instalación

Crear entorno virtual:

```powershell
python -m venv envMlflow

Ejecutar MLflow
mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 9090

Abrir en el navegador:

http://127.0.0.1:9090
Entrenar modelo

Ejecutar el notebook:

entrenamiento.ipynb
Ejecutar Flask
python app.py

El servicio se ejecuta en:

http://127.0.0.1:5000
Probar predicción

Endpoint:

POST http://127.0.0.1:5000/predict

Ejemplo de JSON:

{
    "edad": 22,
    "promedio": 8.5,
    "asistencias": 90,
    "carrera_Derecho": 0,
    "carrera_Economia": 0,
    "carrera_Industrial": 0,
    "carrera_Medicina": 1,
    "carrera_Arquitectura": 0,
    "modalidad_Presencial": 1,
    "modalidad_Virtual": 0,
    "beca_Si": 1
}

Respuesta esperada:

{
    "prediction": 1
}
Autor

Dilan Torres