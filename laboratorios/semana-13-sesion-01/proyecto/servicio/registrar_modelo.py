"""Entrena el modelo final de Ecobici y lo registra como una version nueva
de "ecobici-salidas". Desde la carpeta proyecto:

    python -m servicio.registrar_modelo 64
"""

import logging
import sys

import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import FECHA_CORTE, cargar_y_dividir, construir_preparacion

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "ecobici-salidas"

neuronas = int(sys.argv[1])
X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = cargar_y_dividir()

mlflow.set_experiment("ecobici-salidas-registro")
with mlflow.start_run(run_name=f"red-{neuronas}"):
    modelo = Pipeline([
        ("preparar", construir_preparacion()),
        ("modelo", MLPRegressor(hidden_layer_sizes=(neuronas,), max_iter=1000, random_state=42)),
    ])
    modelo.fit(X_entrenamiento, y_entrenamiento)
    mae = mean_absolute_error(y_prueba, modelo.predict(X_prueba))
    mlflow.log_params({"neuronas": neuronas, "fecha_corte": FECHA_CORTE})
    mlflow.log_metric("mae", mae)
    version = mlflow.sklearn.log_model(modelo, "modelo", registered_model_name=NOMBRE).registered_model_version

print(f"Version {version} de {NOMBRE}: red de {neuronas} neuronas, MAE {mae:.4f}")
