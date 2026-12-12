"""Exporta la version de "ecobici-salidas" con el alias "produccion" a
servicio/modelo.joblib, y su numero a servicio/modelo_version.txt.

    python -m servicio.exportar_modelo
"""

import joblib
import mlflow.sklearn
from mlflow import MlflowClient

NOMBRE = "ecobici-salidas"
ALIAS = "produccion"
RUTA_MODELO = "servicio/modelo.joblib"
RUTA_VERSION = "servicio/modelo_version.txt"

version = MlflowClient().get_model_version_by_alias(NOMBRE, ALIAS).version
modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}/{version}")
joblib.dump(modelo, RUTA_MODELO)
with open(RUTA_VERSION, "w") as archivo:
    archivo.write(version)
print(f"Version {version} de {NOMBRE} guardada en {RUTA_MODELO}")
