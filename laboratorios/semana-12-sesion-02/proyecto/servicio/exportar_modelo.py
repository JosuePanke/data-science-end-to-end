"""Exporta el modelo final de la Semana 11 desde MLflow a servicio/modelo.joblib.

    python -m servicio.exportar_modelo
"""

import joblib
import mlflow

RUN_ID = "01b80c2c21f64e57b45f72ae798cc7d3"
RUTA_MODELO = "servicio/modelo.joblib"

modelo = mlflow.sklearn.load_model(f"runs:/{RUN_ID}/modelo")
joblib.dump(modelo, RUTA_MODELO)
print(f"Modelo de la corrida {RUN_ID} guardado en {RUTA_MODELO}")
