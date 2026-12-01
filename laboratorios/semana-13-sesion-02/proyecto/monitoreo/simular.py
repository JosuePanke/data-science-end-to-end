"""Simula la ultima semana de agosto: el lote manda al servicio una muestra
de 3000 franjas de prueba, cada una con lo que se sabe al cerrarla. Desde
la carpeta proyecto:

    python -m monitoreo.simular
"""

import os

import pandas as pd
from fastapi.testclient import TestClient

from modelado.pipeline_proyecto import FECHA_CORTE, RUTA_DATOS

RUTA_REGISTRO = "monitoreo/predicciones.jsonl"

if os.path.exists(RUTA_REGISTRO):
    os.remove(RUTA_REGISTRO)

from servicio import api

cliente = TestClient(api.app)
datos = pd.read_csv(RUTA_DATOS, dtype={"estacion_codigo": str})
franjas = datos[datos["fecha"] >= FECHA_CORTE].dropna(subset=["y_salidas_prox_60m"]).sample(3000, random_state=42)
campos = list(api.Franja.model_fields)
for franja in franjas[campos].to_dict("records"):
    peticion = {clave: valor for clave, valor in franja.items() if not pd.isna(valor)}
    cliente.post("/predecir", json=peticion)

for _ in range(3):
    cliente.post("/predecir", json={"hora": 8})

print(f"{len(franjas)} franjas simuladas, del {franjas['fecha'].min()} al {franjas['fecha'].max()}")
print("Metricas del sistema:", cliente.get("/metricas").json())
