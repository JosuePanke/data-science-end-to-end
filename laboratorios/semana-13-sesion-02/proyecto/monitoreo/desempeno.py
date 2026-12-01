"""El desempeno del modelo en produccion: une cada prediccion guardada con
las salidas que de verdad hubo en la hora siguiente, y calcula el error por
dia y por version. Desde la carpeta proyecto:

    python -m monitoreo.desempeno
"""

import os
import sys

import pandas as pd

from modelado.pipeline_proyecto import OBJETIVO, RUTA_DATOS

MAE_REFERENCIA = 1.61
RUTA_REGISTRO = "monitoreo/predicciones.jsonl"

if not os.path.exists(RUTA_REGISTRO):
    sys.exit("No hay monitoreo/predicciones.jsonl: el servicio no esta guardando sus predicciones.")

predicciones = pd.read_json(RUTA_REGISTRO, lines=True, dtype={"estacion_codigo": str, "version_modelo": str})
verdad = pd.read_csv(RUTA_DATOS, dtype={"estacion_codigo": str}, usecols=["estacion_codigo", "fecha", "franja_key", OBJETIVO])

unidos = pd.merge(predicciones, verdad, on=["estacion_codigo", "fecha", "franja_key"])
unidos["error"] = (unidos[OBJETIVO] - unidos["salidas_estimadas"]).abs()

por_dia = unidos.groupby(["version_modelo", "fecha"]).agg(
    franjas=("error", "size"),
    salidas_estimadas=("salidas_estimadas", "mean"),
    mae=("error", "mean"),
)
por_dia["veces_la_referencia"] = (por_dia["mae"] / MAE_REFERENCIA).round(2)
print(f"{len(unidos)} de {len(predicciones)} predicciones unidas con la verdad")
print(por_dia.round(4).to_string())
