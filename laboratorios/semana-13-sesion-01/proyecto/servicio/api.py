"""Servicio de prediccion de las salidas de una estacion de Ecobici en la
proxima hora. Desde la carpeta proyecto:

    uvicorn servicio.api:app --port 8000
"""

import os

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from modelado.pipeline_proyecto import CATEGORICAS, NUMERICAS, YA_LISTAS, agregar_features

RUTA_MODELO = os.environ.get("RUTA_MODELO", "servicio/modelo.joblib")
RUTA_VERSION = os.environ.get("RUTA_VERSION", "servicio/modelo_version.txt")

modelo = None
version_servida = None
if os.path.exists(RUTA_MODELO):
    modelo = joblib.load(RUTA_MODELO)
if os.path.exists(RUTA_VERSION):
    with open(RUTA_VERSION) as archivo:
        version_servida = archivo.read().strip()

app = FastAPI(title="Salidas de Ecobici en la proxima hora")


class Franja(BaseModel):
    """Lo que se sabe de una estacion al cerrar una franja de 15 minutos."""
    hora: int
    salidas: int
    llegadas: int
    salidas_lag_15m: float | None = None
    salidas_ultima_hora: float | None = None
    llegadas_ultima_hora: float | None = None
    salidas_mismo_momento_ayer: float | None = None
    salidas_mismo_momento_semana_pasada: float | None = None
    capacidad_actual: int
    latitud: float
    longitud: float
    es_fin_de_semana: bool
    es_feriado: bool
    es_hora_pico: bool
    es_dia_laboral: bool
    es_estacion_doble: bool
    periodo_del_dia: str
    tamano: str


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo_cargado": modelo is not None, "version_modelo": version_servida}


@app.post("/predecir")
def predecir(franja: Franja):
    datos = agregar_features(pd.DataFrame([franja.model_dump()]))
    salidas = modelo.predict(datos[NUMERICAS + YA_LISTAS + CATEGORICAS])[0]
    return {"salidas_estimadas": round(float(salidas), 2), "version_modelo": version_servida}
