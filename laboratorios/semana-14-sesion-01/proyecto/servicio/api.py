"""Servicio de prediccion de las salidas de una estacion de Ecobici en la
proxima hora, instrumentado. Desde la carpeta proyecto:

    uvicorn servicio.api:app --port 8000
"""

import json
import os
import time
import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel

from modelado.pipeline_proyecto import CATEGORICAS, NUMERICAS, YA_LISTAS, agregar_features
from servicio.deriva import MonitorDeDeriva

RUTA_MODELO = os.environ.get("RUTA_MODELO", "servicio/modelo.joblib")
RUTA_VERSION = os.environ.get("RUTA_VERSION", "servicio/modelo_version.txt")
RUTA_REGISTRO = os.environ.get("RUTA_REGISTRO", "monitoreo/predicciones.jsonl")
RUTA_REFERENCIA = os.environ.get("RUTA_REFERENCIA", "servicio/referencia_deriva.json")

modelo = None
version_servida = None
if os.path.exists(RUTA_MODELO):
    modelo = joblib.load(RUTA_MODELO)
if os.path.exists(RUTA_VERSION):
    with open(RUTA_VERSION) as archivo:
        version_servida = archivo.read().strip()

monitor = None
if os.path.exists(RUTA_REFERENCIA):
    with open(RUTA_REFERENCIA) as archivo:
        monitor = MonitorDeDeriva(json.load(archivo))


class Metricas:
    """Una latencia y un codigo por cada peticion a /predecir."""

    def __init__(self):
        self.latencias_ms = []
        self.codigos = []

    def registrar(self, latencia_ms, codigo):
        self.latencias_ms.append(latencia_ms)
        self.codigos.append(codigo)

    def resumen(self):
        p50 = p95 = None
        if self.latencias_ms:
            p50 = round(float(np.percentile(self.latencias_ms, 50)), 2)
            p95 = round(float(np.percentile(self.latencias_ms, 95)), 2)
        return {
            "peticiones": len(self.codigos),
            "errores_validacion": sum(codigo == 422 for codigo in self.codigos),
            "errores_servidor": sum(codigo >= 500 for codigo in self.codigos),
            "latencia_p50_ms": p50,
            "latencia_p95_ms": p95,
        }


metricas = Metricas()
app = FastAPI(title="Salidas de Ecobici en la proxima hora")


@app.middleware("http")
async def medir(request: Request, call_next):
    if request.url.path != "/predecir":
        return await call_next(request)
    inicio = time.perf_counter()
    try:
        respuesta = await call_next(request)
        codigo = respuesta.status_code
    except Exception:
        codigo = 500
        raise
    finally:
        metricas.registrar((time.perf_counter() - inicio) * 1000, codigo)
    return respuesta


class Franja(BaseModel):
    """Lo que se sabe de una estacion al cerrar una franja de 15 minutos."""
    estacion_codigo: str
    fecha: str
    franja_key: int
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


@app.get("/metricas")
def ver_metricas():
    return metricas.resumen()


@app.get("/deriva")
def ver_deriva():
    return monitor.estado()


@app.post("/predecir")
def predecir(franja: Franja):
    datos = agregar_features(pd.DataFrame([franja.model_dump()]))
    salidas = round(float(modelo.predict(datos[NUMERICAS + YA_LISTAS + CATEGORICAS])[0]), 2)
    id_prediccion = uuid.uuid4().hex
    monitor.registrar(franja.model_dump())
    with open(RUTA_REGISTRO, "a") as archivo:
        archivo.write(json.dumps({
            "id_prediccion": id_prediccion,
            "momento": datetime.now().isoformat(),
            "version_modelo": version_servida,
            **franja.model_dump(mode="json"),
            "salidas_estimadas": salidas,
        }) + "\n")
    return {"id_prediccion": id_prediccion, "salidas_estimadas": salidas, "version_modelo": version_servida}
