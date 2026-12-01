"""Pruebas del servicio. Se corren desde la carpeta proyecto con:

    pytest -v
"""

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import (CATEGORICAS, NUMERICAS, YA_LISTAS,
                                        agregar_features, construir_preparacion)
from servicio import api

FRANJA = {
    "hora": 8,
    "salidas": 3,
    "llegadas": 1,
    "salidas_lag_15m": 2,
    "salidas_ultima_hora": 9,
    "llegadas_ultima_hora": 4,
    "salidas_mismo_momento_ayer": 4,
    "salidas_mismo_momento_semana_pasada": 6,
    "capacidad_actual": 23,
    "latitud": 19.43,
    "longitud": -99.16,
    "es_fin_de_semana": False,
    "es_feriado": False,
    "es_hora_pico": True,
    "es_dia_laboral": True,
    "es_estacion_doble": False,
    "periodo_del_dia": "Manana",
    "tamano": "Mediana (20-34)",
}


def modelo_de_prueba():
    """La preparacion real con un modelo que siempre estima 5 salidas."""
    datos = agregar_features(pd.DataFrame([FRANJA, FRANJA]))
    modelo = Pipeline([("preparar", construir_preparacion()), ("modelo", DummyRegressor(strategy="mean"))])
    modelo.fit(datos[NUMERICAS + YA_LISTAS + CATEGORICAS], [5.0, 5.0])
    return modelo


api.modelo = modelo_de_prueba()
api.version_servida = "7"
cliente = TestClient(api.app)


def test_salud():
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "modelo_cargado": True, "version_modelo": "7"}


def test_predecir_devuelve_salidas():
    respuesta = cliente.post("/predecir", json=FRANJA)
    assert respuesta.status_code == 200
    assert respuesta.json()["salidas_estimadas"] == 5.0


def test_prediccion_dice_que_version_la_calculo():
    respuesta = cliente.post("/predecir", json=FRANJA)
    assert respuesta.status_code == 200
    assert respuesta.json() == {"salidas_estimadas": 5.0, "version_modelo": "7"}


def test_franja_sin_hora_se_rechaza():
    franja = FRANJA.copy()
    franja.pop("hora")
    respuesta = cliente.post("/predecir", json=franja)
    assert respuesta.status_code == 422
