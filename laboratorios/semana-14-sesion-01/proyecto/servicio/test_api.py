"""Pruebas del servicio. Se corren desde la carpeta proyecto con:

    pytest -v
"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import (CATEGORICAS, NUMERICAS, YA_LISTAS,
                                        agregar_features, construir_preparacion)
from servicio import api
from servicio.deriva import MonitorDeDeriva

REFERENCIA = {
    "salidas_ultima_hora": {"cortes": [2.0, 6.0], "proporciones": [0.5, 0.3, 0.2]},
    "periodo_del_dia": {"categorias": ["Manana", "Noche"], "proporciones": [0.5, 0.5]},
}

FRANJA = {
    "estacion_codigo": "536",
    "fecha": "2026-08-25",
    "franja_key": 32,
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


@pytest.fixture
def cliente(tmp_path):
    api.modelo = modelo_de_prueba()
    api.version_servida = "7"
    api.RUTA_REGISTRO = str(tmp_path / "predicciones.jsonl")
    api.metricas = api.Metricas()
    api.monitor = MonitorDeDeriva(REFERENCIA, ventana=4, umbral=0.05)
    return TestClient(api.app, raise_server_exceptions=False)


def test_salud(cliente):
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "modelo_cargado": True, "version_modelo": "7"}


def test_prediccion_dice_que_version_la_calculo(cliente):
    respuesta = cliente.post("/predecir", json=FRANJA)
    assert respuesta.status_code == 200
    assert respuesta.json()["salidas_estimadas"] == 5.0
    assert respuesta.json()["version_modelo"] == "7"


def test_franja_sin_hora_se_rechaza(cliente):
    franja = FRANJA.copy()
    franja.pop("hora")
    respuesta = cliente.post("/predecir", json=franja)
    assert respuesta.status_code == 422


def test_cada_prediccion_queda_registrada(cliente):
    respuesta = cliente.post("/predecir", json=FRANJA).json()
    with open(api.RUTA_REGISTRO) as archivo:
        lineas = [json.loads(linea) for linea in archivo]
    assert len(lineas) == 1
    assert lineas[0]["id_prediccion"] == respuesta["id_prediccion"]
    assert lineas[0]["salidas_estimadas"] == 5.0
    assert lineas[0]["version_modelo"] == "7"
    assert lineas[0]["estacion_codigo"] == "536"


def test_metricas_separan_errores_de_validacion_y_de_servidor(cliente):
    cliente.post("/predecir", json=FRANJA)
    cliente.post("/predecir", json={"hora": 8})
    api.modelo = None
    cliente.post("/predecir", json=FRANJA)
    resumen = cliente.get("/metricas").json()
    assert resumen["peticiones"] == 3
    assert resumen["errores_validacion"] == 1
    assert resumen["errores_servidor"] == 1
    assert resumen["latencia_p95_ms"] > 0


def test_alerta_de_deriva_con_ventana_alejada(cliente):
    for _ in range(4):
        cliente.post("/predecir", json=FRANJA)
    estado = cliente.get("/deriva").json()
    assert estado["franjas_en_ventana"] == 4
    assert estado["psi"]["salidas_ultima_hora"] > 0.05
    assert estado["alerta"] is True
