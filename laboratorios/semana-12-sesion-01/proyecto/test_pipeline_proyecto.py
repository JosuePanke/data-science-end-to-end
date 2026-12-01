"""Pruebas de pipeline_proyecto.py. Se corren desde esta carpeta con:

    pytest -v
"""

import numpy as np
import pandas as pd

from pipeline_proyecto import (CATEGORICAS, NUMERICAS, OBJETIVO, YA_LISTAS,
                               agregar_features, construir_preparacion)


def franjas_de_prueba():
    """Tres franjas escritas a mano: una de hora pico en dia laboral, una de
    hora pico en fin de semana y una sin historia de la semana pasada."""
    return pd.DataFrame({
        "hora": [8, 8, 14],
        "salidas": [3, 1, 0],
        "llegadas": [1, 0, 2],
        "salidas_lag_15m": [2.0, 1.0, 0.0],
        "salidas_ultima_hora": [9.0, 2.0, 1.0],
        "llegadas_ultima_hora": [4.0, 1.0, 3.0],
        "salidas_mismo_momento_ayer": [4.0, 0.0, 1.0],
        "salidas_mismo_momento_semana_pasada": [6.0, 2.0, np.nan],
        "capacidad_actual": [23, 23, 35],
        "latitud": [19.43, 19.43, 19.41],
        "longitud": [-99.16, -99.16, -99.17],
        "es_fin_de_semana": [False, True, False],
        "es_feriado": [False, False, False],
        "es_hora_pico": [True, True, False],
        "es_dia_laboral": [True, False, True],
        "es_estacion_doble": [False, False, True],
        "periodo_del_dia": ["Manana", "Manana", "Mediodia"],
        "tamano": ["Mediana (20-34)", "Mediana (20-34)", "Grande (35+)"],
        OBJETIVO: [10.0, 3.0, 2.0],
    })


def test_objetivo_no_llega_al_modelo():
    assert OBJETIVO not in NUMERICAS + YA_LISTAS + CATEGORICAS
    assert not any(columna.startswith("y_") for columna in NUMERICAS + YA_LISTAS + CATEGORICAS)


def test_features_calculadas_a_mano():
    datos = agregar_features(franjas_de_prueba())
    assert list(datos["es_pico_laboral"]) == [1, 0, 0]
    assert datos["salidas_historicas"].iloc[0] == 5.0
    assert datos["salidas_historicas"].iloc[2] == 1.0


def test_acepta_categoria_que_no_vio():
    datos = agregar_features(franjas_de_prueba())
    preparacion = construir_preparacion()
    preparacion.fit(datos[NUMERICAS + YA_LISTAS + CATEGORICAS])
    nueva = datos.iloc[[0]].copy()
    nueva["tamano"] = "Gigante"
    transformada = preparacion.transform(nueva[NUMERICAS + YA_LISTAS + CATEGORICAS])
    assert transformada.shape[0] == 1
    assert not np.isnan(transformada.astype(float)).any()
