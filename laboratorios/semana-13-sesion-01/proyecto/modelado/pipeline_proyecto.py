"""Preparacion de los datos de Ecobici, con la muestra de un mes (agosto 2026).

    python3 -m modelado.pipeline_proyecto
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RUTA_DATOS = "../../semana-08-sesion-02/plantilla-eda/datos/obt_muestra.csv"

OBJETIVO = "y_salidas_prox_60m"
NUMERICAS = [
    "hora", "salidas", "llegadas", "salidas_lag_15m", "salidas_ultima_hora",
    "llegadas_ultima_hora", "salidas_mismo_momento_ayer",
    "salidas_mismo_momento_semana_pasada", "salidas_historicas",
    "capacidad_actual", "latitud", "longitud",
]
YA_LISTAS = ["es_fin_de_semana", "es_feriado", "es_hora_pico", "es_pico_laboral", "es_estacion_doble"]
CATEGORICAS = ["periodo_del_dia", "tamano"]
FECHA_CORTE = "2026-08-25"


def agregar_features(datos):
    datos = datos.copy()
    datos["es_pico_laboral"] = (datos["es_hora_pico"].astype(bool) & datos["es_dia_laboral"].astype(bool)).astype(int)
    datos["salidas_historicas"] = datos[["salidas_mismo_momento_ayer", "salidas_mismo_momento_semana_pasada"]].mean(axis=1)
    return datos


def cargar_y_dividir(ruta=RUTA_DATOS):
    datos = agregar_features(pd.read_csv(ruta))
    datos = datos.dropna(subset=[OBJETIVO])
    X = datos[NUMERICAS + YA_LISTAS + CATEGORICAS]
    y = datos[OBJETIVO]
    es_entrenamiento = datos["fecha"] < FECHA_CORTE
    return X[es_entrenamiento], X[~es_entrenamiento], y[es_entrenamiento], y[~es_entrenamiento]


def construir_preparacion():
    return ColumnTransformer([
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), NUMERICAS),
        ("ya_listas", "passthrough", YA_LISTAS),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAS),
    ])


if __name__ == "__main__":
    X_ent, X_prueba, y_ent, y_prueba = cargar_y_dividir()
    preparacion = construir_preparacion()
    X_ent_listo = preparacion.fit_transform(X_ent)
    X_prueba_listo = preparacion.transform(X_prueba)
    print("Entrenamiento:", X_ent_listo.shape, "Prueba:", X_prueba_listo.shape)
