"""Ejercicio 3: los primeros modelos del proyecto de Ecobici, sobre la
muestra de la OBT (un mes: agosto de 2026).

Corre el script desde esta carpeta con:

    python3 modelos_proyecto.py

Predice las salidas de cada estacion en la proxima hora (y_salidas_prox_60m).
La division es por fecha y no al azar: el modelo tiene que predecir el
futuro, asi que entrena con los dias 1 al 24 y se prueba con los dias 25 al 31.
"""

import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

datos = pd.read_csv("../../semana-08-sesion-02/plantilla-eda/datos/obt_muestra.csv")

OBJETIVO = "y_salidas_prox_60m"
datos = datos.dropna(subset=[OBJETIVO]).copy()

# Las 2 features de la Semana 9, Sesion 1.
datos["es_pico_laboral"] = (datos["es_hora_pico"] & datos["es_dia_laboral"]).astype(int)
datos["salidas_historicas"] = datos[["salidas_mismo_momento_ayer", "salidas_mismo_momento_semana_pasada"]].mean(axis=1)

# Fuera quedan las otras columnas y_* (y_salidas_prox_30m es parte del
# objetivo), las llaves y las columnas de inventario, que estan vacias.
NUMERICAS = [
    "hora", "salidas", "llegadas", "salidas_lag_15m", "salidas_ultima_hora",
    "llegadas_ultima_hora", "salidas_mismo_momento_ayer",
    "salidas_mismo_momento_semana_pasada", "salidas_historicas",
    "capacidad_actual", "latitud", "longitud",
]
YA_LISTAS = ["es_fin_de_semana", "es_feriado", "es_hora_pico", "es_pico_laboral", "es_estacion_doble"]
CATEGORICAS = ["periodo_del_dia", "tamano"]

X = datos[NUMERICAS + YA_LISTAS + CATEGORICAS]
y = datos[OBJETIVO]

FECHA_CORTE = "2026-08-25"
es_entrenamiento = datos["fecha"] < FECHA_CORTE
X_ent, X_prueba = X[es_entrenamiento], X[~es_entrenamiento]
y_ent, y_prueba = y[es_entrenamiento], y[~es_entrenamiento]


def preparacion():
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


resultados = []


def evaluar(nombre, modelo):
    pipeline = Pipeline([("preparar", preparacion()), ("modelo", modelo)])
    inicio = time.perf_counter()
    pipeline.fit(X_ent, y_ent)
    segundos = time.perf_counter() - inicio
    mae_ent = mean_absolute_error(y_ent, pipeline.predict(X_ent))
    mae_prueba = mean_absolute_error(y_prueba, pipeline.predict(X_prueba))
    resultados.append({
        "modelo": nombre,
        "mae_entrenamiento": round(mae_ent, 4),
        "mae_prueba": round(mae_prueba, 4),
        "brecha": round(mae_prueba - mae_ent, 4),
        "segundos": round(segundos, 3),
    })
    print(f"{nombre:28s} entrenamiento {mae_ent:7.4f}   prueba {mae_prueba:7.4f}")
    return pipeline


def evaluar_regla(nombre, columna):
    """Como evaluar, pero para una regla del dominio que no se entrena: la
    prediccion es directamente el valor de una columna. Las filas sin
    historia (00:00 del 1 de agosto) se predicen como 0."""
    mae_ent = mean_absolute_error(y_ent, X_ent[columna].fillna(0))
    mae_prueba = mean_absolute_error(y_prueba, X_prueba[columna].fillna(0))
    resultados.append({
        "modelo": nombre,
        "mae_entrenamiento": round(mae_ent, 4),
        "mae_prueba": round(mae_prueba, 4),
        "brecha": round(mae_prueba - mae_ent, 4),
        "segundos": 0.0,
    })
    print(f"{nombre:28s} entrenamiento {mae_ent:7.4f}   prueba {mae_prueba:7.4f}")


def main():

    # Linea base: la proxima hora tendra las mismas salidas que la ultima hora.
    evaluar_regla("linea base ultima hora", "salidas_ultima_hora")

    # Modelo lineal, regularizado con Ridge.
    ridge = Ridge(alpha=10.0)
    evaluar("ridge", ridge)

    # Ensamblaje por boosting.
    boosting = GradientBoostingRegressor(random_state=42)
    evaluar("gradient boosting", boosting)

    tabla = pd.DataFrame(resultados)
    tabla.to_csv("resultados_proyecto.csv", index=False)
    print()
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
