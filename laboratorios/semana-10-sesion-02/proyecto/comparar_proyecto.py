import os
import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

datos = pd.read_csv("../../semana-08-sesion-02/plantilla-eda/datos/obt_muestra.csv")

OBJETIVO = "y_salidas_prox_60m"
datos = datos.dropna(subset=[OBJETIVO]).copy()

datos["es_pico_laboral"] = (datos["es_hora_pico"] & datos["es_dia_laboral"]).astype(int)
datos["salidas_historicas"] = datos[["salidas_mismo_momento_ayer", "salidas_mismo_momento_semana_pasada"]].mean(axis=1)

NUMERICAS = [
    "hora", "salidas", "llegadas", "salidas_lag_15m", "salidas_ultima_hora",
    "llegadas_ultima_hora", "salidas_mismo_momento_ayer",
    "salidas_mismo_momento_semana_pasada", "salidas_historicas",
    "capacidad_actual", "latitud", "longitud",
]
YA_LISTAS = ["es_fin_de_semana", "es_feriado", "es_hora_pico", "es_pico_laboral", "es_estacion_doble"]
CATEGORICAS = ["periodo_del_dia", "tamano"]
LEGIBLES = ["nombre_dia", "hora", "salidas", "salidas_ultima_hora", "salidas_mismo_momento_ayer", "salidas_mismo_momento_semana_pasada", "capacidad_actual"]

X = datos[NUMERICAS + YA_LISTAS + CATEGORICAS + ["nombre_dia"]]
y = datos[OBJETIVO]

FECHA_CORTE = "2026-08-25"
es_entrenamiento = datos["fecha"] < FECHA_CORTE
X_ent, X_prueba = X[es_entrenamiento], X[~es_entrenamiento]
y_ent, y_prueba = y[es_entrenamiento], y[~es_entrenamiento]

muestra = X_prueba.sample(10, random_state=7)
y_muestra = y_prueba.loc[muestra.index]
ejemplos = X_ent.sample(30, random_state=7)
y_ejemplos = y_ent.loc[ejemplos.index]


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
    mae_prueba = mean_absolute_error(y_prueba, pipeline.predict(X_prueba))
    resultados.append({
        "modelo": nombre,
        "mae_prueba": round(mae_prueba, 4),
        "mae_muestra_10": round(mean_absolute_error(y_muestra, pipeline.predict(muestra)), 4),
        "segundos": round(segundos, 3),
    })
    print(f"{nombre:20s} prueba {mae_prueba:7.4f}   {segundos:6.2f} s")
    return pipeline


def escribir_prompt():
    filas_ejemplo = ejemplos[LEGIBLES].copy()
    filas_ejemplo["salidas_proxima_hora"] = y_ejemplos.values
    texto = (
        "Estimas cuantas bicicletas van a salir de una estacion de Ecobici en la proxima hora. "
        "Cada fila es una franja de 15 minutos de una estacion: el dia, la hora, las salidas de esa "
        "franja, de la ultima hora, de ayer y de la semana pasada a la misma hora, y la capacidad de "
        "la estacion. Abajo hay 30 franjas con sus salidas de la proxima hora y 10 sin ese dato. "
        "Responde solo con 10 numeros, uno por linea, en el mismo orden, sin texto adicional. "
        "Si un valor esta vacio, no se conoce.\n\n"
        "Franjas con salidas de la proxima hora:\n"
        + filas_ejemplo.to_csv(index=False)
        + "\nFranjas sin salidas de la proxima hora:\n"
        + muestra[LEGIBLES].to_csv(index=False)
    )
    with open("prompt_llm_proyecto.txt", "w") as archivo:
        archivo.write(texto)
    return texto


def main():

    evaluar("gradient boosting", GradientBoostingRegressor(random_state=42))

    red = evaluar("red neuronal", MLPRegressor(hidden_layer_sizes=(64,), max_iter=1000, random_state=42))

    modelo_red = red.named_steps["modelo"]
    parametros_red = sum(matriz.size for matriz in modelo_red.coefs_) + sum(vector.size for vector in modelo_red.intercepts_)
    resultados[1]["parametros"] = parametros_red

    prompt = escribir_prompt()
    tokens_por_prompt = len(prompt) / 4
    print()
    print("prompt_llm_proyecto.txt escrito:", round(tokens_por_prompt), "tokens")

    if os.path.exists("respuestas_llm_proyecto.txt"):
        with open("respuestas_llm_proyecto.txt") as archivo:
            predicciones_llm = [float(linea) for linea in archivo if linea.strip()]
        resultados.append({
            "modelo": "LLM",
            "mae_muestra_10": round(mean_absolute_error(y_muestra, predicciones_llm), 4),
        })

    tabla = pd.DataFrame(resultados)
    tabla.to_csv("resultados_comparacion.csv", index=False)
    print()
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
