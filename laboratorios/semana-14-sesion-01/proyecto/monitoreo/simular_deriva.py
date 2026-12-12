"""Simula la deriva del modelo de Ecobici con las franjas de prueba. Mide el
PSI de salidas_ultima_hora y de periodo_del_dia en ventanas de 678 franjas,
lo que recibe el servicio en una corrida del lote, y el MAE del modelo.
Guarda la referencia que usa el servicio. Desde la carpeta proyecto:

    python -m monitoreo.simular_deriva
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from modelado.pipeline_proyecto import CATEGORICAS, NUMERICAS, OBJETIVO, YA_LISTAS, cargar_y_dividir
from servicio.deriva import proporciones_categoricas, proporciones_numericas, psi

VENTANA = 678
RUTA_REFERENCIA = "servicio/referencia_deriva.json"

modelo = joblib.load("servicio/modelo.joblib")
X_ent, X_prueba, y_ent, y_prueba = cargar_y_dividir()
prueba = X_prueba.copy()
prueba[OBJETIVO] = y_prueba

cortes = sorted(set(np.quantile(X_ent["salidas_ultima_hora"].dropna(), np.linspace(0.1, 0.9, 9)).tolist()))
periodos = sorted(X_ent["periodo_del_dia"].unique())
referencia = {
    "salidas_ultima_hora": {"cortes": cortes, "proporciones": proporciones_numericas(X_ent["salidas_ultima_hora"].dropna().tolist(), cortes).tolist()},
    "periodo_del_dia": {"categorias": periodos, "proporciones": proporciones_categoricas(X_ent["periodo_del_dia"].tolist(), periodos).tolist()},
}


def medir(ventana):
    return {
        "psi_salidas": round(psi(referencia["salidas_ultima_hora"]["proporciones"], proporciones_numericas(ventana["salidas_ultima_hora"].dropna().tolist(), cortes)), 4),
        "psi_periodo": round(psi(referencia["periodo_del_dia"]["proporciones"], proporciones_categoricas(ventana["periodo_del_dia"].tolist(), periodos)), 4),
        "mae": round(mean_absolute_error(ventana[OBJETIVO], modelo.predict(ventana[NUMERICAS + YA_LISTAS + CATEGORICAS])), 4),
    }


def ventana_normal(semilla):
    return prueba.sample(VENTANA, replace=True, random_state=semilla)


def ventana_de_lluvia(semilla, peso):
    pesos = np.where(prueba["salidas_ultima_hora"].fillna(0) <= 1, peso, 1)
    return prueba.sample(VENTANA, replace=True, weights=pesos, random_state=semilla)


def ventana_con_mas_demanda(semilla, aumento):
    ventana = ventana_normal(semilla).copy()
    ventana[OBJETIVO] = ventana[OBJETIVO] * aumento
    return ventana


def alerta(medidas, umbral):
    return (medidas["psi_salidas"] > umbral) | (medidas["psi_periodo"] > umbral)


normales = pd.DataFrame([medir(ventana_normal(semilla)) for semilla in range(200)])
print("Ventanas normales:")
print(normales.describe(percentiles=[0.95]).loc[["mean", "95%", "max"]].round(4).to_string())

filas = []
for peso in [1, 2, 4, 8]:
    medidas = pd.DataFrame([medir(ventana_de_lluvia(s, peso)) for s in range(10)]).mean()
    filas.append({"deriva": f"datos (lluvia x{peso})", **medidas.round(4).to_dict()})
for aumento in [1.0, 1.1, 1.2, 1.3]:
    medidas = pd.DataFrame([medir(ventana_con_mas_demanda(s, aumento)) for s in range(10)]).mean()
    filas.append({"deriva": f"conceptual (+{round((aumento - 1) * 100)}%)", **medidas.round(4).to_dict()})
print()
print(pd.DataFrame(filas).to_string(index=False))

lluvia = pd.DataFrame([medir(ventana_de_lluvia(s, 4)) for s in range(200)])
tabla = pd.DataFrame([
    {"umbral": u, "falsas_alarmas": alerta(normales, u).mean(), "deteccion_lluvia_x4": alerta(lluvia, u).mean()}
    for u in [0.02, 0.05, 0.10, 0.15, 0.20]
])
print()
print(tabla.to_string(index=False))

with open(RUTA_REFERENCIA, "w") as archivo:
    json.dump(referencia, archivo, indent=2)
print()
print("Referencia guardada en", RUTA_REFERENCIA)
