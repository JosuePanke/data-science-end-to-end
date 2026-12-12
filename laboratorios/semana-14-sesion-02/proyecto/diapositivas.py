"""Arma las dos diapositivas de resultados del proyecto de Ecobici, con los
numeros de las Semanas 11 a 14, y las guarda en PDF.

    python diapositivas.py
"""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRIS = "#9aa5b1"
AZUL = "#1f6fb2"


def diapositiva(titulo, lineas, grafico, ruta):
    figura = plt.figure(figsize=(13.33, 7.5))
    figura.text(0.05, 0.93, textwrap.fill(titulo, 60), fontsize=22, weight="bold", va="top")
    for numero, linea in enumerate(lineas):
        figura.text(0.05, 0.72 - numero * 0.16, textwrap.fill(linea, 55), fontsize=14, va="top")
    eje = figura.add_axes([0.6, 0.15, 0.35, 0.6])
    grafico(eje)
    figura.savefig(ruta)
    plt.close(figura)
    print("Guardada", ruta)


def grafico_tecnico(eje):
    nombres = ["Regla\nultima hora", "Gradient\nboosting", "Red\nneuronal"]
    valores = [2.1555, 1.6438, 1.6132]
    eje.bar(nombres, valores, color=[GRIS, GRIS, AZUL])
    for posicion, valor in enumerate(valores):
        eje.text(posicion, valor + 0.03, f"{valor:.2f}", ha="center")
    eje.set_title("MAE del 25 al 31 de agosto")
    eje.set_ylabel("Bicis por hora")


def grafico_ejecutivo(eje):
    nombres = ["Regla actual", "Modelo"]
    valores = [3462, 1335]
    eje.bar(nombres, valores, color=[GRIS, AZUL])
    for posicion, valor in enumerate(valores):
        eje.text(posicion, valor + 50, f"{valor:,}".replace(",", " "), ha="center")
    eje.set_title("Avisos falsos en la ultima semana de agosto")
    eje.set_ylabel("Avisos que no hacian falta")


diapositiva(
    "La red neuronal se equivoca 25 % menos que la regla de la ultima hora",
    [
        "Predice las salidas de cada estacion en la proxima hora con la muestra de agosto 2026. Entrena del 1 al 24 y prueba del 25 al 31.",
        "Con validacion temporal de 5 pliegues el MAE es 1.60, con desviacion 0.05. El gradient boosting da 1.62 y la regla 2.16.",
        "El monitoreo de la ultima semana dio un MAE diario entre 1.16 y 1.78. La alerta de deriva usa PSI con umbral 0.05.",
        "Limitaciones: un solo mes de datos y sin disponibilidad de bicis, asi que no distingue poca demanda de una estacion vacia.",
    ],
    grafico_tecnico,
    "resultados_tecnico.pdf",
)

diapositiva(
    "El modelo avisa a tiempo casi igual que hoy, con 61 % menos viajes inutiles del camion",
    [
        "De cada 100 horas con mucha demanda en una estacion, el modelo avisa en 56 y la regla actual en 59.",
        "Pero la regla da 3 462 avisos que no hacian falta y el modelo 1 335, lo que ahorra viajes del camion de rebalanceo.",
        "Recomendamos probarlo un mes con el equipo de rebalanceo. Necesitamos saber que estaciones visita el camion y cuantas bicis tienen.",
        "El modelo no sabe si una estacion esta vacia ni decide la ruta del camion. Se probo con un solo mes de datos.",
    ],
    grafico_ejecutivo,
    "resultados_ejecutivo.pdf",
)
