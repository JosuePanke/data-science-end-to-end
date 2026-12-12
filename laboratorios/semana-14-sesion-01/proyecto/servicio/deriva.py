"""El monitor de deriva de datos del servicio de Ecobici. Guarda las ultimas
franjas que recibio y compara salidas_ultima_hora y periodo_del_dia con la
referencia de entrenamiento (servicio/referencia_deriva.json).
"""

import numpy as np

MINIMO = 0.0001


def proporciones_numericas(valores, cortes):
    validos = [valor for valor in valores if valor is not None]
    if not validos:
        return np.zeros(len(cortes) + 1)
    conteo, _ = np.histogram(validos, bins=[-np.inf] + list(cortes) + [np.inf])
    return conteo / len(validos)


def proporciones_categoricas(valores, categorias):
    if not valores:
        return np.zeros(len(categorias))
    return np.array([valores.count(categoria) for categoria in categorias]) / len(valores)


def psi(referencia, actual):
    referencia = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)
    actual = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((actual - referencia) * np.log(actual / referencia)))


class MonitorDeDeriva:
    def __init__(self, referencia, ventana=678, umbral=0.05):
        self.referencia = referencia
        self.ventana = ventana
        self.umbral = umbral
        self.salidas = []
        self.periodos = []

    def registrar(self, franja):
        self.salidas.append(franja.get("salidas_ultima_hora"))
        self.periodos.append(franja.get("periodo_del_dia"))
        self.salidas = self.salidas[-self.ventana:]
        self.periodos = self.periodos[-self.ventana:]

    def estado(self):
        if not self.periodos:
            return {"franjas_en_ventana": 0, "psi": {}, "alerta": False}
        salidas = self.referencia["salidas_ultima_hora"]
        periodo = self.referencia["periodo_del_dia"]
        valores = {
            "salidas_ultima_hora": round(psi(salidas["proporciones"], proporciones_numericas(self.salidas, salidas["cortes"])), 4),
            "periodo_del_dia": round(psi(periodo["proporciones"], proporciones_categoricas(self.periodos, periodo["categorias"])), 4),
        }
        llena = len(self.periodos) >= self.ventana
        return {
            "franjas_en_ventana": len(self.periodos),
            "psi": valores,
            "alerta": llena and any(valor > self.umbral for valor in valores.values()),
        }
