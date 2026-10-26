import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OrdinalEncoder

viajes = pd.read_csv('starter/viajes_taxi.csv')

viajes_clean = viajes.query('tarifa < 999 and duracion_min > 0').copy()

print(viajes_clean.head())
print(viajes_clean.info())

fecha_inicio = pd.to_datetime(viajes_clean['fecha_hora_inicio'])

viajes_clean['horas'] = fecha_inicio.dt.hour
viajes_clean['dias_semana'] = fecha_inicio.dt.dayofweek
viajes_clean['fecha_hora_inicio'] = fecha_inicio 

print(viajes_clean.head())

viajes_clean['horas_sin'] = np.sin(2 * np.pi * viajes_clean['horas'] / 24)
viajes_clean['horas_cos'] = np.cos(2 * np.pi * viajes_clean['horas'] / 24)

print(viajes_clean[['fecha_hora_inicio', 'horas', 'horas_sin', 'horas_cos']])
viajes_codificado = pd.get_dummies(viajes_clean, columns=['zona_origen', 'zona_destino'])

print(viajes_codificado)

encoder = OrdinalEncoder()

viajes_codificado['metodo_pago_ordinal'] = encoder.fit_transform(viajes_codificado[['metodo_pago']]).ravel()

print(viajes_codificado.head())