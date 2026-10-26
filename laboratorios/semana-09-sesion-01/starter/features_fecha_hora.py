import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

viajes = pd.read_csv('./starter/viajes_taxi.csv')

viajes_clean = viajes.query('tarifa != 999.99 and duracion_min >= 0').copy()

print('Filas originales:', len(viajes))
print('Filas sin errores:', len(viajes_clean))

fecha_inicio = pd.to_datetime(viajes_clean['fecha_hora_inicio'])

viajes_clean['fecha_hora_inicio'] = fecha_inicio
viajes_clean['hora'] = fecha_inicio.dt.hour
viajes_clean['dia_semana'] = fecha_inicio.dt.day_of_week
viajes_clean['es_fin_de_semana'] = (viajes_clean['dia_semana'] >= 5).astype(int)
viajes_clean['es_hora_pico'] = (viajes_clean['hora'].isin([7, 8, 9, 17, 18, 19]) & (viajes_clean['es_fin_de_semana'] == 0)).astype(int)

viajes_clean['hora_sin'] = np.sin(2 * np.pi * viajes_clean['hora'] / 24)
viajes_clean['hora_cos'] = np.cos(2 * np.pi * viajes_clean['hora'] / 24)

print(viajes_clean[['fecha_hora_inicio', 'hora', 'dia_semana', 'es_fin_de_semana', 'es_hora_pico', 'hora_sin', 'hora_cos']].head())

print(viajes_clean[viajes_clean['hora'].isin([0, 23])][['hora', 'hora_sin', 'hora_cos']].drop_duplicates().round(3))

viajes_clean['tarifa_por_km'] = viajes_clean['tarifa'] / viajes_clean['distancia_km']

sin_jfk = viajes_clean.query('tarifa != 70 and distancia_km > 0')

print(sin_jfk.groupby('es_hora_pico').agg(
    viajes=('tarifa', 'count'),
    tarifa_promedio=('tarifa', 'mean'),
    tarifa_por_km=('tarifa_por_km', 'mean'),
    duracion_promedio=('duracion_min', 'mean'),
).round(2))

y = sin_jfk['tarifa']

solo_distancia = LinearRegression().fit(sin_jfk[['distancia_km']], y)
con_hora_pico = LinearRegression().fit(sin_jfk[['distancia_km', 'es_hora_pico']], y)

print('R2 solo distancia:', round(solo_distancia.score(sin_jfk[['distancia_km']], y), 4))
print('R2 distancia y hora pico:', round(con_hora_pico.score(sin_jfk[['distancia_km', 'es_hora_pico']], y), 4))
print('Coeficientes distancia y hora pico:', con_hora_pico.coef_.round(3))
