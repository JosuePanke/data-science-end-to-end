import pandas as pd

datos = pd.read_csv('./plantilla-features/datos/obt_muestra.csv')

OBJETIVO = 'y_salidas_prox_60m'

datos = datos.dropna(subset=[OBJETIVO]).copy()

print('Filas con objetivo:', len(datos))
print('Meses en la muestra:', datos['fecha'].str[:7].unique())

datos['es_pico_laboral'] = (datos['es_hora_pico'] & datos['es_dia_laboral']).astype(int)

datos['salidas_historicas'] = datos[['salidas_mismo_momento_ayer', 'salidas_mismo_momento_semana_pasada']].mean(axis=1)

print(datos.groupby('es_pico_laboral')[OBJETIVO].agg(['mean', 'count']).round(2))
print(datos.groupby(['es_dia_laboral', 'es_hora_pico'])[OBJETIVO].mean().round(2))

print(datos[['salidas_historicas', 'salidas_mismo_momento_semana_pasada', OBJETIVO]].corr()[OBJETIVO].round(3))
print('Vacios en salidas_mismo_momento_semana_pasada:', datos['salidas_mismo_momento_semana_pasada'].isna().sum())
print('Vacios en salidas_historicas:', datos['salidas_historicas'].isna().sum())

print(datos[['estacion_codigo', 'fecha', 'etiqueta', 'es_pico_laboral', 'salidas_historicas', OBJETIVO]].head())
