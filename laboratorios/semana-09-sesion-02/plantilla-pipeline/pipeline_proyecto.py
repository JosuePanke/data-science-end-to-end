import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

datos = pd.read_csv('./plantilla-pipeline/datos/obt_muestra.csv')

OBJETIVO = 'y_salidas_prox_60m'

datos = datos.dropna(subset=[OBJETIVO]).copy()

datos['es_pico_laboral'] = (datos['es_hora_pico'] & datos['es_dia_laboral']).astype(int)
datos['salidas_historicas'] = datos[['salidas_mismo_momento_ayer', 'salidas_mismo_momento_semana_pasada']].mean(axis=1)
datos['hora_sin'] = np.sin(2 * np.pi * datos['hora'] / 24)
datos['hora_cos'] = np.cos(2 * np.pi * datos['hora'] / 24)
datos['es_dia_laboral'] = datos['es_dia_laboral'].astype(int)

NUMERICAS = ['salidas_lag_15m', 'salidas_ultima_hora', 'salidas_historicas', 'capacidad_actual']
CATEGORICAS = ['tamano', 'periodo_del_dia']
YA_LISTAS = ['hora_sin', 'hora_cos', 'es_dia_laboral', 'es_pico_laboral']

X = datos[NUMERICAS + CATEGORICAS + YA_LISTAS]
y = datos[OBJETIVO]

FECHA_CORTE = '2026-08-25'

entrenamiento = datos['fecha'] < FECHA_CORTE

X_ent, X_prueba = X[entrenamiento], X[~entrenamiento]
y_ent, y_prueba = y[entrenamiento], y[~entrenamiento]

print('Fechas de entrenamiento:', datos.loc[entrenamiento, 'fecha'].min(), 'a', datos.loc[entrenamiento, 'fecha'].max())
print('Fechas de prueba:', datos.loc[~entrenamiento, 'fecha'].min(), 'a', datos.loc[~entrenamiento, 'fecha'].max())
print(X.isna().sum())

preparacion = ColumnTransformer([
    ('numericas', Pipeline([
        ('imputar', SimpleImputer(strategy='median')),
        ('escalar', StandardScaler()),
    ]), NUMERICAS),
    ('categoricas', Pipeline([
        ('imputar', SimpleImputer(strategy='most_frequent')),
        ('codificar', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ]), CATEGORICAS),
    ('ya_listas', 'passthrough', YA_LISTAS),
])

X_ent_listo = preparacion.fit_transform(X_ent)
X_prueba_listo = preparacion.transform(X_prueba)
print('Entrenamiento:', X_ent_listo.shape, 'Prueba:', X_prueba_listo.shape)
print(list(preparacion.get_feature_names_out()))
