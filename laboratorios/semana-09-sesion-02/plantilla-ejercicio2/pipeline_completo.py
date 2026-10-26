import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

viajes = pd.read_csv('./starter/viajes_features.csv')

NUMERICAS = ['distancia_km', 'pasajeros']
YA_LISTAS = ['hora_sin', 'hora_cos', 'es_fin_de_semana', 'es_hora_pico', 'es_tarifa_fija']
CATEGORICAS = ['zona_origen', 'zona_destino', 'metodo_pago']

X = viajes[NUMERICAS + YA_LISTAS + CATEGORICAS]
y = viajes['tarifa']

X_ent, X_prueba, y_ent, y_prueba = train_test_split(X, y, test_size=0.2, random_state=42)

print('Entrenamiento:', len(X_ent), 'Prueba:', len(X_prueba))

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

print('Entrenamiento listo:', X_ent_listo.shape, 'Prueba lista:', X_prueba_listo.shape)
print('Columnas que quedan:', X_ent_listo.shape[1])
print(X[CATEGORICAS].nunique())
print(list(preparacion.get_feature_names_out()))

imputador = preparacion.named_transformers_['numericas'].named_steps['imputar']

print('Medianas del imputador:', imputador.statistics_)
print('Medianas de entrenamiento:', X_ent[NUMERICAS].median().values)
print('Medianas de todo el dataset:', X[NUMERICAS].median().values)

nuevo = pd.DataFrame([{
    'distancia_km': 9.0, 'pasajeros': 1, 'hora_sin': 0.5, 'hora_cos': -0.866,
    'es_fin_de_semana': 0, 'es_hora_pico': 1, 'es_tarifa_fija': 0,
    'zona_origen': 'Bronx', 'zona_destino': 'Midtown', 'metodo_pago': 'tarjeta',
}])

nuevo_listo = pd.DataFrame(preparacion.transform(nuevo), columns=preparacion.get_feature_names_out())
columnas_origen = [c for c in nuevo_listo.columns if c.startswith('categoricas__zona_origen_')]

print('Columnas de zona_origen en 1:', int(nuevo_listo[columnas_origen].sum(axis=1).iloc[0]))
print('Columnas del viaje nuevo:', nuevo_listo.shape[1])
print('Columnas con get_dummies por separado:', pd.get_dummies(nuevo, columns=CATEGORICAS).shape[1])
print(list(pd.get_dummies(nuevo, columns=CATEGORICAS).columns))
