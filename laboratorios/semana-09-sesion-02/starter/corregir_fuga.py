import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

viajes = pd.read_csv('./starter/viajes_features.csv')

print(viajes.info())
print(viajes[['distancia_km', 'pasajeros']].isna().sum())

COLUMNAS = ['distancia_km', 'pasajeros', 'hora_sin', 'hora_cos', 'es_fin_de_semana', 'es_hora_pico', 'es_tarifa_fija']

X = viajes[COLUMNAS].copy()
y = viajes['tarifa']

X_fuga = X.copy()
X_fuga[['distancia_km', 'pasajeros']] = SimpleImputer(strategy='median').fit_transform(X_fuga[['distancia_km', 'pasajeros']])
X_fuga[['distancia_km', 'pasajeros']] = StandardScaler().fit_transform(X_fuga[['distancia_km', 'pasajeros']])

X_ent, X_prueba, y_ent, y_prueba = train_test_split(X_fuga, y, test_size=0.2, random_state=42)

modelo_fuga = LinearRegression().fit(X_ent, y_ent)
mae_fuga = mean_absolute_error(y_prueba, modelo_fuga.predict(X_prueba))

X_ent, X_prueba, y_ent, y_prueba = train_test_split(X, y, test_size=0.2, random_state=42)

preparacion = Pipeline([
    ('imputar', SimpleImputer(strategy='median')),
    ('escalar', StandardScaler()),
])

X_ent = X_ent.copy()
X_prueba = X_prueba.copy()
X_ent[['distancia_km', 'pasajeros']] = preparacion.fit_transform(X_ent[['distancia_km', 'pasajeros']])
X_prueba[['distancia_km', 'pasajeros']] = preparacion.transform(X_prueba[['distancia_km', 'pasajeros']])

modelo = LinearRegression().fit(X_ent, y_ent)
mae = mean_absolute_error(y_prueba, modelo.predict(X_prueba))

print('MAE con fuga:', round(mae_fuga, 4))
print('MAE sin fuga:', round(mae, 4))
print('Diferencia:', round(mae - mae_fuga, 4))

print('Medianas con todo el dataset:', X[['distancia_km', 'pasajeros']].median().values)
print('Medianas solo entrenamiento:', preparacion.named_steps['imputar'].statistics_)
print('Media de distancia con todo el dataset:', round(X['distancia_km'].mean(), 4))
print('Media de distancia solo entrenamiento:', round(preparacion.named_steps['escalar'].mean_[0], 4))
