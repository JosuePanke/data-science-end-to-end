import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

viajes = pd.read_csv('./starter/viajes_taxi.csv')
viajes = viajes.query('tarifa != 999.99 and duracion_min >= 0').copy()

ZONAS_MANHATTAN = ['Midtown', 'Upper East Side', 'Upper West Side', 'Lower Manhattan', 'Harlem']

jfk_a_manhattan = (viajes['zona_origen'] == 'JFK Airport') & viajes['zona_destino'].isin(ZONAS_MANHATTAN)
manhattan_a_jfk = viajes['zona_origen'].isin(ZONAS_MANHATTAN) & (viajes['zona_destino'] == 'JFK Airport')

viajes['es_tarifa_fija'] = (jfk_a_manhattan | manhattan_a_jfk).astype(int)

tarifa_fija = viajes.query('es_tarifa_fija == 1')
print('Viajes con es_tarifa_fija en 1:', len(tarifa_fija))
print('Tarifa minima:', tarifa_fija['tarifa'].min(), 'Tarifa maxima:', tarifa_fija['tarifa'].max())
print(viajes.groupby('es_tarifa_fija')['tarifa'].describe().round(2))

origen_onehot = pd.get_dummies(viajes['zona_origen'], prefix='origen', dtype=int)
viajes = pd.concat([viajes, origen_onehot], axis=1)

print('Columnas one-hot:', len(origen_onehot.columns))
print(list(origen_onehot.columns))

encoder = OrdinalEncoder()

viajes['origen_ordinal'] = encoder.fit_transform(viajes[['zona_origen']]).ravel().astype(int)

print('Columnas ordinales: 1')
print(viajes[['zona_origen', 'origen_ordinal']].drop_duplicates().sort_values('origen_ordinal'))

existe_al_pedir = {
    'id_viaje': False,
    'fecha_hora_inicio': True,
    'zona_origen': True,
    'zona_destino': True,
    'distancia_km': True,
    'duracion_min': False,
    'pasajeros': True,
    'metodo_pago': False,
    'tarifa': False,
    'propina': False,
}

for columna, existe in existe_al_pedir.items():
    print(columna, 'existe al pedir el taxi' if existe else 'no existe al pedir el taxi')
