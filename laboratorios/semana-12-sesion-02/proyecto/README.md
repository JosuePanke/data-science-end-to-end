# Servicio de Ecobici

Estima cuántas bicis van a salir de una estación en la próxima hora, con la muestra de un mes (agosto 2026).

## Cómo correr el servicio

Todos los comandos se corren desde esta carpeta.

Primero se exporta el modelo final desde MLflow. El script toma la corrida de la red neuronal de la Semana 11 y la guarda en servicio/modelo.joblib:

```
python -m servicio.exportar_modelo
```

Después se construye la imagen y se levanta el contenedor:

```
docker build -f servicio/Dockerfile -t servicio-ecobici .
docker run -p 8000:8000 servicio-ecobici
```

Para probarlo sin contenedor también se puede levantar con `uvicorn servicio.api:app --port 8000`. Las pruebas se corren con `pytest -v`.

Un ejemplo de petición:

```
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{"hora": 8, "salidas": 3, "llegadas": 1, "salidas_lag_15m": 2, "salidas_ultima_hora": 9, "llegadas_ultima_hora": 4, "salidas_mismo_momento_ayer": 4, "salidas_mismo_momento_semana_pasada": 6, "capacidad_actual": 23, "latitud": 19.43, "longitud": -99.16, "es_fin_de_semana": false, "es_feriado": false, "es_hora_pico": true, "es_dia_laboral": true, "es_estacion_doble": false, "periodo_del_dia": "Manana", "tamano": "Mediana (20-34)"}'
```

Y su respuesta:

```
{"salidas_estimadas":7.61}
```
