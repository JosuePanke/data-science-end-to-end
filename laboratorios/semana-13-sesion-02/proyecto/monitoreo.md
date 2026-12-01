# Monitoreo del modelo de Ecobici

El modelo estima cuántas bicis van a salir de cada estación en la próxima hora. Estas son las métricas que vigilo.

## Latencia p95

Es de sistema. Sale de /metricas y se conoce en el momento. Alerta si pasa de 200 ms, porque el lote tiene que estimar todas las estaciones antes de que cierre la siguiente franja.

## Errores de validación

Es de sistema. Sale de /metricas y se conoce en el momento. Alerta si pasan del 1 % de las peticiones, porque eso indica que la carga de la OBT manda franjas incompletas o con otro formato.

## Errores de servidor

Es de sistema. Sale de /metricas y se conoce en el momento. Alerta con cualquier error, porque significa que una franja se quedó sin predicción.

## Salidas estimadas promedio por día

Es de modelo, pero indirecta. Sale del registro de predicciones y se conoce el mismo día. Alerta si se aleja más de un 30 % del promedio del mismo día de la semana anterior. No dice si el modelo se equivoca, solo que está prediciendo algo muy distinto a lo de siempre.

## Error absoluto medio por día y por versión

Es de modelo. Sale de monitoreo/desempeno.py, que une el registro con las salidas reales de la OBT. Se conoce una hora después de cada predicción, más lo que tarde la carga de la OBT. Alerta si es mayor que 1.25 veces el error con que se aprobó la versión en producción.
