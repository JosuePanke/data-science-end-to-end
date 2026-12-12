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

## Deriva

El servicio mide la deriva de datos en /deriva. Compara las últimas 678 franjas que recibió, lo que llega en una corrida del lote, con las de entrenamiento en dos features: las salidas de la última hora y el periodo del día. La simulación está en monitoreo/simular_deriva.py.

En 200 ventanas normales el PSI de las salidas llegó como máximo a 0.0393 y el del periodo del día a 0.0293, con un error de 1.60 bicis por hora en promedio.

En un día de lluvia simulado, con cuatro veces más franjas de poco movimiento, el PSI de las salidas subió a 0.3556 y el del periodo a 0.1334. El error bajó a 1.16, porque es más fácil acertar cuando casi no salen bicis.

Con un aumento de la demanda del 30 %, por ejemplo por el cierre de una línea del metro, el PSI se quedó igual que en una semana normal, 0.0126 y 0.0077, pero el error subió a 2.16.

Elegí un umbral de 0.05. Ninguna ventana normal lo pasa, porque el máximo fue 0.0393, y todos los días de lluvia simulados sí. Esta alerta no detecta la deriva conceptual: si sale más gente con las mismas franjas de entrada, el PSI no cambia. Eso solo lo muestra el error por día de monitoreo/desempeno.py.
