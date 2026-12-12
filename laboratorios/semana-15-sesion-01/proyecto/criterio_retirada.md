# Criterio de retirada del modelo de Ecobici

El modelo estima cuántas bicis van a salir de cada estación en la próxima hora, y el equipo de rebalanceo lo usa para decidir a qué estaciones llevar bicis. Este criterio dice cuándo se revisa, cuándo se reentrena y cuándo se apaga.

## Qué reemplaza al modelo

Si el modelo se apaga, se vuelve a la regla de la línea base: la próxima hora salen tantas bicis como en la última hora. Mientras tanto el equipo de rebalanceo pierde precisión. El error pasa de 1.61 a 2.16 bicis por hora, y en la última semana de agosto la regla dio 3462 avisos que no hacían falta contra 1335 del modelo, así que el camión haría muchos más viajes inútiles.

## Condiciones

### Ajustar por error

Si el error diario pasa de 2.01 bicis por hora, que es 1.25 veces el 1.61 con que se aprobó la versión 1, durante 3 días seguidos, se reentrena el modelo. Se mide con monitoreo/desempeno.py. Pido 3 días porque en la última semana de agosto el error diario ya varió entre 1.16 y 1.78 sin que nada cambiara, y un solo día malo puede ser lluvia o un evento. El riesgo es operativo: el camión llega tarde a las estaciones que se vacían.

### Retirar por error

Si el error diario llega a 2.16 o más, que es el error de la regla de la última hora, durante 3 días seguidos, se apaga el modelo y se vuelve a la regla. Si el modelo no le gana a la regla, no tiene sentido usarlo. El riesgo es operativo.

### Revisar por deriva

Si el PSI de las salidas de la última hora o del periodo del día pasa de 0.05 en 4 corridas seguidas del lote, una hora completa, se revisa qué cambió en los datos. Se mide en /deriva. Pido 4 corridas porque una sola puede ser un momento raro, y en 200 ventanas normales el máximo fue 0.0393. El riesgo es operativo: la deriva sola no siempre empeora el modelo, por eso solo se revisa.

### Revisar por sistema

Si hay errores de servidor, o si la latencia p95 pasa de 200 ms en 2 corridas seguidas, se revisa el servicio. Se mide en /metricas. Con 2 corridas alcanza, porque un error de servidor significa que alguna estación se quedó sin predicción. El riesgo es operativo.

### Ajustar por grupo: estaciones grandes

Las estaciones grandes, de 35 anclajes o más, son las que más gente usa. En los días de prueba el modelo se quedó corto en 3 bicis o más en el 12.9 % de sus franjas, contra el 10 % del total. Si esa fracción pasa del 20 % durante 7 días seguidos, con al menos 500 franjas de estaciones grandes por día, se reentrena el modelo. Pido 7 días y 500 franjas para no reaccionar a pocos casos. El riesgo es ético: cuando el modelo se queda corto en esas estaciones, muchas personas llegan y no encuentran bici, y no tienen cómo saber que fue un error del modelo ni a quién reclamar.

## Quién decide y quién se entera

Revisar lo decido yo como responsable del modelo, y se entera el equipo de rebalanceo para que esté atento.

Ajustar también lo decido yo. Se entera el equipo de rebalanceo, porque durante el reentrenamiento el modelo sigue en uso.

Retirar lo decido junto con quien dirige el equipo de rebalanceo. Se entera todo el equipo de rebalanceo, que pasa a usar la regla, y quien aprobó usar el modelo.

Una versión nueva vuelve a producción solo si en los últimos 7 días se equivoca menos que la regla de la última hora y no más que la versión anterior, si pasan todas las pruebas del servicio y si queda registrada en MLflow con el alias produccion.

## Lo que este criterio no ve

Una estación vacía. Si no hay bicis, salen 0 bicis, y el modelo cree que nadie las quiere. El error no sube porque predice pocas salidas y salen pocas, así que ninguna condición se cumple, aunque en realidad hay gente que se quedó sin bici. Para verlo harían falta los datos de cuántas bicis tiene cada estación, que hoy están vacíos.
