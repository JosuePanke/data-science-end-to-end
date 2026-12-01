# Despliegue del modelo de Ecobici

El modelo se sirve por lotes. Cada 15 minutos estima las salidas de la próxima hora para todas las estaciones.

## Qué decisión habilita

La predicción dice cuántas bicis van a salir de cada estación en la próxima hora. Con eso el equipo de rebalanceo decide a qué estaciones llevar bicis antes de que se vacíen. El camión tarda entre 20 y 40 minutos en llegar a una estación. Por eso la predicción puede esperar hasta unos 15 minutos sin perder valor. Nadie necesita una respuesta en milisegundos.

## Cuántos casos hay

Son 675 estaciones y cada día tiene 96 franjas de 15 minutos. Eso da unas 65 mil predicciones al día. Las estaciones se conocen de antemano. Lo que no se conoce de antemano es lo que pasó en la última hora. Por eso no se puede calcular todo una vez por noche y hay que repetir el lote cada 15 minutos.

## Qué datos necesitan las features

Las features usan las salidas y llegadas de los últimos 15 minutos y de la última hora. También usan lo que pasó ayer y la semana pasada a la misma hora y datos fijos de la estación como su capacidad y su ubicación. Todo eso está en la OBT al cerrar cada franja. El lote corre apenas termina la carga de la franja.

## Qué se pierde con el servicio en línea

Con un servicio en línea la predicción estaría lista en el momento. Pero nadie la pide en el momento y habría que mantener un servicio prendido todo el día para 675 estaciones que de todas formas se predicen juntas. Con el lote se pierde reaccionar a un cambio que pase entre una corrida y la siguiente. Ese retraso es como mucho de 15 minutos y es menor que lo que tarda el camión.
