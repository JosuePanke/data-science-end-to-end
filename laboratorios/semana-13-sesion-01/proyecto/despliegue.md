# Despliegue del modelo de Ecobici

El modelo se sirve por lotes. Cada 15 minutos estima las salidas de la próxima hora para todas las estaciones.

## Qué decisión habilita

La predicción dice cuántas bicis van a salir de cada estación en la próxima hora. Con eso el equipo de rebalanceo decide a qué estaciones llevar bicis antes de que se vacíen. El camión tarda entre 20 y 40 minutos en llegar a una estación. Por eso la predicción puede esperar hasta unos 15 minutos sin perder valor. Nadie necesita una respuesta en milisegundos.

## Cuántos casos hay

Son 678 estaciones y cada día tiene 96 franjas de 15 minutos. Eso da unas 65 mil predicciones al día. Las estaciones se conocen de antemano. Lo que no se conoce de antemano es lo que pasó en la última hora. Por eso no se puede calcular todo una vez por noche y hay que repetir el lote cada 15 minutos.

## Qué datos necesitan las features

Las features usan las salidas y llegadas de los últimos 15 minutos y de la última hora. También usan lo que pasó ayer y la semana pasada a la misma hora y datos fijos de la estación como su capacidad y su ubicación. Todo eso está en la OBT al cerrar cada franja. El lote corre apenas termina la carga de la franja.

## Qué se pierde con el servicio en línea

Con un servicio en línea la predicción estaría lista en el momento. Pero nadie la pide en el momento y habría que mantener un servicio prendido todo el día para 678 estaciones que de todas formas se predicen juntas. Con el lote se pierde reaccionar a un cambio que pase entre una corrida y la siguiente. Ese retraso es como mucho de 15 minutos y es menor que lo que tarda el camión.

## Versionado y registro

El modelo se llama ecobici-salidas en el registro de MLflow. Cada vez que se corre `python -m servicio.registrar_modelo` con un número de neuronas se crea una versión nueva, y ninguna reemplaza a otra. Hoy hay dos versiones: la 1, una red de 64 neuronas con un error de 1.6132 bicis por hora, y la 2, una red de 32 neuronas con un error de 1.6277.

En producción está la versión 1, porque es la que menos se equivoca con los días del 25 al 31 de agosto. Una versión nueva pasa a producción solo si su error en esos mismos días es menor que el de la versión actual. Se mueve el alias con `python -m servicio.promover <version>`, y el número queda guardado en el registro junto a la métrica de cada corrida.

El servicio no habla con MLflow. `python -m servicio.exportar_modelo` guarda la versión con el alias produccion en servicio/modelo.joblib y su número en servicio/modelo_version.txt, y la imagen lleva los dos archivos. /salud y cada predicción responden version_modelo.

Para volver a la versión anterior:

1. Mover el alias a esa versión con `python -m servicio.promover <version>`.
2. Exportarla otra vez con `python -m servicio.exportar_modelo`.
3. Construir la imagen de nuevo y reiniciar el contenedor.
