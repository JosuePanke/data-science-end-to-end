# Semana 13, Sesión 1: Despliegue en producción: versionado y registro de modelos

> Objetivo de la sesión: versionar y registrar el modelo desplegado de tu proyecto, explicando qué problema resuelve un registro de modelos frente a sobrescribir el mismo archivo cada vez que se reentrena.

**Lectura previa de esta sesión:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 10: Infrastructure and Tooling for MLOps.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El registro de modelos es parte del mismo servidor de MLflow que usas desde la Semana 11: se levanta solo al iniciar el Codespace, en el puerto 5050 (si no responde, `bash .devcontainer/mlflow-server.sh`). Los scripts lo encuentran por la variable `MLFLOW_TRACKING_URI`. Los laboratorios de hoy son scripts.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la gobernanza de modelos, y qué componentes la forman?**

Es el conjunto de reglas y procesos para controlar los modelos durante toda su vida, desde que se entrenan hasta que se apagan. La forman el registro de los modelos y sus versiones, la documentación, la validación antes de usarlos, el monitoreo en producción, el control de quién puede cambiarlos y la trazabilidad de cada decisión.

**El artículo pide un inventario central de modelos. ¿Qué datos tendría que tener ese inventario sobre cada modelo, y para qué los necesita alguien que no lo entrenó?**

Para qué sirve el modelo, quién es el responsable, con qué datos y en qué fecha se entrenó, qué métrica tuvo, qué versión está en producción y qué limitaciones tiene. Alguien que no lo entrenó los necesita para saber si puede confiar en él, a quién preguntar y cómo volver atrás si algo falla.

## Pregunta de apertura

La sesión pasada, tu servicio cargaba `modelo.joblib`. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

Con solo el archivo no lo sabría, porque se reemplaza y no dice de qué corrida salió. Habría que guardar cada modelo como una versión en un registro y que cada predicción diga qué versión la calculó. Para volver atrás bastaría con marcar otra vez la versión anterior como la de producción.

## Ejercicio 1: la tarifa, con registro

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa de la sesión pasada, ahora con el modelo en el registro de MLflow en vez de un archivo. [`registrar_modelo.py`](./starter/ejercicio1/registrar_modelo.py) entrena la red neuronal con el número de neuronas que le pases y la registra como una versión nueva del modelo `tarifa-taxis`. [`promover.py`](./starter/ejercicio1/promover.py) pone el alias `produccion` en la versión que le pases. [`versiones.py`](./starter/ejercicio1/versiones.py) lista las versiones con su error y sus alias (no lo modifiques). [`servicio.py`](./starter/ejercicio1/servicio.py) carga la versión que tiene el alias `produccion`. Los 4 `TODO`: registrar, promover, cargar desde el registro y responder qué versión calculó cada tarifa.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python registrar_modelo.py 64
python versiones.py
python promover.py 1
pytest -v
```

**Respuesta 1 (antes de los TODO):** `registrar_modelo.py` dice `Version None`, `versiones.py` no imprime nada y `promover.py` termina con un error. ¿Qué dice el error, y qué te dice sobre lo que hay en el registro?

Dice RESOURCE_DOES_NOT_EXIST, que el modelo de la tarifa no existe en el registro. Eso muestra que el registro está vacío: registrar_modelo.py entrena la red pero todavía no la registra, por eso dice Version None y versiones.py no tiene nada que listar.

**Respuesta 2 (TODO 1):** registra dos versiones, una con 64 neuronas y otra con 8. Antes de correr `versiones.py`, ¿cuántas versiones esperas ver, y qué pasó con la primera cuando registraste la segunda?

Espero ver dos versiones. A la primera no le pasó nada, sigue guardada con su número. La segunda no la reemplaza, se agrega como versión 2.

**Respuesta 3 (TODO 2 y 3):** pon `produccion` en la versión 2 y levanta el servicio (`uvicorn servicio:app --port 8000`). ¿Qué versión dice `/salud`? Ahora mueve el alias a la versión 1 sin reiniciar uvicorn: ¿qué versión responde el servicio? ¿Y después de reiniciarlo?

Con el alias en la versión 2, /salud dice versión 2. Al mover el alias a la versión 1 sin reiniciar, el servicio sigue respondiendo con la versión 2, porque carga el modelo una sola vez al arrancar. Después de reiniciarlo ya responde con la versión 1.

**Respuesta 4 (TODO 4):** las pruebas usan un modelo de prueba y una versión inventada, `"7"`, sin servidor de MLflow. ¿Qué prueba falla antes del `TODO 4`, y qué comprueba que el `/salud` no comprobaba?

Falla la prueba de que cada predicción dice qué versión la calculó. /salud solo dice qué versión cargó el servicio, en cambio esa prueba revisa que la versión venga en cada tarifa. Así quien recibe una tarifa puede saber qué modelo la calculó sin preguntarle al servicio después.

**Lo que respondió el servicio:**

La versión 1 es la red de 64 neuronas, con un error de 1.1695, y la versión 2 la red de 8 neuronas, con 1.1877. Con la versión 2 en producción, el viaje de Midtown al aeropuerto recibió 69.98 dólares y version_modelo dijo 2. Después de mover el alias a la versión 1 y reiniciar, recibió 70.07 y version_modelo dijo 1. Las dos pruebas pasan.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el ciclo de vida del modelo de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El equipo de fraude entrena modelos candidatos cada tanto, y quiere una regla: una versión llega a `produccion` solo si detecta más fraudes (mayor recall al umbral de 0.10) que la que está ahí. [`ciclo_fraude.py`](./starter/ejercicio2/ciclo_fraude.py) entrena tres candidatos, registra cada uno y decide si lo promueve. Los pasos 1 a 3 tienen `TODO`: registrar una versión con sus métricas, leer la métrica de una versión y averiguar qué versión está en producción. Los pasos 4 (decidir y mover el alias) y 5 (etiquetar la versión con el resultado) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python ciclo_fraude.py`.

**Respuesta 1:** ¿qué versión quedó en producción, y por qué no la última que se registró?

Quedó la versión 2, el gradient boosting, con un recall de 0.661. La versión 3 fue la última, pero su recall es de solo 0.102, así que detecta muchos menos fraudes y la regla no la promovió. Las cinco comprobaciones dicen OK.

**Respuesta 2:** la regresión logística muy regularizada tiene la mayor precisión de las tres. ¿Por qué la regla la rechazó? ¿Qué tendría que cambiar en la regla si la empresa decide que las falsas alarmas cuestan más que los fraudes no detectados?

Porque la regla solo mira el recall, y esa versión tiene una precisión de 0.667 pero un recall de 0.102, deja pasar casi todos los fraudes. Si las falsas alarmas cuestan más, la regla tendría que comparar la precisión, o mejor un costo que sume cuánto cuesta cada falsa alarma y cada fraude no detectado.

**Respuesta 3:** abre el modelo `fraude-pagos` en la interfaz de MLflow (puerto 5050, pestaña **Models**). Si dentro de un mes alguien pregunta por qué la versión 3 nunca llegó a producción, ¿dónde está la respuesta?

En las etiquetas de la versión 3 dentro del registro: validacion dice rechazada y comparada_con dice 2. Y en las métricas de su corrida se ve que su recall era más bajo que el de la versión 2.

**Si terminas antes:** vuelve a correr `python ciclo_fraude.py`. ¿Cuántas versiones hay ahora, y cuál está en producción? ¿Es lo que esperabas?

Ahora hay 6 versiones y sigue en producción la versión 2. Es lo esperado: los tres candidatos nuevos son iguales a los anteriores, y ninguno tiene un recall estrictamente mayor que 0.661, así que los tres quedan rechazados.

## Ejercicio 3: el registro de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio que construiste la sesión pasada. Esta vez no hay plantilla.

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026). Lo hice en [proyecto/](./proyecto/), partiendo del servicio de la Semana 12. Los scripts nuevos están en proyecto/servicio y la sección Versionado y registro en [proyecto/despliegue.md](./proyecto/despliegue.md). Las 4 pruebas pasan y el contenedor responde con la versión 1.

### Entregable 1: el modelo, en el registro

- `servicio/registrar_modelo.py`: entrena tu modelo final, guarda su métrica principal en la corrida y lo registra como una versión nueva de un modelo con el nombre de tu proyecto. Cada vez que lo corres crea una versión; ninguna reemplaza a otra.
- `servicio/promover.py`: pone el alias `produccion` en la versión que le pases.
- Al menos dos versiones registradas (por ejemplo, con dos valores de un hiperparámetro), y una de ellas con el alias `produccion`.

Corre los scripts desde `psets/proyecto/` como módulos (`python -m servicio.registrar_modelo`), para que encuentren `modelado/`.

### Entregable 2: el servicio sabe qué versión sirve

- El script que exportaba el modelo (Semana 12) ahora exporta la versión con el alias `produccion`, y guarda su número junto al modelo (por ejemplo, en `servicio/modelo_version.txt`). La imagen lleva los dos archivos adentro: el contenedor no necesita llegar al servidor de MLflow.
- `/salud` y cada predicción responden `version_modelo`.
- Una prueba en `servicio/test_api.py` que compruebe que la predicción incluye la versión, con un modelo de prueba y una versión inventada.

### Entregable 3: `docs/despliegue.md`

Agrega la sección **Versionado y registro**: cómo se llama tu modelo en el registro, qué versión está en producción y con qué métrica, con qué criterio se mueve el alias, y los pasos para volver a la versión anterior.

**¿Con qué criterio decides que una versión nueva de tu modelo pasa a producción? ¿Quién lo decide en tu proyecto, y dónde queda registrada la decisión?**

Pasa a producción si se equivoca menos que la versión actual con los mismos días de prueba, del 25 al 31 de agosto. En mi proyecto lo decido yo al correr promover.py. La decisión queda en el registro de MLflow: el alias produccion dice qué versión está activa, y cada versión guarda la corrida con su error.

**Si tu servicio corre en un contenedor sin acceso al servidor de MLflow, ¿cómo sabe qué versión está sirviendo?**

Porque al exportar el modelo también se guarda su número en servicio/modelo_version.txt, y ese archivo va dentro de la imagen junto con el modelo. El servicio lo lee al arrancar y lo devuelve en /salud y en cada predicción.

## Antes de la próxima sesión

**Lectura:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Sigue respondiendo y nada falla, pero sus predicciones se alejan de lo real, por ejemplo porque cambiaron los precios o la forma de viajar. Solo me enteraría comparando lo que predijo con lo que pasó de verdad, como la tarifa que se cobró al final, y vigilando ese error con el tiempo.
