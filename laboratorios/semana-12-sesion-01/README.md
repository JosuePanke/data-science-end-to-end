# Semana 12, Sesión 1: Patrones de despliegue: ¿batch u online?

> Objetivo de la sesión: elegir entre servir el modelo de tu proyecto en modalidad batch o en modalidad online, justificando la decisión según la latencia que exige el caso de uso propuesto, y proteger con pruebas automáticas, que corren en cada cambio, el código que lo sirve.

**Lectura previa de esta sesión:** ["MLOps: Batch vs Online ML Systems"](https://medium.com/mlops-republic/mlops-batch-vs-online-ml-system-cbacee834837), MLOps Republic.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen, capítulo 7 (despliegue de modelos y servicio de predicción).

## Requisitos antes de esta sesión

Hoy se agregan tres herramientas: joblib (guardar un modelo entrenado en un archivo), pytest (pruebas automáticas) y GitHub Actions (integración continua). Las librerías nuevas ya están en `requirements.txt`, junto con FastAPI para la sesión siguiente. Sincroniza tu fork y reconstruye el contenedor ("Rebuild Container"), como en la Semana 11. Comprueba desde una terminal:

```
bash .devcontainer/verificar.sh
```

Debe mostrar `pytest 8.3.3` y `fastapi 0.115.4`.

Los laboratorios de hoy son scripts, no notebooks: lo que producen corre sin nadie mirando. Cada ejercicio entrena primero su modelo con un script que ya viene completo (`entrenar.py`), que lo guarda en un archivo `.joblib` dentro de la carpeta del ejercicio. Ese archivo no se sube al repositorio (`*.joblib` está en `.gitignore`).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué distingue un sistema de predicción batch de uno online? Da un ejemplo de cada uno.**

Un sistema por lotes calcula muchas predicciones juntas cada cierto tiempo y las guarda para usarlas después, por ejemplo las recomendaciones que se calculan cada noche. Uno en línea calcula cada predicción en el momento en que se pide, por ejemplo decidir si un pago con tarjeta es fraude mientras se cobra.

**¿Qué limitación tiene el sistema batch que el online resuelve, y qué cuesta resolverla?**

El sistema por lotes no puede responder a casos nuevos ni usar lo que acaba de pasar, solo a lo que ya calculó. El sistema en línea lo resuelve, pero cuesta mantener un servicio prendido todo el tiempo, que responda rápido y que tenga las features listas en el momento.

## Pregunta de apertura

La app de taxis usa dos modelos: uno estima la tarifa antes de pedir el viaje, otro decide si un pago es fraude. ¿Alguno de los dos se podría calcular una vez por noche para todos los casos posibles? ¿Cuál tiene que responder en el momento, y en cuánto tiempo?

La tarifa se podría calcular de noche para las combinaciones de zonas y horas. Aunque la distancia exacta cambia en cada viaje. El fraude tiene que responder en el momento del pago y en menos de un segundo. Depende de datos que solo existen en ese instante como los intentos fallidos o si la tarjeta es nueva.

## Ejercicio 1: la tarifa de los viajes programados, por lotes

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). La app permite reservar un viaje para el día siguiente. Cada noche, [`predecir_lote.py`](./starter/ejercicio1/predecir_lote.py) estima la tarifa de los 60 viajes reservados en [`viajes_programados.csv`](./starter/ejercicio1/viajes_programados.csv) con la red neuronal que elegiste en la Semana 11, y deja las estimaciones en una tabla que la app lee por la mañana. [`test_predecir_lote.py`](./starter/ejercicio1/test_predecir_lote.py) tiene sus pruebas. Los 5 `TODO`: cargar el modelo, estimar, armar la tabla de salida y dos pruebas.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python predecir_lote.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** sin resolver, `predecir_lote.py` escribe una tabla con una sola columna, y `pytest` dice `1 failed, 2 passed`. ¿Cómo pueden pasar dos pruebas si el script no estima ninguna tarifa?

Las dos que pasan son las de los TODO 4 y 5. Todavía no tienen ningún assert y una prueba sin assert pasa siempre. La única que falla es la que revisa las columnas de salida.

**Respuesta 2 (TODO 1 y 2):** 4 de los 60 viajes no tienen pasajeros y 2 no tienen método de pago. ¿Esperas que el script falle en esos viajes, que los salte, o que les estime una tarifa? ¿Por qué?

Espero que les estime una tarifa. La preparación imputa los pasajeros con la mediana y el método de pago con el más frecuente. Así ningún viaje se queda sin tarifa y la app tiene algo que mostrar por la mañana.

**Respuesta 3 (TODO 3):** todas las filas de la tabla llevan la misma `version_modelo`. ¿Para qué guardarla en cada fila?

Para saber qué modelo calculó cada tarifa. Si mañana se reentrena y alguien reclama por una tarifa de hoy se puede ver con qué versión salió. La tabla también puede juntar filas de varias noches con modelos distintos.

**Respuesta 4 (TODO 4 y 5):** antes de escribir las dos pruebas, ¿qué cambio en `predecir_lote.py` haría fallar la del `TODO 4`? ¿Y la del `TODO 5`?

La del TODO 4 falla si el script salta viajes o los cambia de orden. Por ejemplo si quitara los viajes sin pasajeros o si ordenara la tabla por tarifa. La del TODO 5 falla si algún viaje queda sin tarifa o si la versión no va en cada fila. Por ejemplo si se quitara la imputación de la preparación.

**Lo que mostró el lote:**

La versión del modelo es 885b83b3337a. La tarifa más baja es 4.67 dólares y la más alta 70.26. Los cuatro viajes sin pasajeros sí recibieron tarifa: el 90023 tiene 33.94 y el 90024 tiene 29.88. El 90025 tiene 25.80 y el 90048 tiene 17.58.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la cola de revisión de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Cada madrugada, [`puntuar_pagos.py`](./starter/ejercicio2/puntuar_pagos.py) calcula la probabilidad de fraude de los 300 pagos de ayer ([`pagos_ayer.csv`](./starter/ejercicio2/pagos_ayer.csv)) con el gradient boosting de la Semana 11, y arma la cola de revisión manual con los pagos que alcanzan el umbral de 0.10 que elegiste ese día. Mismo esqueleto del Ejercicio 1: los pasos 1 a 3 tienen `TODO`; el paso 4 (la cola) y el paso 5 (las pruebas de [`test_puntuar_pagos.py`](./starter/ejercicio2/test_puntuar_pagos.py)) solo tienen un comentario que dice qué hacer. Primero `python entrenar_fraude.py`; después resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`.

**Respuesta 1:** ¿cuántos pagos quedaron en la cola de revisión? ¿Cuántos fraudes esperarías encontrar en los 300 pagos, si la proporción es la de la Semana 11?

Quedaron 26 pagos en la cola. En la Semana 11 había 295 fraudes en 6000 pagos. Eso es un 4.9% y en 300 pagos serían unos 15 fraudes. La cola tiene más pagos que fraudes porque el umbral es bajo y prefiere revisar de más para no dejar pasar fraudes.

**Respuesta 2:** este modelo corre por lotes, una vez al día. ¿Qué pierde la empresa por no evaluar cada pago en el momento en que ocurre? ¿Qué tendría que pasar con la revisión para que eso importe?

Pierde la oportunidad de frenar el fraude antes de que se cobre. Cuando el equipo revisa al otro día el viaje ya se hizo y el cobro ya pasó. Eso importa si la revisión pudiera bloquear el pago o pedir otra tarjeta en ese momento. Si la revisión igual es manual y tarda horas no se gana mucho.

**Respuesta 3:** la prueba de la cola de revisión arma su propia tabla de cuatro pagos con probabilidades escritas a mano, en vez de usar el modelo. ¿Qué gana la prueba con eso?

Sabe de antemano qué resultado esperar. Prueba solo la regla del umbral y el orden sin depender del modelo. Si el modelo cambia la prueba sigue igual. Si falla es porque la cola está mal y no porque el modelo dio otros números.

**Si terminas antes:** sube `UMBRAL` a 0.50 y vuelve a correr `puntuar_pagos.py`. ¿Cuántos pagos quedan en la cola? ¿Siguen pasando todas las pruebas? ¿Por qué?

Quedan 13 pagos en la cola. Las cuatro pruebas siguen pasando. Ninguna prueba usa la constante UMBRAL. La prueba de la cola le pasa 0.10 escrito a mano y las demás no usan umbral.

## Ejercicio 3: el despliegue y las pruebas de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

Mi proyecto es Ecobici con la muestra de un mes (agosto 2026). La página de despliegue está en [proyecto/despliegue.md](./proyecto/despliegue.md). La preparación está en [proyecto/pipeline_proyecto.py](./proyecto/pipeline_proyecto.py) y sus tres pruebas en [proyecto/test_pipeline_proyecto.py](./proyecto/test_pipeline_proyecto.py). Se corren desde la carpeta proyecto con pytest -v.

### Entregable 1: `docs/despliegue.md`

Una página que diga si tu modelo se sirve por lotes o en línea, y por qué:

- Qué decisión habilita la predicción, quién la usa y cuánto tiempo puede esperar por ella (un número: milisegundos, horas, un día).
- Cuántos casos distintos hay que predecir, y si se conocen de antemano.
- Qué datos necesitan tus features en el momento de predecir, y si están disponibles en ese momento.
- Qué se pierde con el patrón que descartas.

### Entregable 2: las primeras pruebas de tu proyecto

Un archivo `psets/proyecto/modelado/test_pipeline_proyecto.py` con al menos tres pruebas sobre tu `pipeline_proyecto.py`, cada una con al menos un `assert`. Las pruebas arman sus propios datos (un `DataFrame` de pocas filas escrito a mano), no leen tu archivo de `data/`: en GitHub Actions ese archivo no existe. Ideas de qué probar: que la columna objetivo no está entre las que recibe el modelo; que una feature calculada da el valor que sabes calcular a mano; que una feature que mira hacia atrás en el tiempo no usa una fila del futuro; que la preparación acepta una categoría que no vio al entrenar.

Comprueba desde la raíz de tu fork que pasan, con el mismo comando que va a usar GitHub:

```
pytest psets/proyecto -v
```

### Entregable 3: la integración continua de tu fork

El archivo [`.github/workflows/pruebas.yml`](../../.github/workflows/pruebas.yml) le pide a GitHub que, en cada push, cree una máquina limpia, instale `requirements.txt` y corra `pytest psets/proyecto`. En tu fork viene apagado: en la página de tu fork, pestaña **Actions**, presiona "I understand my workflows, go ahead and enable them". Haz push de tus pruebas y espera la marca verde junto a tu commit.

**Pega el enlace a la ejecución de GitHub Actions donde pasan tus pruebas:**

_(tu respuesta)_

**¿Qué patrón elegiste para tu proyecto, y qué número de latencia lo decide?**

Por lotes cada 15 minutos. Lo decide lo que tarda el camión de rebalanceo en llegar a una estación. Son entre 20 y 40 minutos. Una predicción que llega hasta 15 minutos tarde todavía sirve para mandar el camión a tiempo.

**Rompe a propósito una de tus pruebas (cambia un valor esperado), haz push y mira qué pasa en GitHub. Después arréglala. ¿Qué te dijo GitHub, y dónde lo viste?**

_(tu respuesta)_

## Antes de la próxima sesión

**Lectura:** ["Journey to Full-Stack Data Scientist: Model Deployment"](https://towardsdatascience.com/journey-to-full-stack-data-scientist-model-deployment-f385f244ec67/), Towards Data Science.

Hoy la app lee las tarifas de una tabla calculada de noche. Pero cuando un pasajero escribe un destino que no estaba reservado, no hay ninguna fila que leer. ¿Qué tendría que existir para que la app le pregunte al modelo en ese momento, y qué le mandaría?

Tendría que existir un servicio en línea con una API que tenga el modelo cargado. La app le mandaría los datos del viaje en ese momento. Serían la fecha y hora y las zonas de origen y destino. También la distancia y los pasajeros y el método de pago. El servicio calcularía las features igual que en el entrenamiento y respondería la tarifa en milisegundos.
