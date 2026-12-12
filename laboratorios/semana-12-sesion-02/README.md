# Semana 12, Sesión 2: Despliegue de modelos como servicio de predicción

> Objetivo de la sesión: exponer el modelo entrenado de tu proyecto como un servicio de predicción mediante una API, empaquetado en un contenedor, con pruebas de su contrato de entrada y salida.

**Lectura previa de esta sesión:** ["Journey to Full-Stack Data Scientist: Model Deployment"](https://towardsdatascience.com/journey-to-full-stack-data-scientist-model-deployment-f385f244ec67/), Towards Data Science.

**Referencia de esta sesión:** [Machine Learning Zoomcamp, Módulo 5 (DataTalksClub)](https://github.com/DataTalksClub/machine-learning-zoomcamp).

## Requisitos antes de esta sesión

Nada nuevo que instalar: FastAPI y uvicorn ya llegaron con el contenedor reconstruido la sesión pasada. Los laboratorios de hoy son scripts y un `Dockerfile`. El servicio escucha en el puerto 8000: cuando lo levantes, aparece en la pestaña **Ports** como "Servicio de predicción (Semana 12)", y su documentación interactiva queda en la ruta `/docs` de ese puerto.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué pasos separan un modelo entrenado en un notebook de un modelo que otra aplicación puede usar?**

Guardar el modelo entrenado en un archivo, escribir un servicio que lo cargue y reciba peticiones, definir qué datos recibe y qué responde, probarlo, y empaquetarlo en un contenedor para que corra igual en cualquier máquina.

**¿Para qué usa el artículo un contenedor, si el servicio ya corre en la máquina de quien lo escribió?**

Para que corra igual en cualquier lado. El contenedor lleva adentro las mismas versiones de Python y de las librerías, así no pasa que funcione en una máquina y falle en el servidor por una versión distinta.

## Pregunta de apertura

La sesión pasada, la app leía las tarifas de una tabla calculada de noche. Cuando un pasajero escribe un destino que no estaba reservado, no hay ninguna fila que leer. ¿Qué tendría que existir para que la app le pregunte al modelo en ese momento, y qué le mandaría?

Tendría que existir un servicio en línea con el modelo cargado, que reciba una petición y responda la tarifa al instante. La app le mandaría lo que sabe del viaje: la fecha y hora, las zonas de origen y destino, la distancia, los pasajeros y el método de pago.

## Ejercicio 1: la tarifa, como servicio

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`servicio.py`](./starter/ejercicio1/servicio.py) es una API de FastAPI con dos rutas: `/salud`, que dice si el servicio está vivo y tiene su modelo, y `/predecir`, que recibe un viaje como JSON y devuelve la tarifa estimada. El viaje llega como lo conoce la app (fecha y hora, zonas, distancia, pasajeros, método de pago), y [`features_taxis.py`](./starter/ejercicio1/features_taxis.py) calcula el resto de las features igual que se calcularon para entrenar. [`test_servicio.py`](./starter/ejercicio1/test_servicio.py) prueba la API sin levantarla, y el [`Dockerfile`](./starter/ejercicio1/Dockerfile) la empaqueta. Los 5 `TODO`: el esquema de entrada, la predicción, dos pruebas y el comando del contenedor.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
pytest -v
uvicorn servicio:app --port 8000
```

Con el servicio levantado, abre el puerto 8000 desde la pestaña **Ports**, agrega `/docs` a la dirección y prueba `/predecir` con **Try it out**. También desde otra terminal:

```
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{"fecha_hora_inicio": "2026-11-05 08:30", "zona_origen": "Midtown", "zona_destino": "JFK Airport", "distancia_km": 26.4, "pasajeros": 2, "metodo_pago": "tarjeta"}'
```

**Respuesta 1 (antes de los TODO):** sin resolver, `/salud` dice que el modelo está cargado, `/predecir` responde 200 y `pytest` dice `3 passed`. ¿Qué de esa salida debería preocuparte?

Que todo diga que está bien aunque el servicio no estima nada. Responde siempre 0 sin usar el modelo, y las pruebas pasan porque todavía no revisan la respuesta. Que el servicio esté vivo no quiere decir que funcione bien.

**Respuesta 2 (TODO 1):** con el esquema completo, ¿qué esperas que responda el servicio a un viaje sin `distancia_km`? ¿Y a uno sin `zona_origen`?

Al viaje sin distancia le estima una tarifa igual, porque la distancia puede llegar vacía y la preparación la rellena con la mediana. Al viaje sin zona de origen lo rechaza con un error 422, porque la zona es obligatoria.

**Respuesta 3 (TODO 2):** el modelo se entrenó con `hora_sin`, `hora_cos` y `es_hora_pico`, pero la app manda solo la fecha y hora. ¿Qué pasaría si el servicio calculara `es_hora_pico` con otras horas que las del entrenamiento?

El modelo recibiría una columna que significa otra cosa. Por ejemplo, un viaje a las 10 marcado como hora pico cobraría como si hubiera tráfico. No daría ningún error, solo tarifas equivocadas sin que nadie lo note. Por eso el servicio usa las mismas funciones de features_taxis.py que el entrenamiento.

**Respuesta 4 (TODO 3 y 4):** el código 422 del viaje sin zona de origen, ¿lo produce tu código o FastAPI? ¿La petición llega al modelo?

Lo produce FastAPI. Revisa el JSON contra el esquema del viaje antes de llamar a la función, ve que falta la zona de origen y responde 422. La petición nunca llega al modelo.

**Respuesta 5 (TODO 5):** construye y corre la imagen con el `CMD` sin resolver (`docker build -t servicio-tarifa .` y `docker run -p 8000:8000 servicio-tarifa`). El log dice que uvicorn está corriendo, pero `curl localhost:8000/salud` falla. ¿Por qué?

Sin la opción host, uvicorn escucha solo en 127.0.0.1 dentro del contenedor, o sea que solo acepta peticiones que vienen del mismo contenedor. La petición desde afuera llega por el puerto 8000 pero nadie la atiende. Con host 0.0.0.0 escucha en todas las interfaces y ya responde.

**Lo que respondió el servicio:**

El viaje de Midtown al aeropuerto recibió una tarifa de 70.39 dólares. El viaje sin zona de origen recibió un código 422 con esta respuesta:

```
{"detail":[{"type":"missing","loc":["body","zona_origen"],"msg":"Field required","input":{"fecha_hora_inicio":"2026-11-05 08:30","zona_destino":"JFK Airport","distancia_km":26.4,"pasajeros":2,"metodo_pago":"tarjeta"}}]}
```

Las 3 pruebas pasan y el mismo viaje sin distancia recibió 68.56.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en el momento del pago

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). La sesión pasada, los pagos se revisaban al día siguiente. Ahora la empresa quiere decidir en el momento del cobro si un pago va a revisión. [`servicio_fraude.py`](./starter/ejercicio2/servicio_fraude.py) expone el mismo gradient boosting en `/evaluar_pago`, que devuelve la probabilidad de fraude y la decisión. Mismo esqueleto del Ejercicio 1: los pasos 1 a 3 tienen `TODO` (el esquema, la probabilidad y la prueba del pago válido); el paso 4 (la decisión con el umbral) y el paso 5 (la prueba del pago sin monto) solo tienen un comentario. El `Dockerfile` ya está completo. Primero `python entrenar_fraude.py`; después resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`.

**Respuesta 1:** levanta el servicio y evalúa dos pagos: uno de madrugada, por app, con tarjeta nueva, dos intentos fallidos y ningún viaje previo; otro de la tarde, con tarjeta conocida y 22 viajes previos. ¿Qué probabilidad y qué decisión recibió cada uno?

El pago de madrugada recibió una probabilidad de 0.9997 y va a revisión. El pago de la tarde recibió 0.0193 y no va a revisión. Las 3 pruebas pasan y las comprobaciones dicen OK.

**Respuesta 2:** el servicio devuelve la decisión (`revisar`) además de la probabilidad. ¿Qué gana la app con eso? ¿Qué tendría que cambiar si la empresa decide mañana que el umbral es 0.20?

La app no tiene que saber nada del umbral ni repetir la regla, solo lee si hay que revisar o no. Así la decisión vive en un solo lugar. Si el umbral pasa a 0.20 basta con cambiar la constante UMBRAL del servicio y volver a desplegarlo, sin tocar la app.

**Respuesta 3:** el mismo pago, evaluado por este servicio y por el lote de la sesión pasada, ¿da la misma probabilidad? ¿Qué tiene que ser igual en los dos para que así sea?

Sí, si los dos usan el mismo modelo entrenado y preparan el pago con las mismas funciones. Tiene que ser igual el modelo, las features que se calculan, como el monto por kilómetro y la hora, y las columnas en el mismo orden.

**Si terminas antes:** manda a `/evaluar_pago` un pago con `"monto": "cuarenta"`. ¿Qué responde el servicio, y qué línea de `servicio_fraude.py` produce esa respuesta?

Responde un error 422 que dice que monto tiene que ser un número válido. Lo produce la línea `monto: float` del esquema Pago, porque FastAPI intenta leer cuarenta como número y no puede.

## Ejercicio 3: el servicio de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el modelo final que registraste en MLflow (Semana 11). Esta vez no hay plantilla. Aunque tu proyecto se despliegue por lotes, el servicio también se construye: es la forma en que otro sistema (tu propio lote, un tablero, otra aplicación) le pide una predicción a tu modelo.

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026). Lo hice en [proyecto/](./proyecto/), con la preparación en proyecto/modelado y el servicio en proyecto/servicio. Cómo correrlo está en [proyecto/README.md](./proyecto/README.md). Las 3 pruebas pasan.

### Entregable 1: el servicio, en `psets/proyecto/servicio/`

- Un script que exporte tu modelo final desde MLflow a `servicio/modelo.joblib` (`mlflow.sklearn.load_model("runs:/<run_id>/modelo")` y `joblib.dump`). El archivo no se sube: se regenera con ese script.
- `servicio/api.py`, con `/salud` y una ruta de predicción. El esquema de entrada recibe los datos como los conoce quien llama, y el servicio calcula las features con las mismas funciones de tu `modelado/pipeline_proyecto.py`, importadas desde ahí (`from modelado.pipeline_proyecto import ...`), no copiadas.
- `servicio/Dockerfile` y `servicio/requirements.txt`, con la misma versión de scikit-learn con que entrenaste. La imagen se construye desde `psets/proyecto/`, porque necesita `modelado/` además de `servicio/`: `docker build -f servicio/Dockerfile -t <tu-servicio> .`

El servicio corre desde `psets/proyecto/`: `uvicorn servicio.api:app --port 8000`. El archivo [`psets/proyecto/conftest.py`](../../psets/proyecto/conftest.py) hace que las pruebas también encuentren `modelado/` desde ahí.

### Entregable 2: `servicio/test_api.py`

Al menos tres pruebas con `TestClient`: `/salud`, una predicción válida con un modelo de prueba (no tu `modelo.joblib`, que no existe en GitHub Actions) y una entrada inválida que recibe 422. El workflow de la sesión pasada ya corre todo lo que hay en `psets/proyecto`: en tu próximo push, GitHub corre también estas pruebas.

### Entregable 3: respuestas

En `proyecto/README.md`, agrega la sección **Cómo correr el servicio**: cómo se exporta el modelo, cómo se construye y se levanta el contenedor, y un ejemplo de petición con su respuesta.

**¿Qué datos recibe tu servicio, y cuáles de tus features calcula él mismo? ¿Cómo sabes que las calcula igual que en el entrenamiento?**

Recibe lo que se sabe de una estación al cerrar una franja: la hora, las salidas y llegadas, las salidas de la última hora, de ayer y de la semana pasada, la capacidad, la ubicación y el tipo de día. El servicio calcula es_pico_laboral y salidas_historicas. Sé que las calcula igual porque importa la misma función agregar_features de modelado/pipeline_proyecto.py que se usó para entrenar, no una copia.

**Pega una petición a tu servicio corriendo en el contenedor, y su respuesta:**

```
curl -X POST localhost:8000/predecir -H "Content-Type: application/json" -d '{"hora": 8, "salidas": 3, "llegadas": 1, "salidas_lag_15m": 2, "salidas_ultima_hora": 9, "llegadas_ultima_hora": 4, "salidas_mismo_momento_ayer": 4, "salidas_mismo_momento_semana_pasada": 6, "capacidad_actual": 23, "latitud": 19.43, "longitud": -99.16, "es_fin_de_semana": false, "es_feriado": false, "es_hora_pico": true, "es_dia_laboral": true, "es_estacion_doble": false, "periodo_del_dia": "Manana", "tamano": "Mediana (20-34)"}'
```

```
{"salidas_estimadas":7.61}
```

## Antes de la próxima sesión

**Lectura:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

Tu servicio carga `modelo.joblib`, el archivo que exportaste hoy. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

Con solo el archivo no lo sabría, porque se reemplaza y no dice de qué corrida salió. Habría que guardar la versión del modelo y devolverla con cada predicción. Para volver al anterior necesitaría tenerlo guardado en un registro de modelos, por ejemplo en MLflow, y exportar esa versión otra vez.
