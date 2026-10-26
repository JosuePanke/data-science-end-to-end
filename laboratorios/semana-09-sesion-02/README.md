# Semana 9, Sesión 2: Pipeline reproducible de features

> Objetivo de la sesión: construir un pipeline de transformación reproducible con scikit-learn (imputación, codificación, escalado) para el dataset de tu proyecto, que evite la fuga de información entre entrenamiento y validación.

**Lectura previa de esta sesión:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

**Referencia de esta sesión:** [Pipelines and composite estimators (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/compose.html).

## Requisitos antes de esta sesión

Instala scikit-learn:

```
pip install scikit-learn
```

Verifica con:

```
python3 -c "import sklearn; print(sklearn.__version__)"
```

Este laboratorio usa `sparse_output=False` en `OneHotEncoder`, disponible desde scikit-learn 1.2. Si tu versión es anterior, actualízala con `pip install --upgrade scikit-learn`.

Ten a mano el script de features de tu proyecto de la sesión pasada.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la fuga de información, y por qué un modelo con fuga puede verse excelente en la evaluación y fallar en producción?**

_(tu respuesta)_

**El artículo describe varias formas en que se produce una fuga. ¿Cuál de ellas viste la sesión pasada con la duración del viaje?**

_(tu respuesta)_

## Pregunta de apertura

Para escalar la distancia, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

Solo con los de entrenamiento. Si uso todos, la media ya trae información de los viajes de prueba y el modelo se evalúa con datos que de alguna forma ya vio. En este dataset la diferencia es pequeña, la media de la distancia es 8.52 km con todos y 8.56 con entrenamiento, pero la idea es que la prueba se parezca a datos nuevos de verdad.

## Ejercicio 1: encontrar y corregir la fuga

Enunciado: [`starter/viajes_features.csv`](./starter/viajes_features.csv) tiene los viajes de taxi con las features de la sesión pasada, sin los errores confirmados, y con la distancia 0 y los 0 pasajeros marcados como faltantes. Un compañero imputa y escala la distancia y los pasajeros con todo el dataset, después divide en entrenamiento y prueba, y entrena una regresión lineal. El código está en la diapositiva.

**Respuesta 1, antes de ver la solución:** ¿en qué línea entra el conjunto de prueba al entrenamiento?

En la línea donde se imputa y se escala con todo el dataset, antes de dividir. Ahí la mediana para rellenar y la media y la desviación para escalar se calculan también con los viajes de prueba.

**Respuesta 2:** ¿cuánto esperas que cambie el error absoluto medio en prueba al corregir la fuga? Si casi no cambia, ¿significa que no había fuga?

Espero que cambie muy poco, porque una mediana o una media no se mueven mucho al quitar el 20 % de los viajes. Y así fue, el error pasó de 2.5276 a 2.5274. Que casi no cambie no quiere decir que no había fuga. La fuga está en el procedimiento, y aquí tuvo poco efecto, pero con otros datos o con transformaciones más fuertes puede hacer que el modelo se vea mejor de lo que es.

**La formulación completa, tal como la resuelvo yo:**

El script [starter/corregir_fuga.py](./starter/corregir_fuga.py) se corre con docker compose run --rm --build python-app. Primero hace la versión con fuga, que imputa y escala con todos los viajes y después divide. Luego hace la versión corregida, que divide primero y arma un Pipeline con imputación y escalado que aprende solo con entrenamiento y después transforma la prueba.

Lo que mostró: 2975 viajes, con 25 distancias y 138 pasajeros vacíos. El error absoluto medio en prueba es 2.5276 con fuga y 2.5274 sin fuga. La mediana de la distancia es 6.93 con todos y 6.94 solo con entrenamiento.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el pipeline completo

Solo o en pareja. Parte de la plantilla [`plantilla-ejercicio2/pipeline_completo.py`](./plantilla-ejercicio2/pipeline_completo.py) y córrela desde su carpeta. Completa los 5 `TODO`: división, `ColumnTransformer` con tres grupos de columnas, `fit` solo con entrenamiento, verificación de las medianas, y un viaje desde una zona que el entrenamiento nunca vio.

Se corre con docker compose run --rm ejercicio2.

**Respuesta 1:** ¿cuántas columnas quedan después de preparar los datos? Explica de dónde sale ese número a partir de los tres grupos de columnas.

Quedan 25 columnas. Las 2 numéricas siguen siendo 2. Las categóricas se vuelven 18, porque zona de origen tiene 8 zonas, zona de destino otras 8 y método de pago 2. Las 5 que ya estaban listas pasan igual. 2 más 18 más 5 da 25.

**Respuesta 2:** ¿las medianas que aprendió el imputador coinciden con las de entrenamiento o con las de todo el dataset? ¿Qué demuestra eso?

Coinciden con las de entrenamiento. El imputador aprendió 6.94 km y 1 pasajero, igual que entrenamiento, mientras que con todo el dataset la distancia da 6.93. Eso demuestra que el pipeline solo aprendió de entrenamiento y que la prueba no se metió.

**Respuesta 3:** ¿qué le pasa al viaje desde el Bronx? ¿Qué habría pasado con `pd.get_dummies` aplicado por separado a ese viaje?

El Bronx no estaba en entrenamiento, así que todas las columnas de zona de origen quedan en 0 y el viaje sigue teniendo las mismas 25 columnas, sin error. Con get_dummies por separado saldrían solo 10 columnas, con una columna zona_origen_Bronx que el modelo nunca vio y faltarían todas las demás, así que el modelo no podría usarlo.

## Ejercicio 3: el pipeline de tu proyecto

Usa tu archivo con las 2 features de la sesión pasada y la plantilla [`plantilla-pipeline/pipeline_proyecto.py`](./plantilla-pipeline/pipeline_proyecto.py).

Mi proyecto es el PSet2 Ecobici. Uso la misma muestra de un mes (agosto 2026) de la Semana 8 y agrego en el script las 2 features de la sesión pasada. Se corre con docker compose run --rm ejercicio3.

### Paso 1: clasifica tus columnas (5 minutos)

Escribe qué columnas son numéricas, cuáles categóricas y cuáles ya están listas, y cuál es el objetivo. Deja fuera toda columna que no exista al momento de predecir.

El objetivo es y_salidas_prox_60m, las salidas de la estación en los próximos 60 minutos.

Numéricas: salidas de los últimos 15 minutos, salidas de la última hora, salidas_historicas y capacidad de la estación.

Categóricas: tamaño de la estación y periodo del día.

Ya listas: la hora como ciclo (seno y coseno), si es día laboral y es_pico_laboral.

Dejo fuera las demás columnas que empiezan con y, porque son del futuro, y las de disponibilidad de bicis porque están vacías en este mes.

### Paso 2: decide cómo dividir (5 minutos)

¿Tu modelo predice el futuro a partir de filas con fecha? Si sí, divide por fecha; si no, al azar. Justifica.

Divido por fecha. El modelo va a predecir lo que pasa más adelante, así que entreno con los días del 1 al 24 de agosto y pruebo con los del 25 al 31. Si dividiera al azar, el modelo vería franjas del mismo día y de la misma estación en entrenamiento y en prueba, y el resultado se vería mejor de lo que es.

### Paso 3: construye y corre el pipeline (15 minutos)

Completa la plantilla y córrela. Anota la forma de los conjuntos de entrenamiento y prueba ya preparados, y la lista de columnas que produce.

Entrenamiento queda con 154 878 filas y prueba con 45 051, las dos con 16 columnas. Son 4 numéricas, 3 de tamaño (chica, mediana y grande), 5 de periodo del día (madrugada, mañana, mediodía, tarde y noche) y 4 que ya estaban listas.

Las columnas son salidas_lag_15m, salidas_ultima_hora, salidas_historicas, capacidad_actual, tamano Chica, tamano Grande, tamano Mediana, periodo Madrugada, periodo Manana, periodo Mediodia, periodo Noche, periodo Tarde, hora_sin, hora_cos, es_dia_laboral y es_pico_laboral.

## Antes de la próxima sesión

**Lectura:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

Se está sobreajustando. Aprendió de memoria los datos de entrenamiento, incluso el ruido, y no sabe responder bien con datos nuevos. Entre los dos modelos conviene el que tenga menor error en prueba, no en entrenamiento.
