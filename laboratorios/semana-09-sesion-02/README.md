# Semana 9, Sesión 2: Pipeline reproducible de features

> Objetivo de la sesión: construir un pipeline de transformación reproducible con scikit-learn (imputación, codificación, escalado) para el dataset de tu proyecto, que evite la fuga de información entre entrenamiento y validación.

**Lectura previa de esta sesión:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

**Referencia de esta sesión:** [Pipelines and composite estimators (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/compose.html).

## Requisitos antes de esta sesión

scikit-learn ya viene en el Codespace. En tu laptop, instálalo con `pip install -r requirements.txt` desde la raíz del repositorio. Verifica con:

```
python3 -c "import sklearn; print(sklearn.__version__)"
```

Este laboratorio usa `sparse_output=False` en `OneHotEncoder`, disponible desde scikit-learn 1.2. El `requirements.txt` del repositorio ya fija una versión posterior.

Ten a mano tu notebook de features de la sesión pasada. Los tres ejercicios de hoy son scripts, no notebooks: un pipeline de preparación es código de producción, que tiene que correr igual cada vez y que otros archivos importan. En el Ejercicio 3, la preparación de tu proyecto pasa del notebook donde la probaste a ese script.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la fuga de información, y por qué un modelo con fuga puede verse excelente en la evaluación y fallar en producción?**

Es cuando el modelo usa al entrenar información que no va a tener cuando se use de verdad, ya sea del futuro o del conjunto de prueba. En la evaluación se ve excelente porque esa información le da la respuesta casi hecha. En producción esa información no existe, así que el modelo se equivoca mucho más.

**El artículo describe varias formas en que se produce una fuga. ¿Cuál de ellas viste la sesión pasada con la duración del viaje?**

Usar una variable que solo se conoce después de lo que se quiere predecir. La duración se sabe cuando el viaje termina, y la tarifa se tiene que estimar al pedir el taxi, antes de que empiece.

## Pregunta de apertura

Para escalar la distancia, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

Solo con los de entrenamiento. Si uso todos, la media ya trae información de los viajes de prueba y el modelo se evalúa con datos que de alguna forma ya vio. El resultado se vería mejor de lo que es en realidad.

## Ejercicio 1: encontrar y corregir la fuga

Archivo: [`starter/ejercicio1_fuga.py`](./starter/ejercicio1_fuga.py), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv): los viajes de taxi con las features de la sesión pasada, sin los errores confirmados, y con la distancia 0 y los 0 pasajeros marcados como faltantes. La primera parte del script es el código de un compañero: imputa y escala la distancia y los pasajeros con todo el dataset, después divide en entrenamiento y prueba, y entrena una regresión lineal. La segunda parte es la versión correcta, con 3 `TODO`. Córrelo una vez antes de tocar nada:

```
cd laboratorios/semana-09-sesion-02/starter
python3 ejercicio1_fuga.py
```

**Respuesta 1, antes de ver la solución:** en la versión del compañero, ¿en qué línea entra el conjunto de prueba al entrenamiento? ¿Qué número de la salida lo delata?

En la línea que imputa y escala con todo X, antes de dividir. Ahí la mediana, la media y la desviación se calculan también con los viajes de prueba. Lo delata que el escalador vio 2975 filas, que son todos los viajes, cuando entrenamiento tiene solo 2380.

**Respuesta 2 (TODO 1 y 3):** sin resolver, la versión correcta dice que tiene 2975 filas de prueba. ¿Qué está midiendo ese error, si prueba y entrenamiento son las mismas filas?

Mide qué tan bien el modelo repite datos que ya vio, o sea el error de entrenamiento. No dice nada de cómo le va con viajes nuevos.

**Respuesta 3:** ¿cuánto esperas que cambie el error absoluto medio en prueba al corregir la fuga? Si casi no cambia, ¿significa que no había fuga?

Espero que cambie muy poco, porque una mediana o una media no se mueven mucho al quitar el 20 % de los viajes. Que casi no cambie no quiere decir que no había fuga. La fuga está en el procedimiento, y con otros datos o con otras transformaciones puede hacer que el modelo se vea mejor de lo que es.

**Lo que confirmó la salida, TODO por TODO:**

El script se corre con python3 ejercicio1_fuga.py desde la carpeta starter. El escalador del compañero vio 2975 filas y usó una media de distancia de 8.5034. El de la versión correcta vio 2380 filas y usó 8.5576. El error absoluto medio en prueba fue 2.5375 con fuga y 2.5373 sin fuga, casi igual.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el pipeline completo

Solo o en pareja. Archivo: [`starter/ejercicio2_pipeline.py`](./starter/ejercicio2_pipeline.py), sobre el mismo `viajes_features.csv`. Completa los 5 `TODO`: división, `ColumnTransformer` con tres grupos de columnas, `fit` solo con entrenamiento, verificación de las medianas, y un viaje desde una zona que el entrenamiento nunca vio. Al final, el script imprime una comprobación por TODO: complétalos hasta que todas digan `OK`.

```
python3 ejercicio2_pipeline.py
```

**Respuesta 1:** ¿cuántas columnas quedan después de preparar los datos? Explica de dónde sale ese número a partir de los tres grupos de columnas.

Quedan 25 columnas. Las 2 numéricas siguen siendo 2. Las categóricas se vuelven 18, porque zona de origen tiene 8 zonas, zona de destino otras 8 y método de pago 2. Las 5 que ya estaban listas pasan igual. 2 más 18 más 5 da 25.

**Respuesta 2:** ¿las medianas que aprendió el imputador coinciden con las de entrenamiento o con las de todo el dataset? ¿Qué demuestra eso?

Coinciden con las de entrenamiento. El imputador aprendió 6.94 km y 1 pasajero, igual que entrenamiento, mientras que con todo el dataset la distancia da 6.93. Eso demuestra que el pipeline solo aprendió de entrenamiento y que la prueba no se metió.

**Respuesta 3:** ¿qué le pasa al viaje desde el Bronx? ¿Qué habría pasado con `pd.get_dummies` aplicado por separado a ese viaje?

El Bronx no estaba en entrenamiento, así que todas las columnas de zona de origen quedan en 0 y el viaje sigue teniendo las mismas 25 columnas, sin error. Con get_dummies por separado saldrían solo 10 columnas, con una columna zona_origen_Bronx que el modelo nunca vio y faltarían todas las demás, así que el modelo no podría usarlo.

## Ejercicio 3: el pipeline de tu proyecto, como script

Copia la plantilla [`plantilla-pipeline/pipeline_proyecto.py`](./plantilla-pipeline/pipeline_proyecto.py) a `psets/proyecto/modelado/`, al lado de tu notebook de features. Desde la próxima sesión, tus notebooks de modelos importan este archivo en vez de copiar su código:

```python
from pipeline_proyecto import cargar_y_dividir, construir_preparacion
```

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026). Completé la plantilla en [plantilla-pipeline/pipeline_proyecto.py](./plantilla-pipeline/pipeline_proyecto.py), que lee la muestra de la Semana 8. Es el mismo archivo que usan las semanas siguientes.

### Paso 1: pasa tus features a `agregar_features` (5 minutos)

Copia de tu notebook de la sesión pasada solo las líneas que construyen tus 2 features, dentro de la función `agregar_features`. Sin gráficos, sin `print` y sin las celdas que usaste para probar ideas: esas se quedan en el notebook, como evidencia de por qué elegiste cada feature.

### Paso 2: clasifica tus columnas (5 minutos)

Escribe qué columnas son numéricas, cuáles categóricas y cuáles ya están listas, y cuál es el objetivo. Deja fuera toda columna que no exista al momento de predecir.

El objetivo es y_salidas_prox_60m, las salidas de la estación en la próxima hora.

Numéricas: la hora, las salidas y llegadas de la franja, las salidas de los últimos 15 minutos, las salidas y llegadas de la última hora, las salidas de ayer y de la semana pasada a la misma hora, salidas_historicas, la capacidad, la latitud y la longitud.

Categóricas: el periodo del día y el tamaño de la estación.

Ya listas: si es fin de semana, si es feriado, si es hora pico, es_pico_laboral y si es estación doble.

Dejo fuera las demás columnas que empiezan con y, porque son del futuro, y las de disponibilidad de bicis porque están vacías en este mes.

### Paso 3: decide cómo dividir (5 minutos)

¿Tu modelo predice el futuro a partir de filas con fecha? Si sí, divide por fecha dentro de `cargar_y_dividir`; si no, al azar. Justifica.

Divido por fecha. El modelo predice lo que va a pasar en la próxima hora, así que entreno con los días del 1 al 24 de agosto y pruebo con los del 25 al 31. Si dividiera al azar, el modelo vería franjas del mismo día en entrenamiento y en prueba, y el resultado se vería mejor de lo que es.

### Paso 4: corre el script (10 minutos)

Desde una terminal, en `psets/proyecto/modelado/`:

```
python3 pipeline_proyecto.py
```

Si corre de principio a fin en una terminal nueva, sin el notebook abierto, otro código ya lo puede importar. Anota la forma de los conjuntos de entrenamiento y prueba ya preparados, y la lista de columnas que produce.

Entrenamiento queda con 154 878 filas y prueba con 45 051, las dos con 25 columnas. Son las 12 numéricas, las 5 que ya estaban listas, 5 del periodo del día (madrugada, mañana, mediodía, tarde y noche) y 3 del tamaño (chica, mediana y grande).

## Antes de la próxima sesión

**Lectura:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

Se está sobreajustando. Aprendió de memoria los datos de entrenamiento, incluso el ruido, y no sabe responder bien con datos nuevos.
