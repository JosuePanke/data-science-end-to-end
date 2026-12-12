# Semana 10, Sesión 1: Entrenamiento y comparación de modelos I: línea base y ensamblajes

> Objetivo de la sesión: entrenar un modelo de línea base y un modelo de ensamblaje sobre los datos preparados de tu proyecto, y aplicar regularización cuando el modelo se sobreajusta, sin derivar la matemática del descenso de gradiente.

**Lectura previa de esta sesión:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

**Referencia de esta sesión:** [Ensemble methods (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/ensemble.html).

## Requisitos antes de esta sesión

Nada nuevo que instalar: todo lo de hoy está en scikit-learn, que ya usaste la sesión pasada. Ten a mano el script `pipeline_proyecto.py` de tu proyecto, de la Semana 9, Sesión 2.

Los laboratorios de hoy son notebooks: entrenar y comparar modelos es experimentar, y en un notebook vuelves a correr solo el modelo que cambiaste, sin reentrenar los demás. La preparación no se copia en el notebook: se importa del script, para que todos los modelos usen exactamente la misma.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es un ensamblaje, y en qué se diferencian bagging y boosting en la forma de combinar sus modelos?**

Un ensamblaje junta las predicciones de muchos modelos para dar una sola. En bagging cada modelo se entrena por separado con una muestra distinta de los datos, y al final se promedian, como en el bosque aleatorio. En boosting los modelos se entrenan uno después de otro, y cada uno trata de corregir los errores del anterior, como en el gradient boosting.

**¿Por qué un promedio de muchos árboles puede equivocarse menos que el mejor de esos árboles por separado?**

Porque cada árbol se equivoca de una forma distinta. Al promediarlos, los errores hacia arriba y hacia abajo se compensan y queda lo que todos tienen en común. Un solo árbol, aunque sea el mejor, carga con todos sus errores.

## Pregunta de apertura

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

Se está sobreajustando. Aprendió de memoria los datos de entrenamiento, incluso el ruido, y no sabe responder bien con datos nuevos.

## Ejercicio 1: línea base, un árbol y un bosque

Notebook: [`starter/ejercicio1_linea_base_y_ensamblaje.ipynb`](./starter/ejercicio1_linea_base_y_ensamblaje.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), el mismo de la sesión pasada. La preparación de la Semana 9 está en [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py) y el notebook la importa. Ya trae una función `evaluar` que entrena cada modelo, mide el error absoluto medio en entrenamiento y en prueba, y lo registra en una tabla. Los 4 `TODO` son los modelos, cada uno en su celda. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** la línea base predice siempre la mediana de la tarifa. ¿Cuánto esperas que se equivoque en promedio? ¿Para qué sirve un modelo que no usa ninguna columna?

Espero que se equivoque unos 12 o 13 dólares por viaje, porque las tarifas van de 2 a 78 dólares y la mediana queda lejos de muchas. Sirve como punto de comparación: cualquier modelo que valga la pena tiene que equivocarse bastante menos que eso.

**Respuesta 2 (TODO 2):** un árbol sin límite puede seguir partiendo los datos hasta dejar un viaje por hoja. ¿Qué error esperas en entrenamiento, y qué esperas en prueba?

En entrenamiento casi cero, porque cada viaje queda en su propia hoja y el árbol se lo aprende de memoria. En prueba un error mucho mayor, porque los viajes nuevos no son idénticos a los que memorizó.

**Respuesta 3 (TODO 3 y 4):** ¿qué esperas que pase con la brecha entre entrenamiento y prueba al limitar la profundidad? ¿Y con 200 árboles promediados?

Al limitar la profundidad la brecha se achica, porque el árbol ya no puede memorizar cada viaje. Con 200 árboles promediados espero un mejor error en prueba que con un solo árbol sin límite, porque los errores de cada árbol se compensan entre sí.

**Lo que confirmó la tabla, TODO por TODO:**

El script [starter/ejercicio1_linea_base_y_ensamblaje.py](./starter/ejercicio1_linea_base_y_ensamblaje.py) se corre con python3 desde la carpeta starter.

La línea base se equivoca 13.1998 en entrenamiento y 12.5308 en prueba, con una brecha de menos 0.6690.

El árbol sin límite se equivoca 0.0029 en entrenamiento y 1.7017 en prueba, con una brecha de 1.6988.

El árbol con max_depth=8 se equivoca 1.0098 en entrenamiento y 1.2728 en prueba, con una brecha de 0.2630.

El bosque aleatorio se equivoca 0.4739 en entrenamiento y 1.3016 en prueba, con una brecha de 0.8276.

El árbol sin límite casi no se equivoca en entrenamiento pero es el peor en prueba. Limitarlo a profundidad 8 bajó la brecha de 1.70 a 0.26 y fue el mejor en prueba. El bosque mejoró mucho al árbol sin límite, aunque quedó un poco detrás del árbol limitado.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: regularizar una regresión que se sobreajusta

Solo o en pareja. Notebook: [`starter/ejercicio2_regularizacion.ipynb`](./starter/ejercicio2_regularizacion.ipynb), sobre el mismo `viajes_features.csv` y con la misma preparación importada. Mismo esqueleto del Ejercicio 1; `evaluar` acepta además `grado_interacciones=3`, que agrega como columnas todos los productos entre columnas hasta grado 3. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿cuántas columnas recibe la regresión con interacciones de grado 3, y cuántas filas de entrenamiento hay? ¿Qué tiene que ver esa comparación con el error en prueba que obtuviste?

Recibe 3275 columnas y solo hay 2380 filas de entrenamiento. Con más columnas que filas la regresión puede ajustar cada viaje casi a la perfección, así que en entrenamiento se equivoca 0.98 pero en prueba el error se dispara a más de 2 mil millones de dólares.

**Respuesta 2:** ¿qué cambió entre `lineal grado 3` y `ridge grado 3` en el error de entrenamiento, y qué cambió en el de prueba? ¿Por qué Ridge empeora un poco en entrenamiento?

En entrenamiento pasó de 0.9756 a 1.0272, un poco peor. En prueba pasó de más de 2 mil millones a 1.3209. Ridge castiga los coeficientes muy grandes, así que ya no puede ajustar cada viaje de memoria. Pierde un poco en entrenamiento pero gana muchísimo con viajes nuevos.

**Respuesta 3:** ¿qué modelo quedó mejor en prueba? ¿Cuánto mejor que la línea base?

El gradient boosting, con 1.2754 en prueba. La línea base se equivoca 12.5308, así que el boosting se equivoca unos 11.26 dólares menos por viaje, casi 10 veces menos.

**Si terminas antes:** la brecha de la línea base es negativa (se equivoca menos en prueba que en entrenamiento). ¿Cómo puede pasar eso con un modelo que no aprende nada?

Por suerte en la división. Los viajes que cayeron en prueba tienen tarifas que, en promedio, quedan un poco más cerca de la mediana que los de entrenamiento. No es que el modelo sea mejor con datos nuevos.

## Ejercicio 3: los primeros modelos de tu proyecto

Usa tu pipeline de la Semana 9, Sesión 2, con la misma división de entrenamiento y prueba. Esta vez no hay plantilla: escribe el notebook tú.

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026) de la Semana 8. Lo hice como script en [proyecto/modelos_proyecto.py](./proyecto/modelos_proyecto.py), se corre con python3 desde la carpeta proyecto y escribe [proyecto/resultados_proyecto.csv](./proyecto/resultados_proyecto.csv). Divide por fecha: entrena con los días 1 al 24 y prueba con los días 25 al 31.

### Entregable 1: `modelos_proyecto.ipynb`

Un notebook, en la misma carpeta que tu `pipeline_proyecto.py` (`psets/proyecto/modelado/`), que importe de ahí la preparación y la división (`from pipeline_proyecto import cargar_y_dividir, construir_preparacion`) en vez de copiarlas, y que entrene:

- Una línea base. Elige la que corresponde a tu problema y justifícala abajo: `DummyRegressor` o `DummyClassifier`, o una regla del dominio (por ejemplo, "mañana igual que hoy" si predices una serie en el tiempo).
- Un modelo lineal (`Ridge` si es regresión, `LogisticRegression` si es clasificación), con la regularización que haga falta.
- Un ensamblaje (`RandomForestRegressor`, `GradientBoostingRegressor` o sus versiones `Classifier`).

### Entregable 2: `resultados_proyecto.csv`

Una fila por modelo, con la métrica de tu proyecto en entrenamiento y en prueba, la brecha y los segundos de entrenamiento, escrita por el notebook. Antes de hacer commit, reinicia el kernel y corre todo: la tabla tiene que salir de una corrida completa, no de celdas corridas en momentos distintos.

### Entregable 3: respuestas

**¿Cuál es tu línea base, y por qué esa y no otra?**

La regla "la próxima hora salen tantas bicis como en la última hora". Mi proyecto predice una serie en el tiempo, y esa regla es lo que haría alguien sin modelo. Es más difícil de superar que la mediana, así que si un modelo le gana, de verdad aporta algo.

**¿Alguno de tus modelos se sobreajusta? Muestra la evidencia con números de tu tabla.**

No. Las brechas son pequeñas: 0.11 en la línea base, 0.07 en Ridge (1.6932 contra 1.7630) y 0.08 en el gradient boosting (1.5685 contra 1.6438).

**¿Qué regularización aplicaste (o por qué no hizo falta), y qué cambió en la tabla?**

Usé Ridge con alpha 10 para el modelo lineal. No hizo falta más, porque con 154 mil filas y pocas columnas el modelo no tiene cómo memorizar los datos, y la brecha quedó en 0.07.

**¿Cuánto mejora tu mejor modelo a la línea base?**

El gradient boosting se equivoca 1.6438 bicis por hora en prueba y la línea base 2.1555. Son 0.51 bicis menos, un 24 % mejor.

## Antes de la próxima sesión

**Lectura:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?

Cuánto tarda en responder, cuánto cuesta cada predicción, si da siempre el mismo número para el mismo viaje y si se puede explicar por qué dio esa tarifa.
