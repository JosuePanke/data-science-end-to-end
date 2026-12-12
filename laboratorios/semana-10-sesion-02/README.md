# Semana 10, Sesión 2: Entrenamiento y comparación de modelos II: ¿ensamblaje, red neuronal simple o un LLM?

> Objetivo de la sesión: comparar, sobre el problema de tu proyecto, un modelo de ensamblaje, una red neuronal simple entrenada con una librería de alto nivel y un LLM usado vía prompting, y decidir cuál conviene según desempeño, costo y explicabilidad.

**Lectura previa de esta sesión:** ["Machine Learning vs LLM: Differences, Applications & Impact"](https://www.neuralconcept.com/post/ml-vs-llm-key-differences-applications-engineering-impact), Neural Concept.

**Referencia de esta sesión:** [Neural network models, supervised (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/neural_networks_supervised.html).

## Requisitos antes de esta sesión

- Nada nuevo que instalar: la red neuronal es `MLPRegressor`, de scikit-learn.
- Acceso a un LLM de chat (ChatGPT, Claude, Gemini u otro; la versión gratuita alcanza), para el Ejercicio 2.
- La tabla de resultados de tu proyecto de la sesión pasada, y tu `pipeline_proyecto.py`.

Como la sesión pasada, los laboratorios son notebooks que importan la preparación de un script (`preparacion_taxis.py` en los Ejercicios 1 y 2, tu `pipeline_proyecto.py` en el 3).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿para qué tipo de datos y de problema conviene el aprendizaje automático clásico, y para cuál un LLM?**

El aprendizaje automático clásico conviene con datos en tablas y un número o una clase que predecir, como la tarifa de un viaje o las salidas de una estación. Un LLM conviene con texto o lenguaje, como resumir, clasificar mensajes o responder preguntas, sobre todo cuando no hay muchos datos etiquetados para entrenar.

**El artículo compara las dos opciones en datos, costo y explicabilidad. ¿Cuál de esas tres diferencias pesa más para tu proyecto?**

El costo. Mi proyecto necesita unas 65 mil predicciones al día, una por estación cada 15 minutos. Un modelo clásico las hace casi gratis, y un LLM costaría cientos de dólares al mes por algo que no hace mejor.

## Pregunta de apertura

Para estimar la tarifa de un viaje, podrías entrenar un ensamblaje, entrenar una red neuronal o escribirle a un LLM los datos del viaje y pedirle un número. ¿Qué tendrías que medir de cada opción, además del error, para decidir cuál usar en la app de taxis?

Cuánto tarda en responder, cuánto cuesta cada predicción, si da siempre el mismo número para el mismo viaje y si se puede explicar por qué dio esa tarifa.

## Ejercicio 1: una red neuronal frente al ensamblaje

Notebook: [`starter/ejercicio1_red_neuronal.ipynb`](./starter/ejercicio1_red_neuronal.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv). Ya entrena el gradient boosting de la sesión pasada con la misma preparación y la misma división, importadas de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Los 3 `TODO` son la red neuronal, cuántos parámetros aprendió y qué columnas usa más el ensamblaje. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** sin resolver, la red sale peor que el ensamblaje y aparece una advertencia `ConvergenceWarning`. ¿Qué crees que significa? ¿Qué esperas al dejarla entrenar hasta 1000 iteraciones?

Que la red se detuvo antes de terminar de aprender, porque se le acabaron las vueltas permitidas. Con 1000 iteraciones espero que termine de ajustarse y que su error baje hasta parecerse al del ensamblaje o mejorarlo.

**Respuesta 2 (TODO 2):** una capa oculta de 64 neuronas recibe las 25 columnas preparadas y entrega una tarifa. ¿Cuántos números tiene que aprender?

Cada una de las 64 neuronas tiene un peso por columna más su propio valor base, eso da 25 por 64 más 64. La salida tiene un peso por neurona más su valor base, 64 más 1. En total son 1729 números.

**Respuesta 3 (TODO 3):** ¿qué columna esperas que el ensamblaje use más? Si la app le muestra al conductor por qué la tarifa estimada es 70 dólares, ¿cuál de los dos modelos te permite responder?

Espero que sea la distancia. El ensamblaje permite responder, porque dice cuánto pesa cada columna y que el viaje es de tarifa fija. La red reparte la decisión entre 1729 números y no hay una forma sencilla de explicarla.

**Lo que confirmó la salida, TODO por TODO:**

El script [starter/ejercicio1_red_neuronal.py](./starter/ejercicio1_red_neuronal.py) se corre con python3 desde la carpeta starter.

El gradient boosting se equivoca 1.2754 en prueba y entrena en 0.27 segundos. La red neuronal se equivoca 1.1695 y tarda 13.6 segundos, unas 50 veces más. La red aprendió 1729 parámetros. Las 3 columnas más importantes para el ensamblaje son la distancia (0.9824), la tarifa fija (0.0120) y la hora pico (0.0028), así que casi todo lo decide la distancia.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: tres soluciones sobre los mismos 20 viajes

Solo o en pareja. Notebook: [`starter/ejercicio2_tres_soluciones.ipynb`](./starter/ejercicio2_tres_soluciones.ipynb), sobre el mismo `viajes_features.csv`. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación.

1. Completa los `TODO` 1 a 3 y corre las celdas hasta la que escribe `prompt_llm.txt`: 30 viajes con su tarifa como ejemplos y 20 viajes sin tarifa.
2. Copia `prompt_llm.txt` completo en un LLM de chat. Guarda los 20 números que responda, uno por línea, en `respuestas_llm.txt`, en la carpeta `starter`.
3. Completa los pasos 4 y 5 y corre sus celdas y la de la comprobación hasta que todas digan `OK`. Los modelos ya están entrenados en el kernel: no hace falta volver a correr las celdas de arriba. Para el paso 5, busca el precio por millón de tokens de entrada del modelo que usaste en la página de precios de su proveedor.

El script [starter/ejercicio2_tres_soluciones.py](./starter/ejercicio2_tres_soluciones.py) se corre con python3 desde la carpeta starter y todas las comprobaciones dicen OK.

**Respuesta 1:** ¿qué LLM usaste? Completa la tabla con los números de tu corrida.

Usé Claude Sonnet 5.5, con un precio de 2 dólares por millón de tokens de entrada.

| | Error en los 20 viajes | Costo de entrenar | Costo de 10 000 viajes al mes | ¿Puedes explicar una predicción? |
|---|---|---|---|---|
| Gradient boosting | 0.8957 | 0.29 segundos | casi nada, corre en el servidor | Sí, con la importancia de cada columna |
| Red neuronal | 0.9637 | 14.5 segundos | casi nada, corre en el servidor | Difícil, son 1729 números |
| LLM | 1.0915 | No se entrena | 0.73 dólares | No, da un número sin decir de dónde sale |

**Respuesta 2:** corre el mismo prompt otra vez, en una conversación nueva. ¿Te dio los mismos 20 números? ¿Qué problema le trae eso a una app que le cobra al pasajero?

No. En una conversación nueva cambiaron 17 de los 20 números, algunos hasta en 2 dólares, por ejemplo un viaje pasó de 36.50 a 38.00 y uno de JFK de 70 a 68. Para una app que cobra, eso significa que el mismo viaje puede costar distinto según cuándo lo pidas, y el pasajero no confiaría en la tarifa.

**Respuesta 3:** busca en tus 20 respuestas la peor predicción del LLM. ¿Qué tiene de particular ese viaje? ¿Lo habría aprendido el ensamblaje con las 2380 filas de entrenamiento?

La peor fue un viaje de JFK a JFK de 1 km: costó 11.46 y el LLM dijo 8, con 3.46 de error. Es raro porque sale y llega al aeropuerto, y en los 30 ejemplos del prompt no había ninguno así. El ensamblaje sí lo habría aprendido, porque en entrenamiento hay 7 viajes de JFK a JFK.

**Si terminas antes:** el error en los 20 viajes de muestra no es el mismo que en los 595 de prueba. ¿Por qué no se mide el LLM sobre los 595, y qué tan confiable es una comparación sobre 20?

Porque habría que pegar 30 prompts a mano o pagar más llamadas, y el LLM es lento comparado con los modelos. Con 20 viajes la comparación es poco confiable: un solo viaje raro cambia mucho el promedio, y los tres errores están a menos de 0.2 dólares entre sí.

## Ejercicio 3: ¿qué solución conviene para tu proyecto?

Usa tu pipeline y la tabla de resultados de la sesión pasada. Esta vez no hay plantilla.

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026). Como en la sesión pasada, lo hice como script en [proyecto/comparar_proyecto.py](./proyecto/comparar_proyecto.py), con la misma división por fecha. Se corre con python3 desde la carpeta proyecto y escribe [proyecto/resultados_comparacion.csv](./proyecto/resultados_comparacion.csv). La primera corrida escribe el prompt en proyecto/prompt_llm_proyecto.txt, y las respuestas del LLM van en proyecto/respuestas_llm_proyecto.txt.

### Entregable 1: `comparar_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que importe de ahí tu preparación y tu división, y entrene el mejor ensamblaje de la sesión pasada y una red neuronal simple (`MLPRegressor` o `MLPClassifier`), y registre para cada uno la métrica de prueba, los segundos de entrenamiento y, para la red, la cantidad de parámetros.

### Entregable 2: la prueba del LLM

Elige 10 filas de tu conjunto de prueba y escribe un prompt con algunas filas de entrenamiento como ejemplos, como el de `prompt_llm.txt`. Pásalo a un LLM y registra su métrica sobre esas 10 filas, junto con la de tus dos modelos sobre las mismas 10. Si tu problema no se puede plantear así (por ejemplo, porque cada predicción necesita una historia larga), explica por qué; eso también es una respuesta.

### Entregable 3: la decisión

Una tabla con las tres opciones (métrica, costo, explicabilidad) y un párrafo que diga cuál usarías en tu proyecto y por qué, con los números de tu tabla.

Gradient boosting: se equivoca 1.6438 en prueba y 1.5977 en las 10 filas. Entrena en 27 segundos y se puede explicar con la importancia de cada columna.

Red neuronal, con 1729 parámetros: se equivoca 1.6132 en prueba y 1.7801 en las 10 filas. Entrena en unos 4 a 8 minutos y es difícil de explicar.

LLM, Claude Sonnet 5.5: no se puede medir en toda la prueba y se equivoca 1.2000 en las 10 filas. No se entrena, pero costaría unos 195 dólares al mes y no explica de dónde sale su número.

El costo del LLM sale de que cada prompt tiene unos 500 tokens y sirve para 10 predicciones. Con 678 estaciones y una predicción cada 15 minutos son casi 2 millones de predicciones al mes, unos 97 millones de tokens, a 2 dólares el millón.

Usaría la red neuronal. Es la que menos se equivoca en las 45 mil franjas de prueba, 1.6132 contra 1.6438 del gradient boosting. Tarda más en entrenar, pero eso se hace una vez y predecir es inmediato. El gradient boosting queda muy cerca y sirve de respaldo cuando haga falta explicar una predicción. El LLM ganó en las 10 filas, pero 10 filas son muy pocas para confiar en eso. Además costaría unos 195 dólares al mes, da números distintos cada vez que se le pregunta y no se puede medir sobre todo el conjunto de prueba.

## Antes de la próxima sesión

**Lectura:** ["Version Controlling in Practice: Data, ML Model, and Code"](https://towardsdatascience.com/version-controlling-in-practice-data-ml-model-and-code-e13c518067dc/), Towards Data Science.

Dos compañeros reportan errores distintos para "el mismo" gradient boosting sobre los mismos datos de taxis. ¿Qué tendrías que saber de cada corrida para descubrir por qué no coinciden?

Con qué versión de los datos entrenó cada uno, cómo dividió entrenamiento y prueba (la semilla), qué hiperparámetros usó, la versión del código y de las librerías.
