# Semana 11, Sesión 1: Gestión y trazabilidad de experimentos: eligiendo el modelo ganador con evidencia

> Objetivo de la sesión: registrar de forma trazable los parámetros, métricas y artefactos de las corridas de entrenamiento de las dos sesiones anteriores, y elegir el modelo final de tu proyecto con esa evidencia.

**Lectura previa de esta sesión:** ["Version Controlling in Practice: Data, ML Model, and Code"](https://towardsdatascience.com/version-controlling-in-practice-data-ml-model-and-code-e13c518067dc/), Towards Data Science.

**Referencia de esta sesión:** [ML Experiment Tracking (documentación oficial de MLflow)](https://mlflow.org/docs/latest/ml/tracking/).

## Requisitos antes de esta sesión

Hoy se agrega una herramienta: MLflow, que registra cada corrida de entrenamiento. Como en un equipo de datos, el registro vive en un servidor de seguimiento (tracking server), no en tu notebook: el Codespace levanta uno en el puerto 5050 cada vez que inicia, y los notebooks lo encuentran por la variable de entorno `MLFLOW_TRACKING_URI`.

Si tu Codespace se creó antes de esta sesión, sincroniza tu fork y reconstruye el contenedor (`Ctrl+Shift+P` o `Cmd+Shift+P` → "Codespaces: Rebuild Container"; en tu laptop, "Dev Containers: Rebuild Container"). Reconstruir instala MLflow y configura el servidor; tus archivos no se pierden. Al terminar, comprueba desde una terminal:

```
bash .devcontainer/verificar.sh
```

Las últimas líneas deben decir `mlflow, version 2.17.2` y `servidor de MLflow: responde en http://127.0.0.1:5050`. Si el servidor no responde (por ejemplo, después de detener y volver a abrir el Codespace sin que arranque), levántalo a mano con `bash .devcontainer/mlflow-server.sh`.

La interfaz de MLflow se abre desde la pestaña **Ports** de VS Code: el puerto 5050, "MLflow (Semana 11)", con el ícono del globo. Ahí ves cada experimento, sus corridas, y puedes compararlas lado a lado.

Los laboratorios de hoy son notebooks, como los de la Semana 10, y la preparación se importa de `preparacion_taxis.py`. El registro (la base de datos del servidor y los modelos guardados) queda en la carpeta `.mlflow/` de la raíz del repositorio, que no se sube (está en `.gitignore`): lo que entregas es el notebook y la tabla de corridas que exporta.

**Si trabajas en tu laptop sin el contenedor (Opción B del README):** instala con `pip install -r requirements.txt` y, en una terminal aparte desde la raíz de tu fork, levanta el mismo servidor con `mlflow server --backend-store-uri sqlite:///.mlflow/mlflow.db --artifacts-destination .mlflow/artefactos --port 5050`. Antes de abrir los notebooks, define la variable `MLFLOW_TRACKING_URI=http://127.0.0.1:5050`. Sin esa variable, MLflow guarda el registro en una carpeta `mlruns` al lado de cada notebook, sin servidor: los notebooks también funcionan, pero cada carpeta tiene su propio registro.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué tres cosas hay que versionar en un proyecto de machine learning, y con qué herramienta versiona el autor cada una?**

Hay que versionar el código, los datos y el modelo. El código se versiona con Git. Los datos y los modelos, que son archivos grandes, con una herramienta como DVC, que guarda los archivos aparte y deja en Git solo una referencia. Los experimentos y modelos también se pueden registrar con MLflow, como hicimos en el laboratorio.

**¿Por qué no alcanza con Git para versionar los datos?**

Porque Git está pensado para archivos de texto chicos. Los datos suelen pesar mucho, como la muestra de bicis de 60 MB, y cada cambio guardaría una copia completa en el historial. El repositorio se volvería pesado y lento, y muchas plataformas ni siquiera aceptan archivos tan grandes.

## Pregunta de apertura

Dos compañeros reportan errores distintos para "el mismo" gradient boosting sobre los mismos datos de taxis. ¿Qué tendrías que saber de cada corrida para descubrir por qué no coinciden?

Con qué versión de los datos entrenó cada uno, cómo dividió entrenamiento y prueba (la semilla), qué hiperparámetros usó, la versión del código y de las librerías.

## Ejercicio 1: registrar cada corrida con MLflow

Notebook: [`starter/ejercicio1_registrar_corridas.ipynb`](./starter/ejercicio1_registrar_corridas.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), con la preparación de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Entrena el bosque y el gradient boosting de la Semana 10, y después la corrida de un compañero. Los 4 `TODO` son el registro. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (antes de los TODO):** sin resolver, el notebook entrena los tres modelos e imprime sus errores. ¿Cuál de los dos gradient boosting tiene razón? ¿Qué parte de la salida te permite saberlo, y qué parte no?

Los dos tienen razón, cada uno midió bien sobre sus propios viajes de prueba. La salida muestra el error y el número de la división, 42 o 7, y eso deja ver que no probaron con los mismos viajes. Lo que no muestra es con qué datos ni con qué hiperparámetros entrenó cada uno, así que no se puede comprobar que lo demás sea igual.

**Respuesta 2 (TODO 2 y 3):** de todo lo que se puede registrar de una corrida, ¿qué crees que explica la diferencia entre los dos gradient boosting? ¿Qué parámetro esperas ver distinto en la tabla del paso 5?

La división de los datos. Espero que la semilla de la división sea distinta, 42 en uno y 7 en el otro, y que la huella de los datos y los hiperparámetros sean iguales.

**Respuesta 3 (TODO 4):** el registro ya tiene los parámetros y las métricas. ¿Para qué guardar además el modelo entrenado?

Para poder usarlo después sin volver a entrenarlo, y para comprobar que de verdad da el número registrado. Con solo los parámetros habría que reentrenar y confiar en que salga igual.

**Lo que mostró la tabla del paso 5:**

El gradient boosting del compañero usó la semilla 7 y se equivoca 1.1867 en prueba. Mi gradient boosting usó la semilla 42 y se equivoca 1.2754. El bosque aleatorio usó la semilla 42 y se equivoca 1.3016. Las tres corridas tienen la misma huella de los datos, 4800204d50c0.

La huella y los hiperparámetros son iguales en todas, lo único que cambia es la semilla. Así que la diferencia entre los dos gradient boosting sale solo de probar con otros viajes. En la tabla también aparecen dos corridas de una prueba anterior, sin los segundos registrados.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: comparar con evidencia y elegir

Solo o en pareja. Notebook: [`starter/ejercicio2_comparar_y_elegir.ipynb`](./starter/ejercicio2_comparar_y_elegir.ipynb), sobre el mismo `viajes_features.csv`. Mismo esqueleto del Ejercicio 1, con los cinco modelos de la Semana 10 en un experimento propio. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿qué modelo quedó primero en el registro, y por cuánto le gana al segundo?

La red neuronal, con 1.1695 en prueba. Le gana al gradient boosting, que tiene 1.2754, por 0.106 dólares por viaje.

**Respuesta 2:** el paso 5 carga el modelo ganador desde el registro y vuelve a calcular su error. ¿Qué te garantiza que coincida con el número registrado? ¿Qué no te garantiza sobre ese modelo?

Que el modelo guardado es exactamente el mismo que se entrenó y que se prueba con los mismos viajes, por eso dio 1.1695 las dos veces. No garantiza que vaya a funcionar igual de bien con viajes nuevos, ni que siga siendo el mejor con otra división de los datos.

**Respuesta 3:** si mañana alguien cambia una fila de `viajes_features.csv` y vuelve a entrenar, ¿cómo lo notarías mirando solo el registro?

Por la huella de los datos. Si cambia una sola fila del archivo, la huella de la corrida nueva sale distinta de 4800204d50c0.

**Si terminas antes:** abre la interfaz de MLflow (pestaña **Ports**, puerto 5050), entra al experimento `tarifa-taxis-comparacion`, selecciona las cinco corridas y compáralas lado a lado con **Compare**. Además del error, ¿qué te dice el registro de la red neuronal que no te diría una tabla escrita a mano?

Todos sus hiperparámetros, también los que no escribí y que la red usa por defecto, cuánto tardó en entrenar (más de 2 minutos contra menos de un segundo del gradient boosting), con qué datos y qué división se entrenó, y el modelo guardado listo para cargarse.

## Ejercicio 3: el registro de tu proyecto

Usa tu `pipeline_proyecto.py` y los modelos que entrenaste en las dos sesiones de la Semana 10. Esta vez no hay plantilla.

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026) y la misma división por fecha de la Semana 10. El notebook está en [proyecto/experimentos_proyecto.ipynb](./proyecto/experimentos_proyecto.ipynb), registra todo en un experimento con el nombre de mi proyecto y exporta [proyecto/corridas_proyecto.csv](./proyecto/corridas_proyecto.csv).

### Entregable 1: `experimentos_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que importe de ahí la preparación y la división y registre en MLflow, en un experimento con el nombre de tu proyecto, una corrida por cada modelo de la Semana 10 (línea base, modelo lineal, ensamblaje, red neuronal). Cada corrida registra:

- Los hiperparámetros del modelo.
- Cómo se dividieron los datos (la semilla, o la fecha de corte si divides por fecha) y la huella del archivo de datos.
- La métrica de tu proyecto en entrenamiento y en prueba, y los segundos de entrenamiento.
- El pipeline entrenado, como artefacto.

Al final, el notebook marca la corrida que eliges como final (`candidato` = `final`), carga su modelo desde el registro y comprueba que reproduce la métrica registrada.

### Entregable 2: `corridas_proyecto.csv`

La tabla de corridas de tu experimento, exportada con `mlflow.search_runs(...).to_csv("corridas_proyecto.csv", index=False)` desde el mismo notebook. Antes de hacer commit, borra las corridas de prueba del experimento de tu proyecto (en la interfaz de MLflow: selecciónalas y **Delete**), reinicia el kernel y corre todo: la tabla tiene que salir de una corrida completa.

### Entregable 3: la decisión

**¿Qué modelo elegiste como final? Escribe su `run_id` y los números del registro que sostienen la decisión.**

La red neuronal, con run_id 01b80c2c21f64e57b45f72ae798cc7d3. Es la que menos se equivoca en prueba.

La red neuronal se equivoca 1.5078 en entrenamiento y 1.6132 en prueba, y tardó 228 segundos. El gradient boosting se equivoca 1.5685 y 1.6438, y tardó 31 segundos. Ridge se equivoca 1.6932 y 1.7630, en menos de un segundo. La línea base de la última hora se equivoca 2.0468 y 2.1555.

Le gana al gradient boosting por 0.03 bicis por hora y a la línea base por 0.54, y no se sobreajusta, con una brecha de 0.105. Al cargarla desde el registro dio otra vez 1.6132.

**Si otra persona clona tu repositorio, ¿qué necesita para obtener exactamente el mismo número? ¿Qué de eso quedó registrado en MLflow y qué no?**

Necesita el mismo archivo de datos, el notebook, las mismas versiones de las librerías y la misma fecha de corte y semillas. En MLflow quedaron los hiperparámetros, la fecha de corte, la huella de los datos (214a3af0e536), las métricas y el modelo entrenado. Lo que no quedó es el archivo de datos en sí. No se sube a git, y si se vuelve a exportar desde Snowflake sale otra muestra al azar, con otra huella. Por eso habría que compartir ese mismo CSV.

## Antes de la próxima sesión

**Lectura:** ["How Metrics (and LLMs) Can Trick You: A Field Guide to Paradoxes"](https://towardsdatascience.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/), Towards Data Science.

Hoy elegiste el modelo con menor error sobre los 595 viajes de prueba. ¿Cuánto cambiaría ese error si la división hubiera sido otra? ¿Lo viste en algún lado del registro?

Puede cambiar bastante. En el Ejercicio 1 el mismo gradient boosting dio 1.2754 con la semilla 42 y 1.1867 con la semilla 7, casi la misma diferencia que hay entre la red neuronal y el gradient boosting. Se ve en el registro comparando esas dos corridas.
