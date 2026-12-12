# Semana 11, Sesión 2: Esquemas de validación y evaluación de modelos

> Objetivo de la sesión: seleccionar un esquema de validación adecuado al contexto de los datos de tu proyecto (aleatorio, temporal, por grupo) y elegir la métrica de evaluación correcta según el costo relativo de cada tipo de error.

**Lectura previa de esta sesión:** ["How Metrics (and LLMs) Can Trick You: A Field Guide to Paradoxes"](https://towardsdatascience.com/how-metrics-and-llms-can-trick-you-a-field-guide-to-paradoxes/), Towards Data Science.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen, capítulo 6 (desarrollo y evaluación de modelos offline).

## Requisitos antes de esta sesión

Nada nuevo que instalar: todo lo de hoy está en scikit-learn. Ten a mano tu `pipeline_proyecto.py` y el modelo final que elegiste la sesión pasada. Los laboratorios de hoy son notebooks, como los de la Semana 10 y la sesión pasada.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la paradoja de la exactitud (accuracy paradox)? ¿Qué métricas recomienda en su lugar?**

Es cuando un modelo tiene una exactitud alta pero no sirve, porque una de las clases es muy poco frecuente. Como en el fraude: si casi todos los pagos son legítimos, un modelo que nunca detecta fraude acierta el 95 % de las veces. En su lugar se recomienda mirar el recall, la precisión o el F1, que muestran cómo le va con la clase que importa.

**El artículo cita la ley de Goodhart: "cuando una medida se convierte en objetivo, deja de ser una buena medida". ¿Qué ejemplo da, y qué tiene que ver con elegir un modelo por una sola métrica?**

Un ejemplo típico es pagar por cada informe entregado: la gente entrega más informes, pero peores. Al elegir un modelo pasa lo mismo, si se busca solo bajar una métrica se puede terminar con un modelo que la mejora pero falla en lo que de verdad importa, como acertar en los casos caros.

## Pregunta de apertura

La sesión pasada elegiste el modelo con menor error sobre los 595 viajes de prueba. ¿Cuánto cambiaría ese error si la división hubiera sido otra? ¿Lo viste en algún lado del registro?

Puede cambiar bastante. En el registro de la sesión pasada el mismo gradient boosting dio 1.2754 con la semilla 42 y 1.1867 con la semilla 7, casi la misma diferencia que había entre la red neuronal y el gradient boosting.

## Ejercicio 1: tres formas de validar el mismo modelo

Notebook: [`starter/ejercicio1_validacion.ipynb`](./starter/ejercicio1_validacion.ipynb), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv), con la preparación de [`starter/preparacion_taxis.py`](./starter/preparacion_taxis.py). Ya trae una función `evaluar` que corre una validación cruzada con el esquema que le pases y guarda el error de cada pliegue. Los 4 `TODO` son tres esquemas de validación y dos métricas. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1):** con una sola división, el gradient boosting dio 1.2754 y el bosque 1.3016. Con 5 pliegues al azar, ¿esperas que los cinco errores del gradient boosting sean parecidos entre sí? ¿Cuánto esperas que varíen?

Espero que sean parecidos pero no iguales, porque cada pliegue prueba con viajes distintos. Creo que van a variar unos 0.1 dólares entre el mejor y el peor.

**Respuesta 2 (TODO 2):** en la validación temporal, cada pliegue entrena con los viajes anteriores y valida con los siguientes. ¿Esperas un error mayor o menor que con pliegues al azar? ¿Por qué?

Mayor. En los primeros pliegues el modelo entrena con pocos viajes, y además predice días que nunca vio, que es más difícil que predecir viajes mezclados con los que ya conoce.

**Respuesta 3 (TODO 3):** en la validación por zona, ninguna zona de origen aparece a la vez en entrenamiento y en validación. ¿Qué pliegue crees que va a tener el peor error?

El que tenga a JFK Airport, porque sus viajes tienen la tarifa fija de 70 y si el modelo nunca vio salidas desde JFK no sabe cobrarlas así.

**Respuesta 4 (TODO 4):** la app muestra una tarifa estimada antes del viaje, y el pasajero reclama si la real sale más de 20% por encima. ¿Qué métrica dice mejor cuántos reclamos va a haber: el MAE, el RMSE, o el porcentaje de viajes subestimados en más de 20%?

El porcentaje de viajes subestimados en más de 20 %. Cuenta justo los casos en que el pasajero reclamaría. El MAE y el RMSE mezclan los errores hacia arriba y hacia abajo, y cobrar de menos no genera reclamos.

**Lo que confirmó la tabla, esquema por esquema:**

Al azar, el gradient boosting tiene un promedio de 1.2288, una desviación de 0.0361 y su peor pliegue es 1.28. El bosque tiene 1.2880, 0.0291 y 1.34.

Con la validación temporal, el gradient boosting tiene un promedio de 1.3099, una desviación de 0.0693 y su peor pliegue es 1.40.

Por zona, el gradient boosting tiene un promedio de 2.2996, una desviación de 2.0648 y su peor pliegue es 6.43.

Al azar los pliegues variaron de 1.16 a 1.28, y el gradient boosting le ganó al bosque. La validación temporal dio un error mayor, como esperaba. Por zona, cuatro pliegues quedaron cerca de 1.25, pero el que tenía a Brooklyn y JFK Airport llegó a 6.43. Con una sola división el MAE fue 1.2754, el RMSE 1.9213 y el 4.4 % de los viajes quedó subestimado en más de 20 %.

## Durante los ConcepTests

**ConcepTest 1. Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

**ConcepTest 2. Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

## Ejercicio 2: el 95% que no detecta nada

Solo o en pareja. Notebook: [`starter/ejercicio2_fraude_y_umbral.ipynb`](./starter/ejercicio2_fraude_y_umbral.ipynb), sobre [`starter/pagos_taxi.csv`](./starter/pagos_taxi.csv): 6000 pagos de la app de taxis, de los que unos 300 resultaron fraudulentos. Mismo esqueleto del Ejercicio 1, con un problema de clasificación. Los pasos 1 a 3 tienen `TODO`; los pasos 4 y 5 solo tienen la comprobación. Complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿qué accuracy tiene la línea base que nunca predice fraude? ¿Y qué recall?

Accuracy de 0.9508 y recall de 0. Acierta el 95 % de las veces solo porque casi todos los pagos son legítimos, pero no detecta ni un fraude.

**Respuesta 2:** ¿cuánto mejora la accuracy del gradient boosting sobre la línea base, y cuánto mejora el recall? ¿Cuál de los dos números describe mejor lo que gana la empresa?

La accuracy sube de 0.9508 a 0.9712, apenas 2 puntos. El recall sube de 0 a 0.4610, o sea que pasa de no detectar nada a detectar casi la mitad de los fraudes. El recall describe mejor lo que gana la empresa, porque cada fraude detectado es dinero que no se pierde.

**Respuesta 3:** con el umbral 0.5, ¿cuántos fraudes deja pasar el gradient boosting? ¿Qué umbral eligió el paso 5, y cuántos fraudes y falsas alarmas tiene con ese umbral?

Con el umbral 0.5 deja pasar 159 de los 295 fraudes y da solo 14 falsas alarmas. El paso 5 eligió el umbral 0.1: ahí deja pasar 122 fraudes y da 222 falsas alarmas, con el costo más bajo, 5546 dólares contra 6402 del umbral 0.5.

**Si terminas antes:** si la revisión manual de una falsa alarma costara 20 dólares en vez de 3, ¿el umbral elegido sube o baja? Cambia la constante y comprueba.

Sube. Con 20 dólares por falsa alarma el costo más bajo queda en el umbral 0.5, con 6640 dólares, porque ahora conviene molestar a menos pasajeros aunque se escapen más fraudes.

## Ejercicio 3: la validación y la métrica de tu proyecto

Usa tu `pipeline_proyecto.py` y el modelo final de la sesión pasada. Esta vez no hay plantilla.

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026). El notebook está en [proyecto/validacion_proyecto.ipynb](./proyecto/validacion_proyecto.ipynb) y guarda la tabla en [proyecto/validacion_proyecto.csv](./proyecto/validacion_proyecto.csv). Valida la red neuronal, que fue mi modelo final, y el gradient boosting, que fue el segundo, con 5 pliegues en cada esquema. Tarda unos 45 minutos porque la red se entrena 10 veces.

### Entregable 1: `validacion_proyecto.ipynb`

Un notebook, al lado de tu `pipeline_proyecto.py`, que evalúe tu modelo final (y el segundo mejor) con validación cruzada, con dos esquemas: el que corresponde a tus datos (temporal si predices el futuro, por grupo si la misma entidad aparece muchas veces, estratificado si clasificas una clase poco frecuente) y uno al azar, para comparar. El notebook guarda una tabla con el promedio, la desviación y cada pliegue.

### Entregable 2: la métrica del negocio

Escribe qué error es más caro en tu proyecto (sobreestimar o subestimar, un falso positivo o un falso negativo) y cuánto, aunque sea aproximado. Calcula en el mismo notebook una métrica que refleje ese costo, además de la métrica que venías usando.

### Entregable 3: respuestas

**¿Qué esquema de validación corresponde a tu proyecto, y por qué?**

El temporal. Mi modelo predice cuántas bicis van a salir en la próxima hora, así que siempre va a predecir el futuro con lo que pasó antes. Al azar, el modelo entrena con franjas del mismo día y de la misma hora que luego valida, y eso no va a pasar cuando se use de verdad.

**¿Cambió la conclusión entre el esquema al azar y el tuyo? Muestra los números.**

Sí. Al azar la red gana con claridad: 1.5635 contra 1.5966 del gradient boosting, y los pliegues casi no varían (desviaciones de 0.0165 y 0.0054). Con el esquema temporal los dos se equivocan más y quedan muy cerca: la red tiene 1.6028 con una desviación de 0.0518, y el gradient boosting 1.6176 con una desviación de 0.0625. Al azar los resultados se veían mejores y más seguros de lo que son.

**¿La diferencia entre tu modelo final y el segundo es mayor que la variación entre pliegues? ¿Sigues eligiendo el mismo?**

No. Con el esquema temporal la diferencia es de 0.015 bicis por hora, y la variación entre pliegues es de 0.05 a 0.06, más de tres veces mayor. En algunos pliegues gana uno y en otros el otro. Sigo eligiendo la red neuronal, porque tiene el error promedio más bajo en los dos esquemas, aunque la ventaja es pequeña. El gradient boosting queda como respaldo, porque entrena unas 7 veces más rápido y se puede explicar.

**¿Qué métrica del negocio elegiste, y qué dice que no decía la anterior?**

El error más caro es quedarse corto. Si el modelo predice menos salidas de las que hay, no se llevan bicis a tiempo, la estación se vacía y se pierden viajes. Si predice de más, solo sobra alguna bici. Por eso cada bici que falta cuesta el doble que cada bici que sobra, y calculé ese costo promedio por franja. Con el esquema temporal el gradient boosting tiene un costo de 2.4114 y la red de 2.4139. El MAE dice que la red es un poco mejor, y el costo muestra que en lo que de verdad le cuesta al sistema los dos están prácticamente empatados, porque el gradient boosting se queda corto un poco menos veces.

## Antes de la próxima sesión

**Lectura:** ["MLOps: Batch vs Online ML Systems"](https://medium.com/mlops-republic/mlops-batch-vs-online-ml-system-cbacee834837), MLOps Republic.

La app de taxis usa dos modelos: uno estima la tarifa antes de pedir el viaje, otro decide si un pago es fraude. ¿Alguno de los dos se podría calcular una vez por noche para todos los casos posibles? ¿Cuál tiene que responder en el momento, y en cuánto tiempo?

La tarifa se podría calcular de noche para combinaciones de zonas y horas, aunque la distancia exacta cambia en cada viaje. El fraude tiene que responder en el momento del pago, en menos de un segundo, porque depende de datos que solo existen en ese instante, como los intentos fallidos o si la tarjeta es nueva.
