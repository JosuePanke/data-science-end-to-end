# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

La vida de un modelo va desde el diseño y el desarrollo, pasando por la validación y el despliegue, hasta el monitoreo y el retiro. Hay que retirarlo cuando deja de servir, porque quedó obsoleto, porque hay uno mejor o porque ya no cumple una norma. Al retirarlo hay que avisar a quienes lo usan, tener algo que lo reemplace, guardar su registro y su documentación, y apagarlo de forma ordenada.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

No. Decir que está obsoleto es muy general. Para decidirlo un lunes hace falta un criterio con números: qué métrica, qué umbral, cuántos días seguidos y quién decide. Por ejemplo, apagarlo si se equivoca más que la regla de la última hora durante 3 días seguidos.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

Lo apagaría si durante varios días seguidos se equivoca más que la regla de la última hora, porque ahí ya no aporta nada, y volvería a usar la regla mientras se reentrena. Hoy le pongo número: 3 días seguidos con un error de 2.16 bicis por hora o más. Se tendría que enterar el equipo de rebalanceo y quien aprobó usar el modelo.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

Esperaría a la siguiente, como dice el criterio. Si lo apago esa misma semana, puedo estar reaccionando a una semana rara y pierdo un modelo que funcionaba. Si espero, pierdo otra semana en que casi la mitad de los pasajeros paga de más y reclama. El script se corre con python criterio_retirada.py desde starter/ejercicio1.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

No, el promedio esconde diferencias entre zonas. Esperaba que estuviera peor una zona con pocos viajes en entrenamiento, donde el modelo aprendió menos. Salió Harlem: antes del 16 de noviembre el 10.3 % de sus pasajeros pagaba más de 20 % sobre lo estimado, más del doble del 4.4 % del total, con 39 viajes.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

Tiene que dejar de usarse el modelo y activarse el reemplazo, por ejemplo una tarifa calculada con la fórmula del taxímetro, mientras se reentrena con los viajes nuevos. Hay que avisar al equipo y registrar la decisión. El pasajero ve una tarifa estimada calculada con esa fórmula, o un rango en vez de un número exacto.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

Me dio esperar. Su recall ya se puede calcular, pero no es el definitivo, porque los fraudes de esa semana pueden confirmarse hasta 21 días después y todavía faltan algunos. Si se juzgara hoy, se decidiría con datos incompletos. Las cinco comprobaciones dicen OK.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Las tarjetas extranjeras. De cada 100 compras legítimas con tarjeta extranjera, el sistema manda casi 10 a revisión. En el total son unas 3 o 4 de cada 100.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

Ajustar. El modelo detecta bien el fraude en general, así que no hay que retirarlo, pero molesta casi tres veces más a los clientes con tarjeta extranjera, y eso puede espantar a turistas. Lo tendría que decidir quien está a cargo del fraude junto con atención al cliente. Necesitan saber cuántos clientes extranjeros reclaman, cuánto cuesta cada revisión y cuánto fraude real viene de esas tarjetas.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

La semana del 23 pasa de esperar a retirar. Con una semana más ya se confirmaron todos sus fraudes, eran 82 y no 66, y su costo sube a 2056 dólares. Junto con la semana del 16 son dos semanas seguidas que cuestan más del doble de una normal, y eso cumple la condición de retiro.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026). El criterio está en [proyecto/criterio_retirada.md](./proyecto/criterio_retirada.md).

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

Ninguna. En la última semana de agosto el error diario estuvo entre 1.16 y 1.78, por debajo del 2.01 para ajustar. El día más cercano fue el lunes 31, con 1.78. El PSI de las ventanas normales llegó como máximo a 0.0393, por debajo de 0.05, y no hubo errores de servidor.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

En las estaciones grandes. Ahí el modelo se queda corto en 3 bicis o más en el 12.9 % de las franjas, contra el 10 % del total, y son las estaciones que más gente usa, así que cada error deja a más personas sin bici. Las chicas tienen menos error, 8.8 %, y menos usuarios.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
