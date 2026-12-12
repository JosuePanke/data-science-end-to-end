# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

La deriva de datos es cuando cambia lo que llega al modelo, por ejemplo en un feriado hay muchos más viajes al aeropuerto. La deriva conceptual es cuando cambia la relación entre lo que llega y lo que hay que predecir, por ejemplo la ciudad sube la tarifa del taxímetro y los mismos viajes ahora cuestan más.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Porque el desempeño muchas veces se conoce tarde, cuando llega la verdad. La deriva de datos se puede ver en el momento y avisa antes. Además, sabiendo cuál de las dos pasó se entiende por qué cambió el modelo y qué hacer, por ejemplo reentrenar o solo vigilar.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió la relación entre los datos del viaje y la tarifa, por ejemplo una tarifa nueva o un recargo desde ese día. Los viajes son iguales pero cuestan otra cosa. Mirando solo los viajes que llegan no lo hubiera detectado, porque se ven iguales que en octubre. Solo se ve comparando la tarifa estimada con la que se cobró.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Esperaba un PSI cercano a 0 pero no exactamente 0, porque 300 viajes al azar nunca son idénticos a la referencia. En 200 semanas el máximo fue 0.1214 en la distancia y 0.1091 en la zona.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

En el feriado espero que el PSI suba, porque llegan muchos más viajes al aeropuerto, más largos, y que el MAE casi no cambie, porque el modelo ya conoce esos viajes. En el aumento espero lo contrario: el PSI igual, porque los viajes son los mismos, y el MAE mucho más alto, porque ahora cuestan más.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

No, mejoró. Con peso 8 el MAE bajó a 0.94. Los viajes del aeropuerto tienen tarifa fija de 70 y el modelo los acierta casi siempre, así que mientras más hay, menos se equivoca en promedio. El PSI dice que los viajes cambiaron, no que el modelo empeoró.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

Elegiría 0.15. Con ese umbral las falsas alarmas en semanas normales son 0 y detecta el 97.5 % de las semanas de feriado con peso 4. Con 0.10 también detecta todas, pero da un 4 % de falsas alarmas.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 |
| Feriado, aeropuerto ×4 | 0.2211 | 0.1965 | 1.0441 |
| Aumento de 20% | 0.0456 | 0.0426 | 4.0505 |

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

Después de la semana normal el PSI fue 0.0534 en la distancia y 0.0546 en la zona, sin alerta. Después del feriado subió a 0.258 y 0.2211, con alerta. Después del aumento volvió a 0.0578 y 0.0477, sin alerta. Me faltó una alerta en la semana del aumento, que es justo la que más daño hace. Las cinco comprobaciones dicen OK.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La del MAE por semana, que compara la tarifa estimada con la cobrada. Tarda más porque hay que esperar a que terminen los viajes y llegue la tarifa cobrada, en cambio la deriva se mide apenas llegan los viajes.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

Si solo se enciende la de deriva, es deriva de datos: revisaría qué cambió en los viajes y vigilaría el MAE, sin reentrenar todavía. Si solo se enciende la del MAE, es deriva conceptual: reentrenaría con datos recientes que ya traigan la tarifa nueva. Si se encienden las dos, cambiaron los viajes y el modelo empeoró, así que también reentrenaría. Si no se enciende ninguna, no haría nada.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Una semana con muchos más viajes de madrugada o en hora pico, con las mismas zonas y distancias de siempre. El monitor no la vería porque no mira la hora. El modelo casi no empeoraría, porque ya aprendió cómo cambia la tarifa en hora pico.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026). Lo hice en [proyecto/](./proyecto/), partiendo del servicio de la sesión pasada. La simulación está en [proyecto/monitoreo/simular_deriva.py](./proyecto/monitoreo/simular_deriva.py), el monitor en proyecto/servicio/deriva.py y la sección Deriva en [proyecto/monitoreo.md](./proyecto/monitoreo.md). Las 6 pruebas pasan.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

La deriva de datos más probable es un día de lluvia o un feriado, con muchas más franjas de poco movimiento. No empeoraría el modelo, en la simulación el error bajó de 1.60 a 1.16. La deriva conceptual más probable es que cambie cuánta gente usa la bici con las mismas entradas, por ejemplo si cierra una línea del metro. Con un 30 % más de demanda el error subió a 2.16 y el PSI no se movió.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

No reentreno. Reviso qué cambió en las franjas, por ejemplo si fue un día de lluvia o un error en la carga de la OBT, y sigo vigilando el error. Si después de unos días el error sigue igual, el modelo está manejando bien el cambio.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

A otro científico de datos le hablaría de métricas y de cómo se calculan. A quien paga le hablaría de lo que gana o pierde la empresa. Al científico de datos le diría: "La red neuronal predice las salidas de la próxima hora con un error de 1.61 bicis, y vigilo la deriva con el PSI". A quien paga le diría: "Podemos saber con una hora de anticipación qué estaciones se van a quedar sin bicis y mandar el camión a tiempo".
