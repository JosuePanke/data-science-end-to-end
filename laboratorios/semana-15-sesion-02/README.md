# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [x] Corrí `cargar.py` sin resolver y leí el período provisional.
- [x] TODO 1: el período sale de `arrival_date`.
- [x] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [x] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

Con el período provisional la validación empezaba el 1 de julio de 2015, porque tomaba una de cada cinco reservas al azar de todas las fechas. Así, el entrenamiento tenía reservas que llegan entre enero y abril de 2017. Si el modelo se usa por primera vez en enero de 2017, habría aprendido si cancelaron reservas que todavía no llegaban, o sea información del futuro. Con la división por fecha el entrenamiento llega hasta el 31 de diciembre de 2016, con 78 589 reservas, la validación tiene 18 442 y producción 22 177.

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [x] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [x] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [x] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [x] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [x] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

reservation_status, que dice si la reserva se canceló, si el huésped se fue o si no se presentó. Es casi la misma respuesta que se quiere predecir. Su valor se conoce el día en que la reserva se cancela o el día en que el huésped se va, mucho después del lunes en que se decide sobrevender.

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

Gana el bosque, con umbral 0.45 y un costo de 422 400 euros en validación. La línea base cuesta 444 600. No sobrevender nunca cuesta 673 600 euros, así que el bosque ahorra 251 200 euros, un 37 %.

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [x] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [x] TODO 7: la versión nueva tiene el alias `produccion`.
- [x] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.
- [x] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

Porque registrar.py solo elige entre las corridas de la última ejecución de entrenar.py, y las de costo 0 eran de la ejecución anterior, la que todavía tenía reservation_status. Las columnas se ven en MLflow: la versión 1 de cancelaciones-hotel apunta a su corrida, y ahí el parámetro columnas tiene la lista completa con que se entrenó.

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [x] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [x] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [x] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [x] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

La semana del 7 de agosto tiene 1089 llegadas y se sobrevenden 260. Haría falta puntuar en línea si el hotel decidiera en el momento de cada reserva, por ejemplo para cambiar el precio o pedir un depósito a las reservas con mucha probabilidad de cancelar, o si hubiera muchas reservas que se hacen para el mismo día y no llegan al lote del lunes.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

Decía PASSED. No prueba nada porque una prueba sin assert pasa siempre, aunque puntuar devuelva cualquier cosa. Con los dos assert comprueba que con umbral 0.3 se sobrevenden las tres reservas y con 0.4 ninguna, y pytest dice 3 passed.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [x] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [x] `con_decision`, sin `TODO`: sigue el docstring.
- [x] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [x] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

Julio y agosto dicen ajustar. Julio cumple las dos condiciones: el PSI de lead_time es 0.308, más que 0.25, y el recall es 0.508, menos que 0.523, que es 0.85 veces el 0.6155 de validación. Agosto solo por el recall, que bajó a 0.471. Ningún mes dice retirar: en todos el modelo costó menos que no usarlo. De mayo a agosto costó 609 000 euros contra 900 200 sin modelo, 291 200 euros menos.

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

Mide en buena parte el verano. En verano las reservas se hacen con más anticipación, así que lead_time sube aunque nada raro esté pasando. Compararía julio de 2017 con julio de 2016, el mismo mes del año anterior, para ver si de verdad cambió algo.

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

Julio y agosto. En julio se reubicó a 16 de cada 100 huéspedes de Portugal que llegaron, contra 9 de cada 100 del resto. En agosto fueron 15 contra 7. No la dejaría sin revisarla: castiga a los huéspedes de un país solo por de dónde vienen. Para decidir necesito saber cuánto aumenta el costo si la quito y si las cancelaciones de Portugal se explican por otras columnas, como el canal o el depósito. Lo deciden el área de ingresos junto con la gerencia y quien vea los temas legales y de trato a los clientes.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

El modelo ahorró 291 200 euros entre mayo y agosto, pero desde julio detecta menos cancelaciones y hay que reentrenarlo.

**El número que la sostiene, en euros, con su supuesto:**

De mayo a agosto los errores costaron 609 000 euros con el modelo, contra 900 200 si no se sobrevendía ninguna habitación, un 32 % menos. El supuesto es que reubicar a un huésped cuesta 200 euros y una habitación vacía 100.

**La limitación que tienen que conocer:**

En julio y agosto el modelo detectó menos de la mitad de las cancelaciones, y a los huéspedes de Portugal los reubica el doble que al resto. Si el costo real de reubicar es mayor que 200 euros, el ahorro es menor.

**El pedido (qué decisión necesitas de ellos):**

Que aprueben seguir usando el modelo mientras se reentrena con los datos del verano de 2017, y que decidan si el país del huésped puede seguir siendo parte de la decisión.

## Checklist final

- [x] `python comprobar.py` dice `OK` en las cinco etapas.
- [x] `pytest -v` pasa.
- [x] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [x] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

Con assigned_room_type el bosque cuesta 419 900 euros, apenas 2500 menos que sin ella. El tipo de habitación asignada se conoce cuando el huésped llega y se le da la habitación. No la usaría, porque el lunes, al puntuar la semana, todavía no existe.
