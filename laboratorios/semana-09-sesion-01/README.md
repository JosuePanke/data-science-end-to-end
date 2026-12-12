# Semana 9, Sesión 1: Ingeniería de características: principios aplicados

> Objetivo de la sesión: explicar por qué una misma variable cruda puede necesitar codificaciones distintas según el modelo que la consuma, y diseñar al menos dos features derivadas para el dataset de tu proyecto.

**Lectura previa de esta sesión:** ["Feature Engineering that Makes Business Sense"](https://towardsdatascience.com/feature-engineering-that-makes-business-sense-419b9403236e/), Towards Data Science.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen (O'Reilly, 2022), Capítulo 5: Feature Engineering.

## Requisitos antes de esta sesión

pandas y matplotlib, de la sesión pasada. numpy se instala junto con pandas; verifica con:

```
python3 -c "import numpy; print(numpy.__version__)"
```

Ten a mano tus 3 hallazgos de la exploración de la Semana 8, Sesión 2: las features de hoy salen de ahí.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué diferencia a una feature que tiene sentido de negocio de una que solo mejora una métrica?**

Una feature con sentido de negocio sale de algo que se sabe del problema y se puede explicar, por ejemplo que los viajes al aeropuerto tienen tarifa fija. Una que solo mejora la métrica puede ser una casualidad de los datos de entrenamiento. Funciona en la prueba pero nadie sabe por qué, y puede dejar de funcionar cuando los datos cambian.

**Elige uno de los ejemplos del artículo: ¿qué conocimiento del negocio traduce a una columna, y cómo?**

Por ejemplo, que la demanda cambia según el momento del día. Ese conocimiento se traduce en una columna que marca si es hora pico, calculada a partir de la fecha y hora. El modelo no tiene que descubrir solo que a las 8 de la mañana hay más tráfico, se lo damos ya listo.

## Pregunta de apertura

La exploración encontró dos patrones que no existen como columnas: la tarifa fija entre JFK y Manhattan, y viajes que cuestan más por kilómetro a ciertas horas. El modelo solo ve columnas. ¿Cómo le das esa información?

Creando columnas nuevas a partir de las que ya existen. Para la tarifa fija hago una columna que vale 1 cuando el viaje va entre JFK y Manhattan y 0 en los demás casos. Para la hora saco la hora y el día de la fecha de inicio y marco con 1 los viajes en hora pico. Así el modelo ve directamente esos patrones en vez de tener que adivinarlos.

## Ejercicio 1: features de fecha y hora

Enunciado: [`starter/viajes_taxi.csv`](./starter/viajes_taxi.csv), el mismo dataset de la sesión pasada, sin los errores confirmados. A partir de `fecha_hora_inicio`, construir hora, día de la semana, fin de semana, hora pico y la hora como ciclo, y comprobar si la hora pico aporta algo a la tarifa.

**Respuesta 1, antes de ver la solución:** si dejas la hora como un número del 0 al 23, ¿qué tan lejos queda la hora 23 de la hora 0 para un modelo que mide distancias entre números? ¿Y en el reloj?

Como número la hora 23 queda a 23 unidades de la hora 0, lo más lejos posible. En el reloj están a solo una hora. Por eso convertí la hora en un ciclo con seno y coseno: la hora 0 y la hora 23 quedan casi en el mismo punto, igual que en el reloj.

**Respuesta 2:** la duración del viaje no existe al pedir el taxi, pero la hora sí. ¿Qué parte de lo que la duración le diría al modelo puede traer `es_hora_pico`?

La duración le dice al modelo si hubo tráfico. La hora pico trae parte de eso antes de que el viaje empiece. En hora pico los viajes duran en promedio 24.4 minutos contra 18.4 fuera de ella, y cuestan 4.15 USD por km contra 3.94. Con solo la distancia el modelo explica el 96.7 % de la tarifa, y al sumar la hora pico sube a 97.4 %, con unos 2 USD más por viaje en esas horas.

**La formulación completa, tal como la resuelvo yo:**

El script [starter/features_fecha_hora.py](./starter/features_fecha_hora.py) se corre con docker compose run --rm --build python-app. Quita los 25 errores ya confirmados y quedan 2975 viajes. De la fecha de inicio saca la hora, el día de la semana, si es fin de semana, si es hora pico (7 a 9 h y 17 a 19 h en días de semana) y la hora como ciclo. Después compara la tarifa con y sin hora pico, dejando fuera los viajes de JFK y los de distancia 0, y prueba una regresión lineal con solo la distancia y otra con la distancia y la hora pico.

Lo que mostró: 702 viajes en hora pico y 1952 fuera de ella. La tarifa promedio pasa de 20.96 a 23.56 USD en hora pico, así que la columna sí aporta algo, aunque poco frente a la distancia.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: zona, codificación y disponibilidad

Solo o en pareja. Parte de la plantilla [`plantilla-ejercicio2/features_de_zona.py`](./plantilla-ejercicio2/features_de_zona.py) y córrela desde su carpeta. Completa los 4 `TODO`.

Se corre con docker compose run --rm ejercicio2.

**Respuesta 1:** ¿cuántos viajes tienen `es_tarifa_fija` en 1, y qué tarifa mínima y máxima tienen? ¿Qué te dice eso sobre lo que un modelo lineal puede aprender con esta columna?

Son 300 viajes y todos cuestan exactamente 70 USD, la mínima y la máxima son iguales. En esos viajes la distancia no importa. Un modelo lineal solo puede sumar un monto fijo a lo que ya calcula por distancia, así que sigue cobrando más a los viajes largos y menos a los cortos. Para que aprenda que siempre son 70 necesita combinar esta columna con la distancia o usar un modelo de árboles.

**Respuesta 2:** ¿cuántas columnas crea one-hot para la zona de origen, y cuántas la codificación ordinal? Si el modelo es una regresión lineal, ¿cuál de las dos usarías, y por qué la otra le da información falsa?

One hot crea 8 columnas, una por zona, y la ordinal crea solo 1. Para una regresión lineal usaría one hot. La ordinal le pone números a las zonas por orden alfabético, Brooklyn es 0 y Upper West Side es 7, y el modelo entiende que Queens (5) vale más que Harlem (1) o que hay un orden entre zonas, cosa que no es verdad.

**Respuesta 3:** ¿qué columnas del dataset no existen al pedir el taxi? ¿Qué pasaría con el modelo si las usaras para entrenar?

No existen la duración, el método de pago, la tarifa y la propina, porque se conocen al terminar o al pagar el viaje. El id del viaje tampoco sirve porque no dice nada del viaje. Si las usara el modelo se vería muy bueno al entrenar, pero al usarlo de verdad no tendría esos datos y fallaría.

## Ejercicio 3: dos features para tu proyecto

Usa el mismo archivo de la exploración de la Semana 8 y la plantilla [`plantilla-features/features_proyecto.py`](./plantilla-features/features_proyecto.py).

Mi proyecto es el PSet2 Ecobici. Como la tabla completa tiene demasiados datos, uso la misma muestra de la Semana 8, que es de un solo mes, agosto 2026, con 200 000 filas. El script la lee desde la carpeta de la Semana 8 y se corre con docker compose run --rm ejercicio3.

### Paso 1: el momento de la predicción (5 minutos)

Escribe qué predice tu modelo y en qué momento: qué información existe en ese instante y cuál todavía no.

El modelo predice cuántas bicis van a salir de una estación en los próximos 60 minutos, y predice al inicio de cada franja de 15 minutos. En ese momento ya sé la estación, la fecha, la hora, si es día laboral y las salidas de la última hora, de ayer y de la semana pasada a la misma hora. Lo que todavía no existe es todo lo que pasa después, como las salidas y llegadas de los próximos 30 o 60 minutos.

### Paso 2: construye las 2 features (15 minutos)

Completa la plantilla con 2 columnas nuevas, derivadas de las existentes. Al menos una tiene que salir de uno de tus hallazgos de la exploración.

```python
datos['es_pico_laboral'] = (datos['es_hora_pico'] & datos['es_dia_laboral']).astype(int)

datos['salidas_historicas'] = datos[['salidas_mismo_momento_ayer', 'salidas_mismo_momento_semana_pasada']].mean(axis=1)
```

### Paso 3: justifica cada feature (5 minutos)

Para cada una: de qué hallazgo o conocimiento del dominio sale, qué evidencia muestra que aporta (una correlación, una diferencia de promedios), y por qué existe en el momento de predecir. Si alguna es categórica, di qué codificación usarías según el modelo que planeas entrenar.

**Feature 1:**

es_pico_laboral vale 1 cuando es hora pico y además día laboral. Sale del hallazgo de la Semana 8, donde los días laborales tienen dos picos (ir y volver del trabajo) y los fines de semana no. Con esta columna en 1 salen en promedio 5.43 bicis por hora contra 2.43 en el resto. La hora pico sola en fin de semana apenas llega a 2.85, por eso hace falta juntar las dos. Existe al predecir porque solo depende de la fecha y la hora. Es binaria, así que no necesita otra codificación.

**Feature 2:**

salidas_historicas es el promedio de las salidas de ayer y de la semana pasada a la misma hora. Sale de la idea de que una estación suele repetir su demanda de un día a otro. Su correlación con el objetivo es 0.554, más que la de la semana pasada sola (0.536), y además baja los vacíos de 45 183 a 6 427 filas, porque cuando falta un dato usa el otro. Existe al predecir porque son datos de días anteriores.

## Antes de la próxima sesión

**Lectura:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

Para escalar la distancia antes de entrenar, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

Solo con los de entrenamiento. Si uso todos, la media ya trae información de los viajes de prueba y el modelo se evalúa con datos que de alguna forma ya vio. El resultado se vería mejor de lo que es en realidad.
