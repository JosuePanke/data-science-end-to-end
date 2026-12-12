# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Hay que saber quiénes son, qué saben del tema, qué decisión tienen que tomar y qué les importa, como el dinero, el tiempo o el riesgo. Recomienda evitar la jerga técnica, o explicarla con palabras simples, y hablar de resultados en la unidad que entiende quien escucha.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

Dice que hay que mostrarlas con claridad y no esconderlas. Explicar qué no hace el modelo y cuánto puede equivocarse ayuda a que la audiencia confíe en los resultados y tome decisiones sabiendo el riesgo.

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Para un científico de datos: "La red neuronal predice las salidas de la próxima hora con un error de 1.61 bicis, 25 % menos que la regla de la última hora, y vigilo la deriva con el PSI".

Para quien paga: "Podemos saber con una hora de anticipación qué estaciones van a necesitar bicis, con muchos menos viajes inútiles del camión".

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

Que desde el 16 de noviembre casi la mitad de los pasajeros, el 47 %, paga más de un 20 % sobre la tarifa que le mostramos, cuando antes era el 3 %. También que en promedio pagan 4.23 dólares más de lo estimado. El script se corre con python graficos_tarifa.py desde starter/ejercicio1.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

La métrica pasa del MAE en dólares al porcentaje de pasajeros que pagan más de un 20 % sobre lo estimado. El título técnico dice qué se mide, y el ejecutivo dice la conclusión. El técnico tiene dos series, taxímetro y tarifa fija, más la línea punteada del MAE de prueba, y el ejecutivo una sola serie. El técnico usa los colores de siempre para separar las series, y el ejecutivo usa gris para las semanas normales y rojo para las dos últimas, con el valor escrito sobre cada barra.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

**Desde el 16 de noviembre el MAE de la tarifa es 3.7 veces el de prueba**

![Gráfico técnico](./starter/ejercicio1/grafico_tecnico.png)

Se comparó la tarifa estimada por la versión 1 con la cobrada en los 1156 viajes de noviembre.

El MAE pasó de 1.18 y 1.34 en las dos primeras semanas a 4.29 y 4.30 en las dos últimas.

El error sube solo en los viajes de taxímetro, los de tarifa fija siguen igual, así que es deriva conceptual.

Limitación: solo hay dos semanas después del cambio y no sabemos su causa exacta.

**Diapositiva ejecutiva** (para la gerente de operaciones):

**Desde el 16 de noviembre casi la mitad de los pasajeros paga más de lo que le mostramos**

![Gráfico ejecutivo](./starter/ejercicio1/grafico_ejecutivo.png)

Antes pasaba en 3 de cada 100 viajes y ahora en 47.

Cada pasajero paga en promedio 4.23 dólares más de lo estimado, y eso genera reclamos.

Recomendamos reentrenar el modelo con los viajes de noviembre.

Necesitamos que nos confirme si cambió la tarifa del taxímetro y desde qué fecha.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

Me dio: "La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359 dolares, 2.7 veces una semana normal". Le falta decir qué recomendamos hacer, qué necesitamos de ella y cuánto se pierde si no se hace nada. Las cinco comprobaciones dicen OK.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

En la semana del 16 de noviembre el modelo de fraude dejó pasar 55 de 76 fraudes, cuando antes dejaba pasar unos 18. Esa semana el fraude y las revisiones costaron 2359 dólares, 2.7 veces una semana normal de 867. Recomendamos reentrenar el modelo con los pagos recientes. Necesitamos su aprobación para usar los contracargos de noviembre y una semana del equipo. Si no se hace nada, un mes así costaría unos 5968 dólares más que uno normal.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

Lo diría en el técnico, junto a cómo se calculó, y en el ejecutivo solo aclararía que el costo es una estimación. Si el costo real fuera la mitad, el costo de esa semana bajaría a unos 1259 dólares, todavía bastante más que una semana normal, así que la recomendación de reentrenar se mantiene.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

Mi proyecto es Ecobici, con la muestra de un mes (agosto 2026). Las dos diapositivas salen de [proyecto/diapositivas.py](./proyecto/diapositivas.py), que guarda [proyecto/resultados_tecnico.pdf](./proyecto/resultados_tecnico.pdf) y [proyecto/resultados_ejecutivo.pdf](./proyecto/resultados_ejecutivo.pdf).

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

Los avisos falsos: la regla de la última hora da 3462 avisos que no hacían falta en la última semana de agosto y el modelo 1335, un 61 % menos. Salió de contar, en los días de prueba, las franjas en que cada uno anuncia 8 salidas o más y al final salen menos de 10. Para quien decide eso son viajes del camión que se ahorra.

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

Que no hay datos de cuántas bicis tiene cada estación y que se probó con un solo mes. En la técnica dije que no distingue poca demanda de una estación vacía. En la ejecutiva dije que el modelo no sabe si una estación está vacía y que se probó con un solo mes de datos.

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Lo apagaría si durante varios días seguidos se equivoca más que la regla de la última hora, porque ahí ya no aporta nada. Volvería a usar la regla mientras se reentrena. Tendría que enterarse el equipo de rebalanceo, que planifica con esas predicciones, y quien aprobó usar el modelo.
