# MES-FVAB-002-F1 · Filtro de espacio estructural

Hipótesis exploratoria hija de FVAB-002 v1.0.0. El cambio se limita a la
autorización de entradas. Se mantienen datos, perfiles, setups, stop, salidas,
calendario, límite de una operación por día y modelo de costes del control.

## Secuencia y precio de decisión

1. Al cerrar el bloque de confirmación, la señal registra su cierre, el stop
   previsto y los perfiles anterior y actual disponibles hasta ese timestamp.
2. Se estima la entrada como cierre de confirmación más slippage adverso
   esperado. El filtro opera en ticks enteros con este precio, antes de
   consultar el OPEN del minuto de ejecución para autorizar un fill.
3. Cualquier POC válido a menos de dos ticks absolutos bloquea la entrada.
   La igualdad a dos ticks pasa ese requisito. También se exige recorrido
   favorable mínimo de **1 R** hasta el nivel verificable más cercano,
   calculado respecto al stop previsto. Para SHORT se consideran POC y VAL
   por debajo del precio estimado, y para LONG POC y VAH por encima.
   Los empates de precio se agrupan con todas sus fuentes. Un nivel que
   coincide con el precio puede bloquear por proximidad, pero queda fuera
   del cálculo de recorrido estrictamente favorable.
4. Si el gate autoriza, el motor usa el OPEN del minuto elegible más
   slippage y aplica la validación original de riesgo efectivo de 4–16 puntos
   al candidato a fill. F1 conserva esa aproximación histórica del modelo.
   El gate nunca vuelve a calcularse con el OPEN ni con el fill. La distancia
   efectiva puede diferir de la estimada y no cancela una posición ya abierta.
5. Un filtro rechazado no envía orden. Puede dejar disponible la sesión
   para un nuevo setup, con el mismo comportamiento de un rechazo original.
   Se conserva el máximo de una entrada ejecutada por sesión.

Prioridad de los motivos estructurales: dato inválido, riesgo de referencia
inválido, proximidad al POC y falta de recorrido o de nivel verificable. La
decisión conserva todas las causas detectadas. El riesgo efectivo y la falta
del minuto de entrada se informan por separado. Las ventanas incompletas y
caducidades por horario pueden cancelar un setup antes de generar una señal y
quedan en los eventos. Los perfiles no disponibles quedan nulos. El POC es una
aproximación OHLCV y el obstáculo representa espacio según el modelo, no una
predicción de que el precio alcanzará o respetará ese nivel.

### Caso técnico del 4 de enero de 2024

Al cierre de confirmación de las 11:00 NY se conocían 4.755,25 como cierre
y POC actual, 4.753,75 como POC anterior y 4.759,75 como stop previsto.

| Ticks esperados | Referencia | Distancia al POC actual | Distancia al obstáculo favorable | Riesgo estimado | Espacio | Motivos |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 4.755,25 | 0 ticks | 6 ticks | 18 ticks | 0,333 R | POC y espacio |
| 1 | 4.755,00 | 1 tick | 5 ticks | 19 ticks | 0,263 R | POC y espacio |
| 2 | 4.754,75 | 2 ticks | 4 ticks | 20 ticks | 0,200 R | Espacio |

El obstáculo estrictamente favorable en los tres escenarios es el POC
anterior. El control a cero ticks sí usó 4.755,50 como fill, con 17 ticks
de riesgo, un tick hasta el POC actual y −22,75 USD netos. Esos datos se
usan para el contraste posterior y no intervienen en la decisión F1.

## Contraste emparejado

Los controles son las corridas archivadas de FVAB-002. Se verifican manifiesto,
datos, reglas comunes, costes, todas las señales originales y los fills de las
operaciones conservadas. El delta neto se calcula por sesión elegible con cero
en ambos brazos cuando corresponda. Una operación del control que se omite
puede tener un reemplazo posterior en F1. Se informa su resultado por separado
del coste y P&L que se habría producido en la operación original.

El intervalo del 95 % se calcula con 5.000 remuestras por bloques circulares
emparejados de cuatro semanas de calendario, semilla 1. Se suman P&L y sesiones
de cada muestra antes de calcular la razón. Se añade un diagnóstico fijo del
delta al retirar las cinco sesiones de mayor delta absoluto. Los tres costes
comparten observaciones. Diagnóstico 2024–2025 ya influyó en la hipótesis.
Se mantiene 2026 reservado.

## Resultados

Se usaron 1.095 sesiones elegibles de desarrollo y 468 de diagnóstico.
Cifras en USD. Los intervalos del delta son por sesión elegible.

| Periodo | Ticks | Control | F1 | Delta total | Delta por sesión e IC 95 % | Operaciones control → F1 | Señales F1 filtradas |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Desarrollo | 2 | −3.538,00 | −1.577,75 | +1.960,25 | +1,790 [−0,300; +3,698] | 602 → 156 | 855/1.059 · 80,7 % |
| Desarrollo | 1 | −1.573,75 | −923,75 | +650,00 | +0,594 [−1,550; +2,466] | 600 → 145 | 871/1.067 · 81,6 % |
| Desarrollo | 0 | −367,00 | −868,25 | −501,25 | −0,458 [−2,592; +1,412] | 588 → 138 | 877/1.066 · 82,3 % |
| Diagnóstico | 2 | −2.041,50 | −232,75 | +1.808,75 | +3,865 [+1,408; +6,278] | 241 → 66 | 382/463 · 82,5 % |
| Diagnóstico | 1 | −1.454,00 | −248,25 | +1.205,75 | +2,576 [+0,277; +4,910] | 241 → 73 | 366/455 · 80,4 % |
| Diagnóstico | 0 | −1.009,50 | −239,00 | +770,50 | +1,646 [−0,591; +3,922] | 238 → 71 | 369/457 · 80,7 % |

A dos ticks F1 rechazó 643 de las 814 señales del control en desarrollo
y 291 de 355 en diagnóstico. Las tasas de la tabla incluyen además
señales posteriores que se generaron al quedar una sesión sin entrada.

| Medida a dos ticks | Desarrollo | Diagnóstico |
| --- | ---: | ---: |
| Operaciones del control descartadas | 472 | 189 |
| Ganadoras descartadas | 168 | 59 |
| Pérdida neta de perdedoras evitada | 8.167,25 | 3.938,75 |
| Beneficio bruto de ganadoras descartadas | 6.052,50 | 2.191,25 |
| Beneficio neto de ganadoras descartadas | 5.800,50 | 2.102,75 |
| Comisiones / slippage de descartadas | 708,00 / 2.360,00 | 283,50 / 945,00 |
| Reemplazos y su P&L neto | 26 / −406,50 | 14 / −27,25 |
| Drawdown control → F1 | 3.662,25 → 1.711,25 | 2.153,75 → 650,50 |
| Win rate control → F1 | 35,5 % → 33,3 % | 32,8 % → 39,4 % |
| Profit factor control → F1 | 0,687 → 0,593 | 0,626 → 0,873 |
| Expectativa en R control → F1 | −0,169 → −0,302 | −0,186 → −0,094 |

Los costes de las descartadas están incluidos en el P&L archivado. Las
comisiones totales, después de contar reemplazos, pasaron de 903,00 a
234,00 USD en desarrollo y de 361,50 a 99,00 USD en diagnóstico. El slippage
modelado total pasó de 3.010,00 a 780,00 y de 1.205,00 a 330,00 USD.

| Periodo | Ticks | LONG control → F1 | SHORT control → F1 |
| --- | ---: | ---: | ---: |
| Desarrollo | 2 | −1.557,25 → −462,50 | −1.980,75 → −1.115,25 |
| Desarrollo | 1 | −556,00 → −78,75 | −1.017,75 → −845,00 |
| Desarrollo | 0 | +144,50 → −128,50 | −511,50 → −739,75 |
| Diagnóstico | 2 | −1.138,00 → −177,75 | −903,50 → −55,00 |
| Diagnóstico | 1 | −883,25 → −198,00 | −570,75 → −50,25 |
| Diagnóstico | 0 | −760,25 → −351,50 | −249,25 → +112,50 |

A dos ticks los deltas por año fueron +411,25 (2019 parcial), −875,50
(2020), +797,00 (2021), −88,00 (2022), +1.715,50 (2023), +801,75 (2024)
y +1.007,00 (2025). Al quitar las cinco sesiones con mayor delta absoluto,
el delta a dos ticks siguió positivo en ambos periodos: +2.952,75 y
+2.109,00. A cero ticks en desarrollo, el delta pasó de −501,25 a +516,25
con esa exclusión, señal de sensibilidad. Los desgloses anuales para todos
los costes se conservan en `comparison.json`.

F1 reduce el drawdown y el neto perdido a dos ticks, con un recorte fuerte
de frecuencia. Todavía pierde dinero en todos los escenarios largos.
La expectativa por operación empeora en desarrollo a dos ticks.
El intervalo positivo de diagnóstico a dos ticks procede de un periodo
ya examinado y no constituye confirmación independiente.

## Reproducir

Desde PowerShell, en la raíz del repositorio y con el catálogo y snapshot local:

```powershell
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.run_mes_fvab_f1 --period integration --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.run_mes_fvab_f1 --period development --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.run_mes_fvab_f1 --period diagnostic --ticks 2 1 0
```

El catálogo aporta la ruta del snapshot. Si se trasladó, usa `--dataset`
con la nueva ruta y conserva la huella. En el dashboard, **Resumen** de
`MES-FVAB-002-F1` muestra la tabla de señales aceptadas y descartadas, sus
obstáculos, distancias y motivos. Usa **Comparador** para seleccionar F1 y su
control del mismo periodo y coste. Los artefactos adicionales son
`paired_sessions.csv`, `discarded_baseline_trades.csv` y `comparison.json`.
