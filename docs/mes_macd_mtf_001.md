# MES-MACD-MTF-001 · MACD multitemporal con ATR

La estrategia principal y el control `MES-MACD-MTF-001-BASE` se registraron
como experimentos exploratorios independientes. Los seis pares largos
produjeron las mismas señales, operaciones y curvas de equity. A 2 ticks
por lado ambos perdieron **6.463,50 USD en 2019–2023** y **38,25 USD
en 2024–2025**.

## Indicador y disponibilidad

La especificación usa la diferencia EMA(12) − EMA(26), una SMA(9) de esa
diferencia como Signal y MACD − Signal como histograma. El cálculo se
implementa en Python con la semántica de comparaciones de la especificación
del indicador de ChrisMoody. [Publicación original de ChrisMoody](https://www.tradingview.com/script/OQx7vju0-MacD-Custom-Indicator-Multiple-Time-Frame-All-Available-Options/)

| Estado | Condición |
| --- | --- |
| AQUA | Histograma positivo y estrictamente mayor que el anterior |
| BLUE | Histograma positivo y estrictamente menor que el anterior |
| RED | Histograma no positivo y estrictamente menor que el anterior |
| MAROON | Histograma no positivo y estrictamente mayor que el anterior |
| Amarillo | Igualdad entre histogramas o histograma previo aún indisponible |

Las EMA se inicializan con el primer cierre de su segmento. La SMA
requiere nueve valores de MACD y los cruces necesitan dos valores
consecutivos de Signal. El ATR de Wilder se inicializa con la media de
los primeros catorce rangos verdaderos y aplica suavizado 1/14 desde la
barra siguiente. El primer rango verdadero del segmento usa HIGH − LOW.

El indicador usa por defecto barras de **5 minutos** agregadas a partir
de minutos completos de **09:30–16:00 NY**, con ventanas ancladas a las
09:30. El timestamp de una barra es el cierre que la hace disponible.
El lector aporta hasta 14 días calendario previos para calentamiento.
En desarrollo empieza en el primer dato del snapshot. El estado continúa
entre sesiones completas del mismo contrato. Reinicia ante cambio de
`publisher_id` o `instrument_id`, un hueco en las barras completas o
una sesión de mercado excluida por horario o calidad. Los festivos de
contado y fines de semana conservan el último estado del mismo contrato.
Las sesiones con identidades de contrato mezcladas se excluyen.

Ambos experimentos usan el mismo Parquet de Databento `GLBX.MDP3`,
`MES.n.0`, `ohlcv-1m`, sin ajuste. Se incluyeron **1.141 sesiones
elegibles** en desarrollo y **485** en diagnóstico. Desarrollo empieza
el 6 de mayo de 2019. La última barra del diagnóstico es del
31/12/2025 a las 21:59 UTC. Las ejecuciones usan un contrato MES,
**0,75 USD** de comisión por lado y **0 USD** de tasas adicionales.

## Ejecución

- Para LONG, el histograma pasa de cero o negativo a positivo. Para
  SHORT, pasa de cero o positivo a negativo. La estrategia principal
  exige además AQUA para LONG o RED y valor negativo para SHORT.
- La ventana de entrada es **10:00–11:30 NY**, inclusive. La autorización
  usa la distancia **1,5 × ATR**, redondeada hacia arriba al tick de
  0,25 puntos. Exige **2–12 puntos**, inclusive. Si falta la apertura
  elegible de un minuto, la orden se cancela.
- El fill usa la apertura siguiente con slippage adverso. El stop se
  activa inmediatamente y el objetivo fijo queda a **2R**. Ambos se
  anclan al fill, así que el riesgo efectivo en puntos coincide con la
  distancia autorizada. El resultado en USD puede exceder ese riesgo por
  gaps, slippage y comisiones.
- Se reutiliza la ejecución por minuto del motor local para stop,
  objetivo limitado, cruce contrario y cierre a las **12:00 NY**. Si
  la vela toca ambos extremos, el motor aplica prioridad conservadora
  de stop. Ante un gap adverso toma la apertura observada como referencia.
  El objetivo se contabiliza en su precio límite y el coste de entrada
  ya incorpora el slippage. La prioridad conservadora dentro de la vela
  y el timestamp al cierre del minuto para toques limitados son las
  convenciones del motor compartido.
- El cruce contrario se ejecuta en la apertura posterior al cierre del
  indicador, con prioridad para una protección ya alcanzada a esa
  apertura. Se permite una operación ejecutada por sesión. El MFE y MAE
  de la vela terminal usan la apertura observable y el nivel disparado
  según el motor. Los otros extremos de esa vela tienen orden desconocido.

## Resultados de la estrategia y el control

Cada fila tiene las mismas cifras para ambos experimentos. Los IDs
abreviados permiten encontrar ambos runs en el catálogo.

| Periodo | Ticks por lado | Operaciones | P&L neto USD | USD/sesión | Profit factor | Acierto | USD/operación | Drawdown máx. USD | Principal / BASE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2019–2023 | 0 | 799 | −2.628,50 | −2,30 | 0,823 | 35,9 % | −3,29 | 3.072,50 | `fd7b80b3` / `5981834b` |
| 2019–2023 | 1 | 799 | −4.437,25 | −3,89 | 0,723 | 34,3 % | −5,55 | 4.545,75 | `4d004e64` / `ac27f23b` |
| **2019–2023** | **2** | **799** | **−6.463,50** | **−5,66** | **0,627** | **31,9 %** | **−8,09** | **6.489,50** | `ee218300` / `b37e8659` |
| 2024–2025 | 0 | 303 | +1.388,00 | +2,86 | 1,251 | 44,2 % | +4,58 | 365,00 | `29edd73d` / `094827aa` |
| 2024–2025 | 1 | 303 | +521,75 | +1,08 | 1,086 | 41,6 % | +1,72 | 430,75 | `f20f1678` / `233dd81d` |
| **2024–2025** | **2** | **303** | **−38,25** | **−0,08** | **0,994** | **40,3 %** | **−0,13** | **490,75** | `d6d0155c` / `7220a0fc` |

### Señales, excursiones y salidas a 2 ticks

| Medida | 2019–2023 | 2024–2025 |
| --- | ---: | ---: |
| Cruces dentro de la ventana de entrada | 1.661 | 716 |
| Cruzaron y quedaron fuera por límite de sesión | 452 | 158 |
| Rechazo por distancia ATR | 403 | 248 |
| Rechazo por calentamiento ATR | 7 | 7 |
| Total sin entrada / fills | 862 / 799 | 413 / 303 |
| Stop / objetivo / cruce contrario | 314 / 94 / 170 | 104 / 51 / 57 |
| Horario / gap de datos | 217 / 4 | 91 / 0 |
| MFE / MAE medios · puntos | 5,78 / 5,42 | 7,69 / 5,70 |
| MFE / MAE medios · R | 0,759 / 0,726 | 0,886 / 0,660 |
| Duración media · min | 43,80 | 46,52 |
| Exposición total · min | 34.996 | 14.096 |
| Expectativa neta · R | −0,238 | −0,015 |
| R neto · p25 / mediana / p75 | −1,097 / −0,629 / +0,363 | −1,080 / −0,388 / +0,751 |

### Año y dirección a 2 ticks

Cada celda indica operaciones / USD netos.

| Año | LONG | SHORT | Total |
| --- | ---: | ---: | ---: |
| 2019 parcial | 68 / −584,50 | 85 / −931,25 | 153 / −1.515,75 |
| 2020 | 66 / −516,50 | 98 / −894,50 | 164 / −1.411,00 |
| 2021 | 78 / −1.254,50 | 127 / −1.371,75 | 205 / −2.626,25 |
| 2022 | 33 / −42,00 | 45 / +662,50 | 78 / +620,50 |
| 2023 | 82 / −938,00 | 117 / −593,00 | 199 / −1.531,00 |
| **Desarrollo** | **327 / −3.335,50** | **472 / −3.128,00** | **799 / −6.463,50** |
| 2024 | 74 / +232,75 | 108 / −355,75 | 182 / −123,00 |
| 2025 | 47 / −415,50 | 74 / +500,25 | 121 / +84,75 |
| **Diagnóstico** | **121 / −182,75** | **182 / +144,50** | **303 / −38,25** |

### Ejemplos de 2024 a 2 ticks

- **LONG del 09/01, +78,50 USD netos.** Cruce AQUA al cierre de las
  10:30 NY. Entrada 4.779,50, ATR 5,2772 y riesgo redondeado de
  8,00 puntos. Stop en 4.771,50 y salida limitada a 4.795,50, el objetivo
  de 2R. El motor registra el toque con timestamp 12:00.
- **SHORT del 08/01, −37,75 USD netos.** Cruce RED a las 11:05 NY y
  entrada a 4.755,25. Riesgo 6,75 puntos, stop 4.762,00 y objetivo
  4.741,75. Salida por stop modelada a 4.762,50, registrada a las 11:46.
- **LONG del 02/01, −20,25 USD netos.** Entrada a 4.778,75 a las
  10:30 NY y salida por cruce contrario confirmado a las 10:35.
  El fill de salida, tras slippage, fue 4.775,00.

## Qué mide la comparación

El histograma es la diferencia MACD − Signal. Un cruce alcista exige
que esta diferencia pase de menor o igual que cero a estrictamente
positiva. Eso implica que aumente y satisfaga AQUA. Un cruce bajista
exige el paso de mayor o igual que cero a estrictamente negativa, lo que
satisface RED. Por construcción pasan todos los cruces. El delta
emparejado por sesión fue exactamente cero y su intervalo bootstrap
fue `[0, 0]` en los seis escenarios históricos.

A 2 ticks, el intervalo exploratorio de expectativa por operación fue de
**−11,08 a −4,97 USD** en desarrollo y **−3,75 a +4,02 USD** en diagnóstico.
Se usaron bloques circulares de cuatro semanas. El signo del total de
diagnóstico cambia entre 1 y 2 ticks. El resultado favorable de los SHORT
en 2025 tampoco se repite en 2024. Ambos periodos son exploratorios.

## Dashboard, catálogo y reproducción

En **Explorador**, elige `MES-MACD-MTF-001` o `MES-MACD-MTF-001-BASE`.
El **Resumen** muestra P&L, equity, drawdown, estados de señales y
distribución en R. En **Velas**, el MACD queda debajo del precio y
del delta estimado y comparte su zoom. Se dibujan MACD, Signal SMA(9),
histograma, nivel cero y cruces. La banda en precio marca la vela de
señal. También se muestran los fills, el stop ATR y el objetivo 2R.
El panel ubica el histograma y las líneas en la apertura de su vela.
El punto de cruce se dibuja sobre Signal y su tooltip muestra el
intervalo de la vela. El evento de señal y el fill conservan el
timestamp de disponibilidad al cierre.

Desde PowerShell, con el catálogo y el Parquet locales:

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period integration --ticks 2
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period development --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period diagnostic --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -B -m pytest -q -p no:cacheprovider
```

Usa `--timeframe` para configurar los minutos del indicador en un ensayo
posterior. El ejecutor lanza ambos brazos y guarda configuración, métricas,
señales, operaciones, equity, velas e indicadores, calidad y huellas bajo
`artifacts/mes_macd_mtf_001`. El brazo principal incluye
`paired_sessions.csv` con una fila por sesión elegible.

Pasaron **311 pruebas**, incluidas las de regresión y del visor sintético.
Se verificaron los **14 manifiestos** y las pantallas de ambos brazos
con Streamlit AppTest sobre el catálogo local. La semana de integración
se reprodujo en otra carpeta con los mismos IDs.
