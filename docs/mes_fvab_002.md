# MES-FVAB-002 · Failed Value Area Breakout with Level Rejection Exits

Experimento exploratorio v1.0.0. Usa el lector Databento Parquet, el perfil
aproximado, el calendario, la simulación por minuto, los costes, la publicación
y el catálogo de FVAB. FVAB-001 y C conservan sus propias reglas y artefactos.

La [variante F1](fvab_002_f1.md) estudia por separado el efecto de un filtro
estructural antes de autorizar la entrada.

## Perfil y señales

Se conserva el perfil previo válido de 09:30–16:00 de Nueva York, con sus
límites de calendario, calidad y contrato. El perfil de la mañana acumula
los histogramas enteros de los minutos ya cerrados, con el método
`ohlcv_uniform_range_v1` y el área contigua del 70 %. Desde las 10:00 se
actualiza en los límites de cinco minutos hasta mediodía. Requiere todos los
minutos desde las 09:30. Un hueco invalida las actualizaciones posteriores
de ese día y el perfil previo sigue disponible si era válido. Los perfiles
OHLCV son aproximados y carecen de volumen real negociado por precio.

Para evaluar una vela se usa el snapshot disponible al abrirla. El perfil
de las 10:00 puede originar una ruptura observada a las 10:05. Al aparecer
un origen nuevo se inicializa sin episodio activo. La ruptura requiere
0,50 puntos sobre VAH para SHORT o bajo VAL para LONG. El fallo debe cerrar
0,25 puntos hacia el interior en la vela de ruptura o sus tres sucesoras.
Después se exige una vela distinta y direccional en una de las dos
siguientes, con cierre más favorable que el del fallo, todavía dentro
del umbral y sin exceder el extremo previo del episodio. Las velas
intermedias que extienden el extremo pueden ampliar el stop sin cumplir
por sí mismas la confirmación. Ante nuevos episodios simultáneos en una
dirección prima PREVIOUS. Ante direcciones incompatibles se descartan.
Cada episodio debe comenzar con una nueva transición.

La señal se conoce al cierre de cinco minutos y el fill usa la apertura
del minuto elegible con slippage adverso. La disponibilidad, la señal y la
solicitud de entrada comparten `signal_utc`. El fill tiene su propio
`entry_utc`, que puede coincidir al cambiar de barra. Si falta el minuto esperado se
cancela la entrada. Se admite una posición diaria hasta las 11:30 inclusive.
El stop usa el extremo de ruptura a confirmación más 0,50 puntos de margen
adverso. El riesgo permitido tras el fill es de 4 a 16 puntos inclusive.

## Gestión de la posición

En el fill se congelan los dos snapshots disponibles. SHORT vigila los
POC y VAL situados al menos un tick por debajo de la entrada. LONG vigila
los POC y VAH al menos un tick por encima. Se agrupan precios iguales y
se preservan sus fuentes. Cada toque queda activo hasta el cierre.
Se confirma rechazo con vela completa contraria a la posición y un cierre
al menos 0,50 puntos al otro lado favorable al rebote. La misma vela puede
tocar y confirmar. Se conservan todos los toques y rechazos de la vela y
para atribución principal se usa PREVIOUS POC, PREVIOUS VAH/VAL, CURRENT POC
y CURRENT VAH/VAL en ese orden, entre los niveles que hayan confirmado.

Tras la confirmación, la salida a mercado usa el primer OPEN elegible.
El stop sigue protegido, y si se cruza al OPEN tiene prioridad. El cierre
horario a las 12:00 tiene prioridad sobre la intención pendiente. Los
eventos confirmados desplazados por una protección u horario se registran
como `superseded`. Si una protección intraminuto impide evaluar el cierre
del mismo bloque, se registra la observación suprimida sin inventar un
rechazo ni buscarlo con barras posteriores al cierre. El modelo principal
desactiva el TP fijo. Se puede habilitar el TP de 1,5 R con `--fixed-target`
para una corrida separada con otro hash.

MFE y MAE se miden contra el fill desde minutos completos y precios
observables de la barra terminal. Se excluyen los extremos de esa barra
cuyo orden temporal frente a la salida no puede determinarse. Se conservan
los filtros retrospectivos de elegibilidad por integridad y rollover del
laboratorio. Las decisiones de precio se construyen con barras cerradas.

## Estados y artefactos

La política de setups distingue ruptura, espera de fallo, espera de
confirmación, señal elegible y cancelación. El replay compartido pasa de
flat a entrada autorizada, fill, posición protegida, toques, solicitud de
salida y cierre. El registro de eventos permite distinguir esas etapas.
`setup_events.csv` contiene rupturas, caducidades, confirmaciones, fills,
toques, solicitudes y cierres. `current_profiles.csv` conserva los
snapshots disponibles por sesión. `signals.csv` y `trades.csv` guardan
los snapshots usados, origen, niveles, tiempos y costes. Los artefactos
comunes tienen huellas en el manifiesto. En **Velas** se utilizan esos
snapshots archivados para dibujar niveles anteriores y actuales, toque,
ruptura, fallo, confirmación y fills.

## Reproducción

En PowerShell desde la raíz del repositorio:

```powershell
$env:MES_PARQUET_DIR = 'C:\DATA\DATOS\MARKET\DATABENTO\MES\parquet\GLBX-20261118-KMQ4R7MY9M-v2'
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.run_mes_fvab --strategy 002 --start 2024-10-07 --end 2024-10-12 --ticks 2 1 0 --commission 0.75 --fee 0 --output artifacts/mes_fvab_002
```

Desarrollo exploratorio usa `--start 2019-05-06 --end 2024-01-01` y
diagnóstico `--start 2024-01-01 --end 2026-01-01`. Ambos usan el estado
exploratorio, un contrato, 0,75 USD de comisión ilustrativa por lado y
cero tasas adicionales. Se rechaza cualquier selección que entre en el
periodo reservado de 2026. Los resultados se comparan por escenario de
slippage, porque comparten el mismo histórico.

La diferencia frente a FVAB-001 combina confirmación de entrada, fuentes
de perfil, gestión de salida y desactivación del TP. Para separar efectos,
un experimento posterior debe fijar el diseño factorial antes de evaluar:
A conserva entradas y salidas originales, B cambia solo las salidas,
C solo las entradas y D cambia ambas. Los datos 2024–2025 ya informaron el
diseño, y su resultado sigue siendo exploratorio.

## Resultados exploratorios

Un contrato, 0,75 USD de comisión por lado y tasas adicionales de cero.
La semana del 7–11 de octubre de 2024 tuvo dos operaciones por escenario,
con netos de −4,25, −9,25 y −14,25 USD a 0, 1 y 2 ticks, respectivamente.
La semana está incluida en el diagnóstico y no aporta una muestra independiente.

| Periodo | Ticks | Operaciones | P&L neto USD | Profit factor | Expectativa R | Drawdown USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Desarrollo | 0 | 588 | −367,00 | 0,959 | −0,034 | 1.753,50 |
| Desarrollo | 1 | 600 | −1.573,75 | 0,842 | −0,087 | 2.287,50 |
| Desarrollo | 2 | 602 | −3.538,00 | 0,687 | −0,169 | 3.662,25 |
| Diagnóstico | 0 | 238 | −1.009,50 | 0,781 | −0,101 | 1.203,25 |
| Diagnóstico | 1 | 241 | −1.454,00 | 0,715 | −0,130 | 1.581,25 |
| Diagnóstico | 2 | 241 | −2.041,50 | 0,626 | −0,186 | 2.153,75 |

A dos ticks, hubo 1.095 y 468 sesiones elegibles, con medias de −3,23 y
−4,36 USD por sesión. Se contabilizaron 2.781 y 1.214 rupturas candidatas,
con fallo confirmado en el 50,6 % y el 53,7 %, y después 814 y 355
confirmaciones direccionales. Se ejecutaron 304 LONG y 298 SHORT en
desarrollo, y 122 LONG y 119 SHORT en diagnóstico. Comisiones: 903,00 y
361,50 USD. Slippage incorporado en los fills: 3.010,00 y 1.205,00 USD.
Los intervalos exploratorios del 95 % para expectativa en USD por
operación, por bloques de cuatro semanas, fueron [−9,65; −1,93] en
desarrollo y [−13,85; −3,03] en diagnóstico. La estabilidad futura queda
por comprobar.

| Origen de entrada | Desarrollo, operaciones / neto USD | Diagnóstico, operaciones / neto USD |
| --- | ---: | ---: |
| PREVIOUS | 183 / −2.117,00 | 79 / −759,75 |
| CURRENT | 419 / −1.421,00 | 162 / −1.281,75 |

| Nivel principal de salida, dos ticks | Desarrollo, n / media USD | Diagnóstico, n / media USD |
| --- | ---: | ---: |
| POC anterior | 68 / +16,04 | 31 / +12,61 |
| VAL anterior | 21 / +28,68 | 11 / +54,18 |
| VAH anterior | 32 / +21,39 | 11 / +30,66 |
| POC actual | 31 / −8,19 | 17 / −12,01 |
| VAL actual | 72 / +0,70 | 21 / −5,61 |
| VAH actual | 64 / −2,59 | 24 / −0,04 |

A dos ticks, las salidas por rechazo sumaron 288 y 115, los stops
191 y 87, y los cierres horarios 123 y 39. MFE/MAE medias fueron
6,98/5,15 puntos en desarrollo y 7,65/5,61 en diagnóstico. Los CSV de
operaciones y las métricas JSON incluyen tiempos de toques y confirmación,
desgloses por dirección y año, y niveles concurrentes. Un P&L favorable de
una cohorte definida por su salida puede reflejar que primero se movió a
favor. Esa media no estima el efecto causal de elegir ese nivel.

### Ejemplos con dos ticks

- **10/10/2024, LONG de perfil anterior.** Ruptura y fallo a las 09:50 NY
  sobre el VAL de 5.814,25. Confirmación y fill en 5.822,25 a las 09:55,
  stop en 5.812,25. Toque observable del POC anterior 5.832,25 a las
  10:15. Rechazo y fill de salida a las 10:20 en 5.827,50.
  P&L neto +24,75 USD.
- **02/01/2024, SHORT de perfil actual.** El snapshot de las 10:00 fijó
  el VAH en 4.784,25. La ruptura cerró a las 10:05, el fallo a las 10:10
  y el fill de las 10:15 fue 4.781,25, con stop en 4.788,25.
  Al entrar se congeló un VAL actual de 4.779,00. El rebote confirmado a
  las 11:05 llevó a un fill de 4.781,75 y −4,00 USD netos. El VAH del
  setup y el VAL de salida provienen de dos snapshots distintos, ambos
  disponibles en su instante.
