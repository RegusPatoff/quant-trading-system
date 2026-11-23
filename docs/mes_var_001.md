# MES-VAR-001 · Current Value Area False Breakout v1.0.0

La hipótesis es que un rechazo del VAH o VAL acumulado actual, seguido de
presión direccional observable en un minuto, puede producir una reversión
explotable con un stop estructural próximo. El experimento es `EXPLORATORY`.
Se usa exclusivamente el histórico local de MES y costes simulados.

Las [pruebas emparejadas de confirmación, coste y continuación](mes_var_001_experiments.md)
se registran como experimentos independientes de esta versión de referencia.

## Arquitectura

`mes_var.py` gestiona los setups, el perfil acumulativo, la autorización y
el estado del stop. La extensión de `mes_fvab.py` reutiliza la misma secuencia
de replay, protección, cálculo de fills, costes, calendario, equity y P&L.
`run_mes_var.py` utiliza el lector Parquet, la publicación atómica del
ejecutor MES y el catálogo SQLite existentes. El dashboard Streamlit
utiliza los mismos gráficos de velas, equity y drawdown.

El contrato es un MES, 0,25 puntos por tick y 5 USD por punto. Las señales
usan exclusivamente el perfil de la sesión actual desde las 09:30 NY.
Se usa `ohlcv_uniform_range_v1` con área contigua del 70 % según
`value_area_expansion_v1`. El perfil OHLCV aproxima la distribución de
volumen y desconoce el volumen transado en cada precio. El POC es diagnóstico.

El primer snapshot disponible es el de las **10:00 NY**, que incluye hasta
la vela de las 09:59. Cada posible rechazo se evalúa con el snapshot
disponible al comenzar su vela. Se guarda el último minuto incluido, la
identidad del contrato, los métodos y los tres niveles. El VAH o VAL de
origen queda congelado durante el episodio y la posición.

Se cruzan los calendarios XNYS y CMES con los minutos observados. Las sesiones
de horario reducido, sin precalentamiento completo o con identidades
mezcladas se excluyen por calidad. Cada nuevo día crea un perfil desde
cero, incluso si hubo rollover entre sesiones. Un hueco tras las 10:00
cancela el setup si faltó una vela esperada y deja indisponible el perfil
acumulado para nuevos candidatos de ese día. Si ya hay posición, se usa la
primera apertura observable del mismo día con prioridad para la protección.
Se registra la cobertura de la tarde y se guarda un perfil final solo
cuando está completa. Ese perfil final se usa para diagnóstico.

## Reglas y orden temporal

| Paso | SHORT | LONG |
| --- | --- | --- |
| Rechazo en una vela de un minuto | HIGH ≥ VAH + 0,50 y CLOSE ≤ VAH − 0,25 | LOW ≤ VAL − 0,50 y CLOSE ≥ VAL + 0,25 |
| Primera confirmación válida entre las dos velas siguientes | Bajista, CLOSE estrictamente menor al LOW del rechazo, cuerpo ≥ 40 % del rango, cierre en el 30 % inferior | Alcista, CLOSE estrictamente mayor al HIGH del rechazo, cuerpo ≥ 40 % del rango, cierre en el 30 % superior |
| Stop | Máximo conocido del episodio + 0,50 | Mínimo conocido del episodio − 0,50 |
| Invalidación posterior a la entrada | CLOSE de un minuto estrictamente sobre VAH congelado | CLOSE de un minuto estrictamente bajo VAL congelado |

La misma barra debe intentar romper y regresar al área. La confirmación
requiere una vela distinta de rango positivo. La primera confirmación
válida genera una señal al cierre. Si ninguna confirma, caduca el setup.
Durante un episodio activo se evalúa ese episodio exclusivamente. En
búsqueda de un setup se descartan las barras que generan ambos sentidos.
El máximo o mínimo adverso se actualiza hasta incluir la confirmación.

1. La autorización usa **CLOSE de la confirmación más slippage adverso**.
   Se exige un riesgo previsto entre **1 y 6 puntos**, inclusive.
2. Si se autoriza, se registra la orden y se simula el fill en el **OPEN
   inmediatamente siguiente** más slippage. El inicio de ese minuto y
   el cierre de la confirmación comparten timestamp. Si falta ese OPEN,
   se cancela la orden. La última apertura elegible es la de las 11:30 NY.
3. El stop se activa desde el fill y se calcula el riesgo efectivo. Si
   sale del rango, se conserva el fill y se solicita el cierre de emergencia
   para el siguiente OPEN observado. El stop sigue activo en la barra de
   entrada. Si el riesgo firmado es cero o negativo, el resultado en R
   queda sin valor y la incidencia se conserva.
4. El stop vigente se evalúa primero. Tras una barra sobrevivida, se
   procesa su cierre para invalidación y sus extremos para trailing. La
   invalidación se ejecuta al siguiente OPEN con slippage. Si al abrir
   ya se ha cruzado el stop vigente, prevalece la protección.
5. Alcanzar **1R favorable** activa el trailing. La distancia parte de
   **0,75R** y se redondea hacia arriba a un número entero de ticks, con
   un alejamiento máximo inferior a un tick frente a la distancia exacta.
   El nivel se alinea al tick hacia mayor protección y solo puede
   mejorar desde el stop vigente. Los cambios entran en vigor al minuto
   siguiente. Un gap adverso se ejecuta a su apertura con slippage.
6. A las **12:00 NY** se cierra al OPEN programado. Si falta esa barra, la
   liquidación usa el primer OPEN posterior observado de la misma sesión.
   Se admite una entrada por sesión y la posición termina ese día.

Cuando un stop se dispara dentro del minuto se usan para las excursiones
los precios observables antes de la salida según el modelo. Se descartan
los extremos de esa barra cuyo orden respecto al stop se desconoce.
El beneficio devuelto es máximo latente observable menos P&L bruto
realizado, truncado a cero. El P&L bruto ya incorpora slippage. El neto
resta comisiones y tasas. El escenario principal usa 2 ticks por lado.

## Reproducción y visor

Con el catálogo local y el snapshot Parquet existentes, desde PowerShell:

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_var --period integration --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_var --period development --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_var --period diagnostic --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -B -m pytest -q -p no:cacheprovider
```

Usa `--dataset` o `MES_PARQUET_DIR` para indicar otra ubicación del mismo
snapshot. El ejecutor adopta 0,75 USD de comisión por contrato y lado y 0 USD
de tasas adicionales salvo que se indiquen valores explícitos. Los runs
están bajo `artifacts/mes_var_001`. Cada ID refleja configuración, datos,
dependencias y huellas de código, y cada manifiesto verifica los archivos.

En **Explorador → MES-VAR-001**, el **Resumen** muestra el embudo, los
costes, los resultados por año y dirección, la distribución del stop y
las curvas de equity y drawdown. **Velas** permite alternar **Operaciones**
y **Setups descartados**. Distingue la vela de rechazo y la de confirmación,
VAH/VAL congelados, fills, stop inicial y evolución del trailing. Los
eventos, señales y operaciones se exportan por separado a `events.csv`,
`signals.csv` y `trades.csv`.

Las reglas de los experimentos anteriores conservan su ruta habitual.
La huella de `mes_fvab.py` cambia al añadir la política de un minuto al
motor compartido. Un replay antiguo efectuado con el código actual puede
obtener otro ID al incorporar esa nueva huella. Sus artefactos archivados
siguen identificados por los manifiestos originales.

## Primeros resultados exploratorios

Se usó el snapshot Databento `GLBX-20261118-KMQ4R7MY9M-v2` con
`GLBX.MDP3`, `MES.n.0` y `ohlcv-1m` sin ajuste. Desarrollo abarca del
6 de mayo de 2019 al 1 de enero de 2024 exclusivo. Diagnóstico abarca
del 1 de enero de 2024 al 1 de enero de 2026 exclusivo. Hubo **1.138**
sesiones elegibles en desarrollo y **485** en diagnóstico. La semana
técnica del 7 al 11 de octubre de 2024 está dentro de diagnóstico.

| Periodo | Ticks por lado | Operaciones | Bruto USD | Neto USD | USD/sesión | Profit factor | Acierto | USD/operación | Drawdown máx. USD | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Desarrollo | 0 | 581 | +618,75 | −252,75 | −0,22 | 0,952 | 47,3 % | −0,44 | 648,25 | `0c47ed5d` |
| Desarrollo | 1 | 555 | −585,00 | −1.417,50 | −1,25 | 0,755 | 44,1 % | −2,55 | 1.519,25 | `8d40e5b3` |
| **Desarrollo** | **2** | **528** | **−2.092,50** | **−2.884,50** | **−2,53** | **0,562** | **39,6 %** | **−5,46** | **2.953,75** | `582b51a3` |
| Diagnóstico | 0 | 211 | +18,75 | −297,75 | −0,61 | 0,864 | 46,9 % | −1,41 | 510,50 | `1bddc98c` |
| Diagnóstico | 1 | 198 | −397,50 | −694,50 | −1,43 | 0,706 | 43,4 % | −3,51 | 863,00 | `e15a4a8e` |
| **Diagnóstico** | **2** | **190** | **−736,25** | **−1.021,25** | **−2,11** | **0,594** | **42,6 %** | **−5,38** | **1.145,50** | `9fd6e943` |

En integración hubo 3, 2 y 2 operaciones con 0, 1 y 2 ticks, con −82,00,
−59,25 y −28,00 USD respectivamente. La misma semana, repetida en otra
carpeta, reprodujo los tres IDs y las huellas de los diez archivos de
cada manifiesto.

### Embudo

Los intentos cuentan cada sentido que alcanza el umbral de ruptura al
buscar un setup. Una barra ambigua puede aportar dos rechazos válidos y
cero setups. La búsqueda termina tras el primer fill de cada sesión.
Cambiar el slippage cambia la autorización y, por tanto, qué parte de
la sesión sigue disponible para detectar otros episodios.

| Periodo · ticks | Intentos | Rechazos válidos | Ambiguas | Confirman primera / segunda | Caducan | Riesgo previo | Fills | Incidentes tras fill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Desarrollo · 0 | 35.775 | 3.479 | 5 | 644 / 373 | 2.427 | 436 | 581 | 11 |
| Desarrollo · 1 | 36.624 | 3.572 | 5 | 655 / 381 | 2.499 | 481 | 555 | 9 |
| Desarrollo · 2 | 37.509 | 3.668 | 5 | 667 / 391 | 2.570 | 530 | 528 | 3 |
| Diagnóstico · 0 | 16.221 | 1.730 | 11 | 268 / 198 | 1.226 | 255 | 211 | 4 |
| Diagnóstico · 1 | 16.632 | 1.765 | 11 | 276 / 202 | 1.249 | 280 | 198 | 0 |
| Diagnóstico · 2 | 16.834 | 1.797 | 11 | 279 / 207 | 1.273 | 296 | 190 | 2 |

Los setups de fin de ventana tienen su propio evento, separado de las
caducidades tras dos velas. En diagnóstico a 2 ticks hubo 16. El filtro
previo de riesgo descartó el 60,9 % de las 486 confirmaciones. Los 190
fills representaron el 39,2 % de sesiones elegibles.

### Dirección y año

| Periodo · ticks | LONG · operaciones / neto USD | SHORT · operaciones / neto USD |
| --- | ---: | ---: |
| Desarrollo · 0 | 272 / −189,25 | 309 / −63,50 |
| Desarrollo · 1 | 264 / −681,00 | 291 / −736,50 |
| Desarrollo · 2 | 257 / −1.423,00 | 271 / −1.461,50 |
| Diagnóstico · 0 | 104 / −109,75 | 107 / −188,00 |
| Diagnóstico · 1 | 100 / −295,00 | 98 / −399,50 |
| Diagnóstico · 2 | 96 / −580,25 | 94 / −441,00 |

| Año · 2 ticks | Operaciones | Neto USD |
| --- | ---: | ---: |
| 2019 parcial | 83 | −589,50 |
| 2020 | 122 | −530,50 |
| 2021 | 119 | −1.041,00 |
| 2022 | 71 | −201,50 |
| 2023 | 133 | −522,00 |
| 2024 | 119 | −648,50 |
| 2025 | 71 | −372,75 |

### Stop, excursiones y salidas a 2 ticks

| Medida | Desarrollo | Diagnóstico |
| --- | ---: | ---: |
| Stop inicial medio · ticks | 17,21 | 18,62 |
| Stop inicial · mín / p25 / mediana / p75 / máx | 8 / 14 / 17 / 20 / 27 | 9 / 16 / 19 / 22 / 25 |
| Duración media · minutos | 13,64 | 11,03 |
| Exposición total · minutos | 7.200 | 2.095 |
| MFE / MAE medios · puntos | 3,82 / 2,86 | 4,23 / 3,18 |
| MFE / MAE medios · R | 0,855 / 0,679 | 0,906 / 0,687 |
| Operaciones con al menos 1R observable | 215 | 81 |
| Activaciones del trailing | 215 | 81 |
| Beneficio devuelto bruto · USD | 12.165,00 | 4.751,25 |
| Expectativa neta · R | −0,298 | −0,242 |
| Comisiones / slippage · USD | 792,00 / 2.640,00 | 285,00 / 950,00 |
| Stop original · n / neto USD | 134 / −3.374,75 | 57 / −1.570,50 |
| Trailing · n / neto USD | 209 / +3.461,50 | 81 / +1.486,00 |
| Invalidación VAH o VAL · n / neto USD | 169 / −3.173,50 | 48 / −912,00 |
| Mediodía · n / neto USD | 13 / +205,50 | 2 / −15,50 |
| Emergencia · n / neto USD | 3 / −3,25 | 2 / −9,25 |

Las distancias superiores a 24 ticks corresponden a fills de emergencia
conservados. El porcentaje de exposición dentro de las dos horas
10:00–12:00 por sesión elegible fue 5,27 % en desarrollo y 3,60 % en
diagnóstico. El dashboard traza la equity mark-to-market y su drawdown
a partir del `equity.csv` de cada escenario.

### Ejemplos de diagnóstico a 2 ticks

- **SHORT ganador, 7 de mayo de 2025.** La vela de las 10:45 NY marcó
  máximo de 5.655,25 y cerró en 5.654,00, por debajo del VAH congelado de
  5.654,50. La primera vela posterior no confirmó. La de las 10:47 cerró
  en 5.650,75, con cuerpo del 76,9 % y cierre en el 15,4 % inferior del
  rango. Fill 5.650,50 a las 10:48, stop inicial 5.655,75 y riesgo de 5,25
  puntos. El trailing entró en vigor a las 10:50, bajó hasta 5.632,00
  y se ejecutó a 5.632,50 a las 10:56. **Neto +88,50 USD**.
- **LONG perdedor, 26 de septiembre de 2025.** La vela de las 10:39 NY
  bajó a 6.671,00 frente al VAL congelado de 6.671,75 y cerró en 6.673,00.
  La primera vela posterior cerró en su máximo de 6.676,00, con cuerpo
  del 68,4 %. Fill 6.676,50 a las 10:41 y stop inicial 6.670,50, justo
  6 puntos de riesgo. El MFE observable fue de 1,75 puntos y el stop
  se ejecutó a 6.670,00 a las 10:46. **Neto −34,00 USD**.

### Interpretación y próxima hipótesis

Los seis escenarios largos pierden dinero después de costes. A 2 ticks,
el P&L bruto también es negativo en ambos periodos y los intervalos
exploratorios de expectativa en USD por operación fueron de **−6,89 a
−3,77** en desarrollo y **−8,79 a −1,67** en diagnóstico. Proceden de
remuestras de bloques circulares de cuatro semanas. El neto por tipo
de salida describe operaciones seleccionadas por su propia trayectoria.
Las salidas con trailing positivo coexisten con pérdidas mayores por
stops e invalidaciones.

El primer contraste posterior sería medir el desplazamiento favorable y
adverso después de confirmar, frente a minutos comparables por hora y
volatilidad previa, con una ventana y una métrica fijadas de antemano.
Eso ayudaría a distinguir una reversión débil de una gestión que devuelve
gran parte del movimiento. Ambos periodos son exploratorios y 2024–2025 ya
influyó en el diseño. La reserva de 2026 queda fuera.

## Verificación

La batería completa de pytest pasó **258 pruebas**, con 84 avisos de
deprecación de pandas. Incluye pruebas sintéticas de perfil causal, horario
de verano, rollover, confirmación simétrica, autorización previa al fill,
emergencia, prioridad de protección, trailing y reproducción del catálogo.
Streamlit AppTest comprobó el resumen y los visores de operaciones y
descartes con fixtures sintéticos y con un run local de diagnóstico. Se
verificaron los manifiestos de las nueve ejecuciones de MES-VAR-001 y
los de los runs archivados F1 `b1b413fc` y C `9510e8a0`.

## Variante con stop por nivel congelado · v1.1.0

El catálogo registra **MES-VAR-001-LEVEL-STOP** como experimento hijo.
El stop inicial del LONG queda en el VAL congelado menos dos ticks. El
del SHORT queda en el VAH congelado más dos ticks. La autorización sigue
estimando el riesgo con el cierre de confirmación y el slippage esperado.
El riesgo real se mide desde el fill y determina tanto la activación de
trailing a 1R como su distancia de 0,75R. Al cambiar el stop puede cambiar
qué señales cumplen el intervalo de riesgo y, por tanto, qué entrada
ocupa cada sesión.

Desde PowerShell, con el snapshot y el catálogo locales:

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_var --period integration --level-stop --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_var --period development --level-stop --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_var --period diagnostic --level-stop --ticks 2 1 0
```

El dashboard permite abrir los runs de esta variante en **Explorador**,
**Velas** y **Comparador**. Los artefactos nuevos se guardan en
`artifacts/mes_var_001_level_stop`. La opción `--level-stop` activa la
política de la v1.1.0. La ampliación del ejecutor cambia la huella de su
archivo y puede dar un ID distinto al repetir la v1.0.0 desde este código.
Los IDs archivados siguen vinculados a sus manifiestos originales.

| Periodo | Ticks por lado | Operaciones original → variante | Neto original USD | Neto variante USD | Delta USD | Run variante |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 2019–2023 | 0 | 581 → 695 | −252,75 | −1.210,00 | −957,25 | `74c5d44e` |
| 2019–2023 | 1 | 555 → 684 | −1.417,50 | −3.049,75 | −1.632,25 | `3da8c8b4` |
| 2019–2023 | 2 | 528 → 671 | −2.884,50 | −4.456,50 | −1.572,00 | `65b37c88` |
| 2024–2025 | 0 | 211 → 276 | −297,75 | −107,75 | +190,00 | `055c64a8` |
| 2024–2025 | 1 | 198 → 267 | −694,50 | −770,50 | −76,00 | `047d3108` |
| 2024–2025 | 2 | 190 → 257 | −1.021,25 | −1.286,75 | −265,50 | `501707e7` |

A 2 ticks el stop medio bajó de 17,21 a 14,75 ticks en desarrollo y de
18,62 a 15,96 en diagnóstico. Los rechazos por riesgo antes de enviar
la orden bajaron de 530 a 246 y de 296 a 154, respectivamente. Las
operaciones con entrada común perdieron 163,75 y 142,50 USD adicionales.
Las entradas exclusivas de la variante sumaron −1.691,50 USD en
desarrollo y −171,75 USD en diagnóstico. Las entradas exclusivas del
original habían sumado −283,25 y −48,75 USD.

El delta emparejado a 2 ticks fue de −1,38 USD por sesión en desarrollo,
con IC 95 % de −2,14 a −0,63, y de −0,55 USD en diagnóstico, con IC de
−1,66 a +0,63. Se incluyeron las sesiones elegibles sin entrada y se
remuestrearon bloques emparejados de cuatro semanas. El resultado a
0 ticks en diagnóstico mejora frente al control y sigue siendo negativo.

La repetición de 0 ticks confirma los dos casos del diseño. El LONG
del 07/05/2019 pasa de −29,00 a −19,00 USD con el stop en 2.890,00.
El LONG del 09/05/2019 a las 11:13 NY pasa de −24,00 a +3,50 USD al
salir por trailing. Son ejemplos retrospectivos.

Se registraron seis corridas exploratorias y tres de integración. Pasaron
261 pruebas de pytest y se comprobó el resumen y el visor de la variante
con Streamlit AppTest.
