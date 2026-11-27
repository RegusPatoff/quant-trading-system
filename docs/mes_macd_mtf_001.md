# MES-MACD-MTF-001 · MACD multitemporal con ATR

## BASE con una sola temporalidad

`MES-MACD-MTF-001-BASE` puede ejecutar toda la operativa con velas de **1
minuto** o **5 minutos**. Cada run calcula EMA(12), EMA(26), Signal SMA(9)
y ATR(14) sobre la resolución elegida. Entra con un cruce confirmado en
la apertura de la siguiente vela de esa resolución. Usa también esas
velas para comprobar stop, objetivo, cruce contrario y salida horaria.

En el run de cinco minutos, cada vela OHLCV requiere los cinco minutos
de origen. Si falta la vela de entrada, la señal se cancela. Si falta
una vela durante la posición, el motor liquida según su política de gaps
en la siguiente apertura observable. El stop tiene prioridad si la
misma vela toca stop y objetivo con secuencia desconocida. El toque se
registra al cierre de la vela, salvo la ejecución a su apertura cuando
el precio abre más allá del stop. Los minutos de origen se usan para
construir las velas de cinco minutos.

Los escenarios de **0, 1 y 2 ticks por lado** se registran por separado,
con la misma comisión y sin filtro de color. El visor de cada run dibuja
las velas utilizadas para ejecutar y marca el cruce en su instante de
confirmación. Los periodos de desarrollo (2019–2023) y diagnóstico
(2024–2025) se ejecutan por separado. Desde PowerShell, con
`$env:MES_PARQUET_DIR` establecido al snapshot local:

```powershell
foreach ($period in 'development', 'diagnostic') {
    foreach ($timeframe in 1, 5) {
        conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --base-timeframe $timeframe --ticks 0 1 2
        if ($LASTEXITCODE -ne 0) { throw "Falló MACD BASE ($period, $timeframe min)" }
    }
}
```

## Ajuste 1 · Filtro de línea cero

`MES-MACD-MTF-001-ZERO` aplica un filtro al cruce de entrada en la vela
confirmada. Autoriza LONG con `MACD > 0` y SHORT con `MACD < 0`. El valor
cero exacto rechaza ambas direcciones. El filtro consulta la línea MACD.
El cruce contrario sigue cerrando la posición según las reglas de BASE.
Una señal filtrada deja disponible el cupo de una operación por sesión.

Se empareja cada run con el BASE archivado del mismo periodo, resolución,
datos y costes. El catálogo guarda el ID del control. `paired_sessions.csv`
incluye el P&L de ambos runs por sesión, incluso en días sin operaciones.
Desde PowerShell, con `$env:MES_PARQUET_DIR` establecido al snapshot local:

```powershell
foreach ($period in 'development', 'diagnostic') {
    foreach ($timeframe in 1, 5) {
        conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --zero-line-timeframe $timeframe --ticks 0 1 2
        if ($LASTEXITCODE -ne 0) { throw "Falló MACD ZERO ($period, $timeframe min)" }
    }
}
```

## Salida por pérdida de momentum

`MES-MACD-MTF-001-MOMENTUM-EXIT` conserva las entradas, la protección
y los costes de BASE. Una posición activa esta salida al observar un
movimiento favorable de al menos 1R desde el fill. 1R es la distancia
inicial al stop. Se registra la apertura si el umbral ya está alcanzado
al abrir la vela, o el cierre si solo se conoce el toque por el OHLC.
La activación persiste durante el resto de la operación. En una vela de
salida se cuentan los precios observables antes del cierre de la posición.

Al cerrar una vela, si +1R ya es observable, se evalúan los tres valores
cerrados y consecutivos del histograma. Para LONG, `0 < hist[t] < hist[t-1]
< hist[t-2]`. Para SHORT, `hist[t-2] < hist[t-1] < hist[t] < 0`. Puede
confirmarse en el mismo cierre en que se observa +1R. Se ejecuta a la
apertura siguiente con slippage. La protección existente conserva su
prioridad. El horario, los gaps y el cruce contrario se gestionan como en
BASE. En 5 minutos se usan únicamente sus velas OHLCV agregadas.

`paired_trades.csv` compara cada posición con la misma entrada BASE.
Un stop evitado o un objetivo 2R perdido es una salida anticipada por
momentum cuyo par BASE terminó por ese motivo. Beneficio devuelto es
la diferencia en USD entre la máxima excursión favorable observable y
el P&L bruto realizado, que ya incorpora el slippage de los fills.
El dashboard compara este importe entre ambos brazos en las operaciones
con salida anticipada.

Para reproducir los emparejamientos con el BASE archivado y
`$env:MES_PARQUET_DIR` establecido al snapshot local:

```powershell
foreach ($period in 'development', 'diagnostic') {
    foreach ($timeframe in 1, 5) {
        conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --momentum-exit-timeframe $timeframe --ticks 0 1 2
        if ($LASTEXITCODE -ne 0) { throw "Falló MACD MOMENTUM-EXIT ($period, $timeframe min)" }
    }
}
```

### Resultados emparejados de momentum

Las flechas indican BASE → MOMENTUM-EXIT. P&L, drawdown y beneficio
devuelto se expresan en USD. El beneficio devuelto corresponde a las
operaciones que la variante cerró anticipadamente.

| Periodo | Min | Ticks por lado | P&L neto | Profit factor | Drawdown máximo | Cierres anticipados | Stops evitados | Objetivos 2R perdidos | Beneficio devuelto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019–2023 | 1 | 0 | −1.995,75 → −1.688,25 | 0,851 → 0,863 | 2.101,00 → 1.780,25 | 354 | 23 | 89 | 7.833,75 → 5.746,25 |
| 2019–2023 | 1 | 1 | −4.368,25 → −4.058,25 | 0,711 → 0,713 | 4.426,00 → 4.128,50 | 321 | 16 | 80 | 7.302,50 → 5.475,00 |
| 2019–2023 | 1 | 2 | −6.960,75 → −6.769,50 | 0,590 → 0,575 | 7.008,50 → 6.829,75 | 293 | 13 | 78 | 6.966,25 → 5.270,00 |
| 2019–2023 | 5 | 0 | −2.629,75 → −2.426,00 | 0,823 → 0,828 | 3.073,75 → 2.848,75 | 181 | 8 | 24 | 6.071,25 → 4.860,00 |
| 2019–2023 | 5 | 1 | −4.438,50 → −4.381,00 | 0,723 → 0,713 | 4.542,00 → 4.495,50 | 174 | 9 | 25 | 5.843,75 → 4.787,50 |
| 2019–2023 | 5 | 2 | −6.464,75 → −6.396,00 | 0,627 → 0,614 | 6.484,50 → 6.429,50 | 159 | 10 | 24 | 5.611,25 → 4.618,75 |
| 2024–2025 | 1 | 0 | −488,50 → −817,25 | 0,926 → 0,867 | 834,75 → 989,75 | 154 | 7 | 40 | 3.800,00 → 3.082,50 |
| 2024–2025 | 1 | 1 | −1.601,00 → −1.826,00 | 0,783 → 0,734 | 1.735,50 → 1.949,50 | 150 | 5 | 39 | 3.866,25 → 3.140,00 |
| 2024–2025 | 1 | 2 | −2.652,25 → −3.026,00 | 0,673 → 0,602 | 2.770,50 → 3.129,25 | 143 | 6 | 41 | 3.737,50 → 3.160,00 |
| 2024–2025 | 5 | 0 | +1.388,00 → +753,00 | 1,251 → 1,141 | 364,75 → 444,75 | 77 | 3 | 19 | 2.375,00 → 2.370,00 |
| 2024–2025 | 5 | 1 | +521,75 → −89,50 | 1,086 → 0,985 | 430,75 → 567,75 | 76 | 4 | 20 | 2.355,00 → 2.301,25 |
| 2024–2025 | 5 | 2 | −38,25 → −624,50 | 0,994 → 0,899 | 490,75 → 869,50 | 73 | 4 | 20 | 2.287,50 → 2.250,00 |

La diferencia favorable de P&L de 2019–2023 se invierte en 2024–2025
en las dos temporalidades y los tres escenarios de costes. A 2 ticks, el
IC 95 % exploratorio en 5 minutos para 2024–2025 va de −2,18 a −0,30 USD
por sesión. En 1 minuto incluye cero. El profit factor cae en las dos
temporalidades y los dos periodos a 2 ticks.

## Filtro de área de valor actual

`MES-MACD-MTF-001-VALUE` usa las reglas de BASE con un filtro al cierre
de la vela del cruce. Un LONG requiere `high >= VAH` y un SHORT requiere
`low <= VAL`. Estas comparaciones incluyen el toque exacto y el cierre
más allá del nivel. El cruce y el toque se evalúan en la misma vela.
La simulación de entrada sigue usando la apertura inmediatamente posterior.

En cada cruce evaluado, el Volume Profile acumula las velas desde las
09:30 NY, incluida la última que termina al abrir la vela de señal. El
run usa su propia resolución para este cálculo. El área de valor del 70 %
reutiliza el reparto uniforme de volumen OHLCV y la expansión desde POC
del repositorio. Una sesión con algún hueco en ese tramo o con volumen
acumulado cero carece de un perfil válido para la señal. El archivo de
señales distingue ese caso del rechazo por VAH/VAL. Guarda los límites,
el extremo de la vela y el timestamp del snapshot usado. En el visor,
los niveles se muestran durante la vela a la que se aplicaron.

Cada run se empareja con BASE archivado de la misma resolución, periodo,
datos y costes. Con `$env:MES_PARQUET_DIR` apuntando al snapshot local:

```powershell
foreach ($period in 'development', 'diagnostic') {
    foreach ($timeframe in 1, 5) {
        conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --value-timeframe $timeframe --ticks 0 1 2
        if ($LASTEXITCODE -ne 0) { throw "Falló MACD VALUE ($period, $timeframe min)" }
    }
}
```

## Auditoría de VALUE con ejecución de un minuto

Los experimentos `MES-MACD-MTF-001-BASE-AUDIT-5M1M` y
`MES-MACD-MTF-001-VALUE-AUDIT-5M1M` usan las mismas señales MACD, ATR y
reglas de entrada de los runs archivados de cinco minutos. Los niveles
VAH/VAL de VALUE siguen usando el perfil de cinco minutos, congelado al
abrir la vela de señal. El fill de entrada utiliza la apertura de un
minuto que comienza tras confirmarse la señal. Stop y objetivo se
evalúan en los minutos desde el fill. Si se tocan ambos dentro del mismo
minuto y el OHLC deja el orden indeterminado, se prioriza el stop.

Se etiqueta **BREAKOUT** si el cruce cierra estrictamente por encima de
VAH en LONG o por debajo de VAL en SHORT. **TEST** es un toque del nivel
que cierra en él o del lado interior. La igualdad con el nivel se
clasifica como TEST. Las dos etiquetas se calculan al cierre y se usan
para describir los resultados. También se etiquetan los cruces que el
límite de sesión deja fuera de la operativa. El P&L y las métricas por
grupo usan solo sus operaciones ejecutadas. El drawdown por grupo es
realizado y las excursiones se expresan en puntos y R.

Las comparaciones emparejan por sesión elegible, asignando cero a los
días sin trades. El IC exploratorio del 95 % está en USD por sesión. Se
calcula con 5.000 remuestras de bloques circulares de cuatro semanas.
Los CSV `execution_trades.csv`, `filter_trades.csv` y
`slippage_trades.csv` identifican los cambios de selección, fill y motivo
de salida. Los CSV de sesión concilian el P&L y miden cómo cambia el
efecto del filtro al pasar de ejecución de cinco minutos a un minuto.

```powershell
foreach ($period in 'development', 'diagnostic') {
    conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --audit-value-execution --ticks 0 1 2
    if ($LASTEXITCODE -ne 0) { throw "Falló auditoría MACD VALUE ($period)" }
}
```

## MACD VALUE BREAKOUT

`MES-MACD-MTF-001-VALUE-BREAKOUT` conserva las reglas de VALUE y exige
que la propia vela cerrada del cruce termine fuera del área de valor.
Para LONG, `close > VAH`. Para SHORT, `close < VAL`. Una vela que cierra
exactamente en el nivel se descarta. El perfil queda congelado a la
apertura de esa misma vela. Si la señal es válida, la entrada se simula
en la siguiente apertura elegible. Una señal descartada deja disponible
el cupo de una operación por sesión.

Cada ejecución usa su control VALUE archivado con idéntica resolución de
indicador, perfil y ejecución, e iguales periodos y costes. Las opciones
son `1m`, `5m` y `5m1m`. La tercera mantiene indicador y perfil de cinco
minutos y ejecuta con minutos originales. `paired_sessions.csv` incluye
el delta de P&L por sesión y `paired_trades.csv` identifica las sesiones
descartadas y las que tomaron otro cruce. Los periodos ya se examinaron
en la auditoría TEST/BREAKOUT que motivó este experimento.

Con `$env:MES_PARQUET_DIR` apuntando al snapshot local:

```powershell
foreach ($period in 'development', 'diagnostic') {
    foreach ($execution in '5m1m', '5m', '1m') {
        conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --value-breakout-execution $execution --ticks 0 1 2
        if ($LASTEXITCODE -ne 0) { throw "Falló MACD VALUE BREAKOUT ($period, $execution)" }
    }
}
```

## VALUE BREAKOUT con salida por momentum de una vela

`MES-MACD-MTF-001-VALUE-BREAKOUT-MOMENTUM-EXIT` usa velas de cinco
minutos para indicador, perfil, entrada y ejecución. Conserva las
entradas de VALUE-BREAKOUT. La regla de salida está habilitada desde
el fill. Al cerrar una vela posterior al fill, una caída estricta del
histograma frente al cierre anterior pide salir de un LONG. Un aumento
estricto pide salir de un SHORT. La regla admite ambos signos del
histograma y exige dos cierres consecutivos del mismo segmento.

La salida por momentum se ejecuta en la apertura siguiente con slippage.
El cruce contrario, el cierre horario y las protecciones ya alcanzadas
conservan la prioridad que les da el motor. El CSV de operaciones
registra el instante del fill y el cierre que confirmó el momentum.
Los pares corresponden al VALUE-BREAKOUT archivado íntegro de cinco
minutos. Para reproducirlos, con `$env:MES_PARQUET_DIR` establecido:

```powershell
foreach ($period in 'development', 'diagnostic') {
    conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --value-breakout-momentum-exit --ticks 0 1 2
    if ($LASTEXITCODE -ne 0) { throw "Falló MACD VALUE BREAKOUT MOMENTUM EXIT ($period)" }
}
```

## VALUE BREAKOUT con stop al precio de entrada

`MES-MACD-MTF-001-VALUE-BREAKOUT-BREAKEVEN-STOP` conserva las señales,
los fills y las salidas de VALUE-BREAKOUT íntegro de cinco minutos. Si
la posición sigue abierta cuando una vela **cierra a +1R o más** desde
el fill, el stop pasa al precio efectivo de entrada para la siguiente
apertura. 1R es la distancia entre el fill y el stop inicial de ATR.
Un toque intrabar de +1R sin cierre suficiente mantiene el stop inicial.
El objetivo de 2R y las salidas por cruce contrario y por horario
conservan su lógica. El slippage, los gaps y las comisiones pueden
producir pérdidas netas en las salidas por el stop actualizado.

El CSV registra cuándo se activa y qué cierre lo activa. El dashboard
muestra ambos niveles y los resultados emparejados con VALUE-BREAKOUT,
incluidos los stops de ATR evitados y los objetivos de 2R perdidos.
Los dos periodos son exploratorios. Para reproducir, con
`$env:MES_PARQUET_DIR` establecido:

```powershell
foreach ($period in 'development', 'diagnostic') {
    conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --value-breakout-breakeven-stop --ticks 0 1 2
    if ($LASTEXITCODE -ne 0) { throw "Falló el experimento de stop al precio de entrada ($period)" }
}
```

### Stop al precio de entrada tras tocar +1R

`MES-MACD-MTF-001-VALUE-BREAKOUT-BREAKEVEN-STOP-TOUCH` se compara con
`BREAKEVEN-STOP` por cierre. En velas de cinco minutos, un LONG activa el
ajuste si el máximo alcanza `fill + 1R`. Un SHORT lo activa si el mínimo
alcanza `fill - 1R`. El motor evalúa la vela al cierre, después de aplicar
las protecciones vigentes. Si la posición sigue abierta, mueve el stop al
fill una sola vez y aplica el nuevo nivel desde la apertura siguiente.
El CSV guarda el extremo y el cierre de la vela de activación.

Para ejecutar los dos periodos exploratorios con `MES_PARQUET_DIR` definido:

```powershell
foreach ($period in 'development', 'diagnostic') {
    conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --value-breakout-breakeven-stop-touch --ticks 0 1 2
    if ($LASTEXITCODE -ne 0) { throw "Falló el experimento de stop a entrada por toque ($period)" }
}
```

### VALUE-BREAKOUT con varias entradas por sesión

`MES-MACD-MTF-001-VALUE-BREAKOUT-MULTI-ENTRY` permite repetir entradas
dentro del horario original con una posición abierta como máximo. Cada
nueva entrada exige un cruce MACD y un cierre fuera del VAH o VAL causal,
con las mismas reglas de riesgo, salida y costes de VALUE-BREAKOUT. Si
una señal válida coincide con un cierre ejecutado en la apertura, la
nueva entrada puede usarse en esa apertura después del cierre. Una salida
intrabar no permite recuperar una señal cuya apertura ya pasó.

El registro compara cada variante con VALUE-BREAKOUT del mismo periodo,
resolución y slippage. Verifica que la primera operación de cada sesión es
idéntica y separa el P&L de las entradas adicionales. Con `MES_PARQUET_DIR`
definido, para velas de cinco minutos se usa `--value-breakout-multi-entry 5m`
en `quant_trading.research.run_mes_macd_mtf`.

### MULTI-ENTRY con horario regular ampliado

`MES-MACD-MTF-001-VALUE-BREAKOUT-MULTI-ENTRY-FULL-SESSION` usa velas de
cinco minutos. Evalúa entradas de **10:00 a 15:30 NY**, ambas inclusive,
y liquida en la apertura de las **15:55 NY** si sigue abierta una posición.
Cada nueva entrada usa el perfil acumulado que estaba disponible antes
de la vela de señal. Se permite una posición a la vez.

Compara contra MULTI-ENTRY archivado con el mismo periodo, datos y costes.
El resumen del dashboard desglosa las operaciones y el P&L por hora NY.
`paired_sessions.csv` registra el número de operaciones y el P&L diarios
de ambos horarios. Para ejecutar la variante, con `MES_PARQUET_DIR` definido:

```powershell
foreach ($period in 'development', 'diagnostic') {
    conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --value-breakout-full-session --ticks 0 1 2
    if ($LASTEXITCODE -ne 0) { throw "Falló el experimento de horario regular ampliado ($period)" }
}
```

### VALUE-REVERSAL con confirmación en la vela del toque

`MES-MACD-MTF-001-VALUE-REVERSAL` cambia las entradas de
`VALUE-BREAKOUT-MULTI-ENTRY-FULL-SESSION`. Evalúa una sola vela cerrada de
5 minutos y usa el perfil acumulado anterior a su apertura.

- LONG requiere mínimo `<= VAL`, cierre `> apertura` e histograma negativo
  que aumente. La distancia a cero dividida por el último incremento debe
  ser `<= 1` por defecto. Las dos velas deben ser consecutivas y del mismo
  segmento MACD. El cociente utiliza únicamente los dos histogramas cerrados.
- SHORT requiere máximo `>= VAH`, cierre `< apertura`, histograma negativo y
  cruce bajista en esa vela o en la inmediatamente anterior del mismo segmento.

El fill se simula en la siguiente apertura de cinco minutos. Se conservan las
salidas de FULL-SESSION, incluidas las basadas en cruces MACD reales, el stop
de ATR, el objetivo 2R y la liquidación a las 15:55 NY. La prueba usa el valor
1 para el umbral LONG y compara ambos periodos exploratorios con 0, 1 y 2 ticks.
Con `MES_PARQUET_DIR` definido:

```powershell
foreach ($period in 'development', 'diagnostic') {
    conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_macd_mtf --period $period --value-reversal --max-bars-to-zero 1 --ticks 0 1 2
    if ($LASTEXITCODE -ne 0) { throw "Falló VALUE-REVERSAL ($period)" }
}
```

### VALUE-REVERSAL-PRE-CROSS

`MES-MACD-MTF-001-VALUE-REVERSAL-PRE-CROSS` compara unas entradas nuevas
con el mismo `VALUE-BREAKOUT-MULTI-ENTRY-FULL-SESSION`. El LONG exige
`low < VAL`, `close > open` e histograma negativo y estrictamente creciente.
El SHORT exige `high > VAH`, `close < open` e histograma positivo y
estrictamente decreciente. Se comparan velas adyacentes de 5 minutos del
mismo segmento. El perfil se fija antes de la vela de señal.
Se conserva la ejecución en la siguiente apertura y la gestión original.
La señal no exige un cruce ni un umbral adicional de distancia a cero.

Con `MES_PARQUET_DIR` definido, utiliza `--value-pre-cross-reversal`
para los periodos `development` y `diagnostic` con `--ticks 0 1 2`.

### Calibración PRE-CROSS del 2 de enero de 2024

`MES-MACD-MTF-001-VALUE-REVERSAL-PRE-CROSS-JAN02-TUNED` selecciona parámetros
usando exclusivamente esa sesión a 2 ticks por lado. Primero prueba 20
combinaciones de penetración mínima del VAH/VAL en ATR y reducción mínima
de la magnitud del histograma respecto a la vela anterior. Después, con las
entradas escogidas, prueba 15 combinaciones de objetivo en R y activación
opcional del stop en el fill tras un cierre favorable. El stop actualizado
se aplica desde la siguiente apertura. El objetivo se redondea hacia fuera
al tick siguiente cuando corresponde. Se conserva el stop ATR inicial.

Cada etapa maximiza el P&L neto entre las configuraciones que operan y cuyo
drawdown no supera el de la etapa anterior. Los empates favorecen el menor
drawdown y después menos operaciones. El runner archiva la rejilla completa
y compara el ajuste fijo con PRE-CROSS. También informa del P&L sin el día
de diseño. Los históricos restantes son exploratorios. Para reproducir,
utiliza `--value-pre-cross-tuned --ticks 2 1 0` en `development` y `diagnostic`.

## Ensayo multitemporal original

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
**Velas de precio** permite alternar entre dos vistas. En **1 minuto**,
el MACD se actualiza al cierre de cada bloque y las líneas conservan el
último valor confirmado entre cierres. En **5 minutos (MACD)**, el visor
usa las velas agregadas del indicador y dibuja cada valor sobre su vela
de origen, fechada por su apertura. El punto de cruce se dibuja sobre
Signal y su tooltip muestra el intervalo completo. La señal y los fills
se muestran en sus timestamps registrados en ambas vistas.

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
