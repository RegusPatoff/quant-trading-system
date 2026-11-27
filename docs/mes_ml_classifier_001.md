# MES-ML-CLASSIFIER-001

La hipótesis es que el histograma MACD, la variación de RSI y la distancia
a EMA9 contienen información suficiente para identificar oportunidades
LONG y SHORT después de costes en MES. El experimento usa Databento
`GLBX.MDP3`, `MES.n.0`, `ohlcv-1m` sin ajuste, tick de 0,25 y 5 USD por
punto. Su primera configuración usa velas completas de 5 minutos para
features, señales y fills. La alternativa de 1 minuto requiere un modelo
independiente y se selecciona con `--timeframe 1`.

## Componentes

- `mes_ml_classifier.py` calcula las tres features, ajusta y carga los
  clasificadores y adapta sus decisiones al replay de sesiones.
- `mes_ml_labels.py` etiqueta retrospectivamente los datos de cada
  partición y guarda los eventos de máximos y mínimos.
- `run_mes_ml_classifier.py` consume el Parquet local, publica los
  manifiestos y los resultados inmutables, y registra las comparaciones.
- El experimento reutiliza la preparación de velas, MACD y gestión ATR
  de `mes_macd_mtf.py`, la ejecución `mes_fvab.simulate_session`, el
  catálogo SQLite y el dashboard existentes.

### Features y calentamiento

El orden fijo de las tres columnas es `macd_diff`, `rsi_change`,
`price_vs_ema9`. El histograma usa EMA12 − EMA26 y SMA9 de esa diferencia.
Todas las EMA se inicializan con el primer cierre del segmento. El RSI
de Wilder parte de la media de las primeras 14 variaciones, usa
`alpha=1/14` y vale 50 si la ganancia y la pérdida medias son cero.
Para `rsi_change` hace falta además un segundo RSI. La distancia al
EMA9 del precio se divide por el cierre de la vela. Las filas con una
feature no disponible quedan fuera de entrenamiento e inferencia.

Se reutilizan los segmentos, calendarios, rollovers y exclusiones de
MACD-BASE. Se permite hasta 14 días previos de calentamiento cuando el
snapshot los cubre. Las EMA y el RSI conservan su estado únicamente
cuando el segmento existente lo permite. El cierre de la vela activa
la inferencia y queda registrado aparte de la apertura de esa vela.

### Etiquetas retrospectivas y fronteras

La división se hace antes de llamar a SciPy. Dentro de cada partición
se etiqueta cada segmento continuo de una misma sesión y contrato.
`find_peaks` usa prominencia de 1 punto y distancia de 10 velas
separadamente en máximos y mínimos. Solo se aceptan extremos si el
desplazamiento favorable de alguno de los diez cierres siguientes
alcanza el 0,2 %. El resultado se propaga ±2 velas dentro del bloque
etiquetable. SHORT prevalece al solaparse. Las diez últimas filas de
cada bloque quedan sin etiqueta.

Sin `wlen`, el cálculo de prominencia puede depender de observaciones
más lejanas que el horizonte del target. Se repite el etiquetado
quitando dos velas de cada límite de cada bloque y se registra cuántos
targets cambian en el solapamiento comparable. El resultado mide
sensibilidad a las fronteras. [Documentación de find_peaks de SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html)

### Particiones y modelos

| Partición | Fechas NY | Uso |
|---|---|---|
| Entrenamiento | 06/05/2019–31/12/2022 | Fit de los dos modelos |
| Validación temporal | 01/01/2023–31/12/2023 | Evaluación de modelos congelados |
| Diagnóstico | 01/01/2024–31/12/2025 | Evaluación exploratoria de modelos congelados |
| Final reservado | 2026 | Exclusión previa a la lectura |

LONG entrena con target 0 y +1 usando pesos 1 y 10. SHORT utiliza 0 y −1
con pesos 1 y 5. Se mantienen los demás valores por defecto de LightGBM,
con semilla 42, un hilo y verbosidad −1. Los modelos se guardan en formato
nativo y se comprueba que las decisiones y scores son idénticos tras la
recarga. Se registran métricas binarias, la referencia que siempre
predice 0, matriz conjunta y distribución de scores. Los pesos afectan
a la interpretación de los scores. [Documentación de LGBMClassifier](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html)

Los dos modelos puntúan todas las filas con features válidas. Una sola
dirección positiva genera una propuesta. Dos positivas producen un
conflicto y dos negativas una decisión neutral. Los targets se unen a
las predicciones para analizar resultados. El replay solo recibe el
vector causal de features, predicciones y metadatos de ejecución.

La entrada es en la siguiente apertura exacta entre 10:00 y 11:30 NY.
Se usa stop de 1,5 ATR(14), distancia de 2 a 12 puntos, objetivo 2R,
una posición a la vez y liquidación a las 12:00 NY. Por defecto se
ejecuta un máximo de una entrada por sesión. Una predicción opuesta
durante una operación no genera una salida. Los controles MACD-BASE
conservan sus salidas originales por cruce y se recalculan en la misma
preparación de sesiones, resolución, costes y datos. El primer ensayo
usa una comisión de 0,75 USD por lado y 0, 1 y 2 ticks de slippage por
lado. Los intervalos emparejados se calculan con bloques de semanas.

## Reproducir con PowerShell

```powershell
conda run -n quant-trading python -s -m pip install -e ".[mes-data,fvab,dashboard,ml]"
$env:MES_PARQUET_DIR = 'C:/DATA/DATOS/MARKET/DATABENTO/MES/parquet/GLBX-20261118-KMQ4R7MY9M-v2'
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier all --timeframe 5 --ticks 2 1 0
```

Los mismos pasos se pueden ejecutar por separado. Copia el identificador
completo impreso por `train`:

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier train --timeframe 5
$modelId = 'b0a7d3f49f340fd8a2d054f68d7c4dbfb312aea3c6c0054208de9fdb47ad84e6'
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier predict --timeframe 5 --model-id $modelId
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier backtest --timeframe 5 --model-id $modelId --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -B -m pytest -q -p no:cacheprovider
```

## Artefactos y dashboard

En `artifacts/mes_ml_classifier_001/models/<model_id>` se archivan
`model_long.txt`, `model_short.txt`, `training.json`, las features,
los targets, los eventos y las predicciones de entrenamiento. Las dos
particiones posteriores se guardan en `predictions/<model_id>/<prediction_id>`
con archivos Parquet separados para features, targets, eventos y predicciones,
y `classification.json`. `runs/MES-ML-CLASSIFIER-001/<run_id>`
guarda configuración, métricas, señales, operaciones, equity, velas
para el dashboard y la tabla diaria emparejada. Los manifiestos registran
las huellas de cada archivo. Los controles se publican en `runs/MES-MACD-MTF-001-BASE`.

En el dashboard, desmarca **Solo P&L neto positivo** para ver estos runs.
**Resumen** muestra clasificación y trading en paneles separados.
**Velas** permite ver una sesión, incluso si no tiene fills, o ampliar
una operación concreta. Los targets se dibujan sobre la vela etiquetada
y las predicciones en el instante en que su vela se confirma. La tabla
de detalle muestra apertura, disponibilidad, features y motivo de la
decisión de trading. El comparador acepta los runs y sus controles.

## Límites de interpretación

El target mide un desplazamiento futuro del precio desde un extremo. Los
fills, los stops, el tiempo de permanencia y los costes se evalúan en el
replay. Los subconjuntos binarios dejan fuera las observaciones etiquetadas
en sentido contrario. Para interpretar el sistema operativo se utiliza la
matriz de decisiones conjunta y el P&L de las operaciones ejecutadas.
El periodo 2024–2025 ya se había inspeccionado para otras estrategias y se
trata como diagnóstico exploratorio.

## Primera ejecución de cinco minutos

El entrenamiento verificó la recarga exacta de ambos modelos.
Los conteos siguientes se calculan sobre las velas con las tres features
disponibles. Las restantes velas puntuadas carecen de target evaluable.

| Partición | Velas puntuadas | Target LONG | Target 0 | Target SHORT | Conflictos |
|---|---:|---:|---:|---:|---:|
| Entrenamiento | 68.937 | 10.093 | 39.294 | 10.523 | 36.390 |
| Validación | 18.942 | 2.473 | 11.345 | 2.684 | 9.671 |
| Diagnóstico | 37.575 | 4.477 | 23.651 | 4.597 | 19.793 |

| Partición a 2 ticks | Run ML | P&L neto ML / BASE (USD) | Drawdown ML / BASE (USD) |
|---|---|---:|---:|
| Validación | `e422f81405` | −1.174,75 / −1.531,00 | 1.251,25 / 1.648,50 |
| Diagnóstico | `6a251b4fc1` | −1.838,50 / −38,25 | 2.224,25 / 490,75 |

Los límites de los bloques cambiaron el 3,98 % de las etiquetas comparables
en entrenamiento, el 3,37 % en validación y el 3,16 % en diagnóstico.
El clasificador LONG produjo un recall del 90,7 % y una precisión del 19,8 %
en su subconjunto binario de diagnóstico. SHORT alcanzó un 76,0 % y 22,7 %,
respectivamente. Más de la mitad de las decisiones completas de diagnóstico
fueron conflictos. El replay registró pérdidas en los seis escenarios.

## Filtro combinado de entrada

`MES-ML-CLASSIFIER-001-COMBINED` usa los modelos y las predicciones
archivados. Calcula `0.5 * macd_diff + 0.3 * rsi_change + 0.2 * price_vs_ema9`
con las features de la vela cerrada y sus escalas originales. Una predicción
única LONG exige un valor mayor o igual a cero. Una predicción única SHORT
exige un valor menor o igual a cero. Cuando el valor es cero se conserva
la dirección de la única predicción positiva. Los conflictos y las decisiones
neutrales se registran sin entrada.

Las señales y los fills de la variante incluyen `combined_indicator`.
El resumen compara la variante con el run original de LightGBM del mismo
periodo y coste. Se reproduce con el identificador archivado y el snapshot local:

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier backtest --combined-indicator --timeframe 5 --model-id $modelId --ticks 2 1 0
```

## Indicador combinado como cuarta variable

`MES-ML-CLASSIFIER-001-COMBINED-FEATURE` entrena ambos modelos con
`macd_diff`, `rsi_change`, `price_vs_ema9` y `combined_indicator`, en ese
orden. La cuarta variable usa las mismas ponderaciones y datos cerrados
que el filtro de signo. Se conservan las etiquetas, pesos de clase,
particiones, horarios, gestión y costes. La referencia emparejada es
COMBINED con tres variables y el mismo filtro de signo.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier all --combined-feature --timeframe 5 --ticks 2 1 0
```

## Etiquetas de P&L neto

`MES-ML-CLASSIFIER-001-NET-PNL` usa `macd_diff`, `rsi_change` y
`price_vs_ema9`. Para cada vela completa elegible de 5 minutos, el motor
simula dos operaciones independientes, LONG y SHORT. Entra en la apertura
exacta siguiente, con el mismo filtro de riesgo, stop de 1,5 ATR, objetivo
2R, tratamiento de gaps y liquidación de mediodía del replay original.
La etiqueta de cada dirección es 1 cuando el P&L neto es estrictamente
positivo y 0 si es cero o negativo. Si la entrada no es ejecutable, su
etiqueta queda vacía. El coste fijo de etiquetado es 0,75 USD de comisión
y 2 ticks de slippage por lado según el modelo de ejecución existente.

Los dos clasificadores conservan su configuración y entrenan con las
etiquetas binarias de su propia dirección, incluidas las velas en las que
ambas pierden. Las entradas usan la predicción única de cada vela cerrada.
Si ambas predicciones son positivas o ambas son cero, no se abre una
posición. El límite de una entrada por sesión se aplica en el backtest.

Se entrena una vez y se comparan las mismas predicciones con el LightGBM
original sin filtro combinado, a 0, 1 y 2 ticks, en 2023 y 2024–2025.
El catálogo y los artefactos registran los dos targets, el P&L hipotético,
la salida y los costes. El dashboard muestra los targets en la vela de
señal y las predicciones en su timestamp de disponibilidad.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier all --net-pnl-labels --timeframe 5 --ticks 2 1 0
```

### P&L neto en la sesión regular ampliada

`MES-ML-CLASSIFIER-001-NET-PNL-FULL-SESSION` reutiliza el horario de
`VALUE-BREAKOUT-MULTI-ENTRY-FULL-SESSION`. Tanto las etiquetas como el
replay admiten entradas de **10:00 a 15:30 NY**, ambas inclusive, y
liquidan en la apertura de las **15:55 NY**. Se conserva el límite del
clasificador de una entrada por sesión y la decisión con tres variables.
Los modelos se reentrenan con las etiquetas generadas en el horario
ampliado. El control emparejado es `MES-ML-CLASSIFIER-001-NET-PNL` con
el horario de mañana.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier all --net-pnl-full-session --timeframe 5 --ticks 2 1 0
```

### Trailing stop con velas completas de 5 minutos

`MES-ML-CLASSIFIER-001-NET-PNL-FULL-SESSION-TRAILING-STOP` parte de la
sesión ampliada. El stop inicial sigue a 1,5 ATR desde el fill. La primera
vela que cierra al menos a +1R favorable activa un stop a 1R de ese cierre.
Los cierres favorables posteriores pueden ajustarlo de nuevo. El precio
se redondea al tick en dirección conservadora y el stop solo se acerca
al precio. Cada ajuste está disponible en la siguiente apertura. El
objetivo 2R y la liquidación de las 15:55 NY siguen activos.

Las etiquetas y el replay usan la misma política. El CSV de operaciones
guarda el stop inicial, el activo al salir, el número de ajustes y todos
los niveles efectivos. El gráfico de velas dibuja los ajustes como
escalones. El control emparejado es la sesión ampliada con stop fijo.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier all --net-pnl-trailing-stop --timeframe 5 --ticks 2 1 0
```

### Clasificador único con objetivo 2R

`MES-ML-CLASSIFIER-001-MULTICLASS-2R` usa un único LightGBM sin pesos de
clase, con las tres variables originales. Etiqueta la vela como LONG o
SHORT si la operación hipotética de ese lado alcanza el take-profit de
2R y el P&L neto es positivo. Si las dos lo alcanzan, gana el mayor P&L
neto y un empate queda FLAT. Si ninguna lo alcanza, la etiqueta es FLAT.
Una salida con beneficio por trailing stop o por horario puede quedar
FLAT. El objetivo 2R se mide desde el fill y antes de las comisiones.

Para entrar, LONG o SHORT debe tener el mayor score de las tres clases
y alcanzar el umbral de confianza. El entrenamiento prueba umbrales de
40, 45, 50, 55 y 60 % en 2021 y 2022. Cada score se calcula con un modelo
ajustado exclusivamente con años anteriores al año evaluado. Se elige
el mayor P&L neto total de las primeras entradas elegibles de cada
sesión, a los costes de etiquetado. Si hay empate, se elige el umbral más
alto. El modelo final se ajusta con 2019–2022 y se evalúa con ese umbral
fijo. Los scores expresan la confianza del modelo.

La comparación utiliza el control de dos clasificadores con trailing
stop, con los mismos periodos, horario, costes y motor de ejecución.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier all --multiclass-2r --timeframe 5 --ticks 2 1 0
```

#### Reentradas de MULTICLASS-2R

`MES-ML-CLASSIFIER-001-MULTICLASS-2R-MULTI-ENTRY` simula nuevas entradas
durante la sesión cuando la posición anterior ya está cerrada y hay
una señal vigente. El límite es una posición simultánea. Las señales
que vencen mientras hay una posición abierta se registran sin ejecución.

El backtest verifica y usa las predicciones archivadas del modelo
original junto con su umbral de confianza. Compara la primera operación
de cada sesión contra el control de una entrada diaria y registra las
operaciones adicionales por separado.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier backtest --multiclass-2r-multi-entry --model-id $modelId --timeframe 5 --ticks 2 1 0
```

#### Comparación de clases balanceadas con reentradas

`MES-ML-CLASSIFIER-001-MULTICLASS-2R-MULTI-ENTRY-BALANCED` cambia únicamente
`class_weight=None` por `class_weight="balanced"` en el ajuste de LightGBM.
Reutiliza las variables y etiquetas archivadas del modelo original, tras
verificar sus manifiestos y particiones. Los pesos se calculan solo con
las etiquetas disponibles de entrenamiento: `N / (3 * count[class])`.
No se duplican observaciones ni se incorporan variables nuevas.

El umbral se fija en **0,55**, heredado de la referencia, sin volver a
seleccionarlo. Se mantienen las tres variables, etiquetas 2R, parámetros
del árbol, horario, stop, trailing stop, reentradas y costes existentes.
Se ajusta con 2019–2022; se compara con la referencia congelada en 2023 y
2024–2025, a 0, 1 y 2 ticks. **2026 permanece reservado**. Dado que los
periodos de evaluación ya se han inspeccionado, esta comparación es
exploratoria y no constituye una nueva validación ciega.

Los scores ponderados no representan probabilidades de acierto calibradas.
El balanceo puede reducir FLAT y aumentar falsos positivos; una mayor
actividad no demuestra una ventaja económica. Véase la
[API oficial de LightGBM 4.6.0](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.LGBMClassifier.html).

El comando exige los artefactos originales y los controles de reentradas
ya registrados en el catálogo. Crea un modelo, predicciones y experimento
separados; no modifica los archivos de referencia. Guarda los conteos,
pesos, parámetros, umbral fijo y hashes de los archivos de origen. Los
controles y la variante se comparan por sesión, admitiendo varias
operaciones en ambos. No se presupone que coincidan sus primeras entradas.

PowerShell o CMD, desde la raíz y con `MES_PARQUET_DIR` configurado:

```text
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_balanced --reference-model-id c7f944e43fad413fa814ca2e4adf3dec7c43aed61acfb04cef4095068ddbfb7e --ticks 0 1 2
```

Se puede indicar la ruta con `--dataset` y cambiar `--catalog` o `--output`
si se conservan allí los artefactos originales. Los nuevos resultados
aparecen en el dashboard al seleccionar el experimento terminado en
`MULTI-ENTRY-BALANCED` y actualizar la vista. Es investigación local con
el replay existente; no se ejecuta LEAN ni se habilita paper o real.

Resultados de la comparación del 27 de noviembre de 2026, con umbral
fijo 0,55. P&L neto en USD; comisiones de 0,75 USD por lado, un contrato,
sin tasas adicionales de mercado ni modelado adicional del spread:

| Periodo | Ticks | Operaciones original / balanceado | Neto original | Neto balanceado |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 0 | 4 / 77 | 25,25 | 429,50 |
| 2023 | 1 | 4 / 77 | 20,25 | 357,00 |
| 2023 | 2 | 4 / 77 | 15,25 | 269,50 |
| 2024–2025 | 0 | 29 / 152 | 800,25 | 403,25 |
| 2024–2025 | 1 | 29 / 152 | 676,50 | 37,00 |
| 2024–2025 | 2 | 29 / 151 | 549,00 | −159,00 |

Con 2 ticks, el drawdown pasa de 118 a 407,50 USD en 2023 y de 214,50
a 781,50 USD en 2024–2025. En este último periodo, el profit factor pasa
de 1,90 a 0,96 y la exposición de 2.540 a 10.395 minutos. Son drawdowns
calculados por el replay local, sin validar su equivalencia con LEAN.
Se mantiene la misma posición máxima de un contrato; aumenta el tiempo
expuesto, el número de ejecuciones y los costes acumulados.

Antes del umbral, FLAT baja del 99,5 % al 39,6 % en las 16.288 velas de
entrada evaluadas de 2023, y del 98,1 % al 38,0 % en las 32.325 de
2024–2025. Aun así, las AUC direccionales sobre filas con etiqueta
evaluable quedan aproximadamente en 0,51 fuera del entrenamiento.
La menor abstención no demuestra una mejora suficiente de la información
predictiva. La variante empeora los tres escenarios de costes de
2024–2025; se conserva como experimento y no sustituye a la referencia.
Tampoco se considera validado el modelo original por sus pocas operaciones.

Modelo balanceado:
`3f44529be36404c0a80318506d3a73d7d650cc6dc13669c4447834d48f8c9746`.
Los informes detallados están en
`artifacts/balanced_comparison/results.csv` y `verification.json`.
Se verificaron los seis manifiestos, igualdad de variables y etiquetas,
cambio exclusivo de pesos, umbral fijo, igualdad de reglas y costes,
P&L y comisiones, ausencia de posiciones solapadas o nocturnas y exclusión
de 2026. Las predicciones archivadas coinciden con las del modelo recargado.
El slippage ya forma parte de los precios simulados; el neto resta las
comisiones al resultado de esos precios y no vuelve a restar el importe
informativo de slippage. Estos artefactos y el catálogo se excluyen de Git;
deben copiarse por separado para reproducir el trabajo en otro ordenador.

#### Variante balanceada con contexto MACD/ATR y RSI14

`MES-ML-CLASSIFIER-001-MULTICLASS-2R-MULTI-ENTRY-BALANCED-CONTEXT`
conserva las tres variables originales y añade `macd_atr = MACD / ATR14`
y el nivel `rsi14` de Wilder. Su esquema tiene versión `2.0.0` y orden:
`macd_diff`, `rsi_change`, `price_vs_ema9`, `macd_atr`, `rsi14`.
El MACD y ATR se calculan con las funciones existentes; el RSI conserva
la semilla y los reinicios por segmento originales. Se requiere ATR positivo.
Las variables se calculan con el calentamiento completo antes de extraer
las observaciones archivadas. Se comprueba la igualdad exacta de las tres
variables originales y se rechazan valores nuevos ausentes o no finitos.

El control es la variante balanceada de **tres variables**, con el mismo
entrenamiento 2019–2022, etiquetas 2R y `class_weight="balanced"`.
Se conserva el umbral fijo 0,55 sin volver a seleccionarlo. Se mantienen
todos los parámetros de LightGBM, reglas de riesgo, horario, salidas,
reentradas y costes. Las etiquetas y eventos se leen de los archivos
verificados del control; no se vuelven a simular para entrenar.
Las predicciones usan cinco variables; el replay de órdenes existente
recibe las decisiones del modelo y conserva su política de ejecución.
Los artefactos de variables y gráficos registran las cinco entradas.

Las variables propuestas surgieron de inspeccionar la sesión 2024-01-02.
Por ello, los resultados de 2024–2025 son **exploratorios y condicionados
por esa selección**. Los periodos ya inspeccionados no constituyen una
validación ciega nueva. **2026 permanece reservado**.

Con el snapshot configurado en `MES_PARQUET_DIR`, desde PowerShell o CMD:

```text
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_balanced --context-features --reference-model-id 3f44529be36404c0a80318506d3a73d7d650cc6dc13669c4447834d48f8c9746 --ticks 0 1 2
```

La opción `--dataset` permite indicar la ruta del snapshot. Se requieren
el modelo balanceado, sus predicciones y los seis controles de reentradas
registrados en el catálogo. El comando registra otro experimento, modelo,
predicciones y ejecuciones; conserva intacta la referencia. No instala
dependencias ni conecta brókers. Es investigación local con el replay
existente, sin ejecutar ni validar el comportamiento de LEAN.

Resultados del 27 de noviembre de 2026, un contrato MES, comisiones de
0,75 USD por lado y umbral 0,55. P&L neto en USD:

| Periodo | Ticks | Operaciones 3 / 5 variables | Neto 3 variables | Neto 5 variables |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 0 | 77 / 81 | 429,50 | −177,75 |
| 2023 | 1 | 77 / 82 | 357,00 | −279,25 |
| 2023 | 2 | 77 / 82 | 269,50 | −383,00 |
| 2024–2025 | 0 | 152 / 122 | 403,25 | 698,25 |
| 2024–2025 | 1 | 152 / 124 | 37,00 | 362,75 |
| 2024–2025 | 2 | 151 / 124 | −159,00 | −297,25 |

A 2 ticks, el drawdown de cinco variables es 505,75 USD en 2023 y
754 USD en 2024–2025, frente a 407,50 y 781,50 USD del control.
Su profit factor es 0,82 y 0,91, respectivamente. Las AUC direccionales
mejoran durante el entrenamiento (aproximadamente 0,74–0,75), pero en
2024–2025 siguen alrededor de 0,51. Los intervalos exploratorios de
expectativa incluyen cero en los seis escenarios. No se observa una
mejora robusta que justifique sustituir el modelo de referencia.

En la sesión 2024-01-02, el modelo de contexto no supera el umbral para
ninguna dirección: máximo LONG 40,04 %, máximo SHORT 52,07 %. No ejecuta
operaciones con ninguno de los tres costes. Evita el SHORT perdedor del
control, pero tampoco identifica con confianza sus targets favorables.

Modelo:
`a2a117103fc2b6b9b7a5bf16af69e6a7f1e15ff91944fabc1dc9f8b5960f6b39`.
El informe está en `artifacts/context_comparison/results.csv` y
`verification.json`. Se comprobaron los seis manifiestos, igualdad de
etiquetas y variables originales, parámetros y pesos idénticos, umbral
fijo, igualdad de costes y reglas de ejecución, conciliación de P&L,
ausencia de solapamientos y posiciones nocturnas, y exclusión de 2026.
Las predicciones guardadas coinciden con la inferencia del modelo recargado.
