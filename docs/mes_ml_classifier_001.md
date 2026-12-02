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

#### Estudio secuencial de variables

Con `--feature-study` y el identificador del modelo `BALANCED-CONTEXT`,
se ejecutan cuatro variantes acumulativas. La primera usa exclusivamente
`macd_atr` y `rsi14`. Las siguientes añaden VAH, VAL y POC de la sesión
actual, el cierre de la vela y, por último, las tres distancias firmadas
desde ese cierre a los niveles en puntos.

Los niveles usan el perfil aproximado de OHLCV de velas de 5 minutos
terminadas antes de la vela de señal. Se reinicia cada día a las 09:30 NY
y se usa el área de valor del 70 %. Los niveles sin historial suficiente
o después de un hueco se registran como ausentes. El cierre y las
distancias se entregan al modelo al cierre de la vela de señal.

Cada paso se compara con el anterior. Todos conservan las mismas etiquetas
y muestras, pesos de clase, umbral de 0,55, horario, riesgo y replay.
Si ninguno supera el P&L del control de cinco variables en ambos periodos
a 2 ticks sin aumentar el drawdown, se añade una rama con el retorno de
tres velas en ATR, la posición del cierre dentro de su rango y el volumen
relativo a las seis velas anteriores. Esa rama parte del modelo de dos
variables. Los periodos 2023 y 2024–2025 son comparaciones exploratorias.
2026 queda reservado.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_balanced --feature-study --reference-model-id $modelId --ticks 0 1 2
```

#### Auditoría de ejecución de MULTICLASS-2R a un minuto

`MES-ML-CLASSIFIER-001-MULTICLASS-2R-EXECUTION-5M1M` conserva las
predicciones y el umbral archivados del modelo de una entrada por sesión.
Verifica las velas de señal, sus timestamps y el manifiesto de
predicciones antes de simular. Entra en la primera apertura exacta de
un minuto tras el cierre de señal. Los stops y objetivos se observan con
OHLC de un minuto y conservan la prioridad del stop si ambos se alcanzan
dentro del mismo minuto. El trailing solo se actualiza al cierre de una
vela completa de cinco minutos, con efecto desde la apertura siguiente.

El replay empareja resultados contra el control de 5 minutos por sesión
y por señal, y simula VALUE-BREAKOUT de señales 5m y ejecución 1m sobre
las mismas sesiones y costes. Las velas del visor son las velas de señal.
Se comparan 2023 y 2024–2025, con 2026 reservado.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier backtest --multiclass-2r-execution-audit --model-id $modelId --timeframe 5 --ticks 2
```

#### PROFILE-DISTANCES con stop limitado a 12 puntos

`PROFILE-DISTANCES-STOP-CAP12` usa el mínimo entre la distancia a
1,5 ATR redondeada al tick y 12 puntos. Sigue rechazando distancias
inferiores a 2 puntos. El objetivo se fija a 2R desde el fill con esa
distancia de riesgo. El etiquetado se vuelve a simular con esa misma
regla y los costes originales de 2 ticks y 0,75 USD por lado. Las
variables, el umbral fijo de 0,55 y las reentradas proceden del control
`PROFILE-DISTANCES`.

Se ejecutan escenarios a 0, 1 y 2 ticks en 2023 y 2024–2025.
La selección de variables solo se activa si mejora el P&L neto a
2 ticks en ambos periodos frente al control. La sesión de diseño del
4 de enero de 2023 figura en los backtests completos y se excluye de
esa decisión. 2026 queda reservado.

Si el stop supera la comparación, se prueban seis conjuntos fijos con
validación cronológica en 2021 y 2022 y entrenamiento previo a cada
ventana. Se elige el mayor P&L neto conjunto a 2 ticks, con desempates
por menor drawdown y menor número de variables. Solo el elegido se
reentrena con 2019–2022 y se evalúa en los periodos posteriores.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_stop_cap --reference-model-id $modelId
```
### MES-ML-CLASSIFIER-001-EXTREMA-NET-PNL

Este experimento conserva la ejecución de `PROFILE-DISTANCES` con barras de
cinco minutos, stop inicial de 1,5 ATR entre 2 y 12 puntos, objetivo de 2R,
trailing y reentradas. El nuevo etiquetado tiene dos fases:

1. Detecta extremos de cierre con prominencia de 1 punto, separación de
   10 velas y radio de 2 velas alrededor de cada extremo. Complementa
   esa detección con extremos de máximo o mínimo de vela con prominencia
   de 1 punto. Agrupa por sesión, segmento y contrato.
2. Conserva cada candidato si su operación hipotética desde la apertura
   siguiente produjo P&L neto positivo con 0,75 USD y 2 ticks por lado.
   En conflicto gana el mayor neto y el empate se etiqueta FLAT. Las
   operaciones cierran con la política normal, que incluye el objetivo 2R.

El proceso verifica cobertura de ambas direcciones en cada vela elegible
contra las simulaciones archivadas y deja un `label_audit.csv` por fecha.
Los eventos Parquet explican cada candidato descartado, incluidos los
fills rentables fuera de ambas condiciones de extremo. La auditoría
comprueba cobertura respecto a ese simulador y a esas sesiones elegibles.
Los extremos retrospectivos y el P&L futuro intervienen en las etiquetas.
El replay recibe solamente las predicciones hechas con indicadores causales.

Las 12 combinaciones se ordenan por F1 macro de las predicciones forward
de 2021 y 2022, con umbral fijo de 0,55. El conjunto elegido se reentrena
con 2019–2022 y se evalúa en 2023 con 0, 1 y 2 ticks por lado, emparejado
con `PROFILE-DISTANCES`. La auditoría de 2023 no participa en el ranking.
El resumen del dashboard muestra la auditoría y el ranking de variables.

### FeatureEngine de 18 variables

`--feature-group` activa el esquema `2.0.0-features18` con las etiquetas
de extremos y los dos clasificadores binarios originales. Cada grupo
selecciona solo sus variables. `ALL` concatena los grupos en este orden:

| Grupo | Columnas en orden |
| --- | --- |
| BASE | `macd_diff`, `rsi_change`, `price_vs_ema9` |
| PRICE | `return_3_atr`, `close_location`, `upper_wick_ratio`, `lower_wick_ratio`, `distance_high_12_atr`, `distance_low_12_atr` |
| VOLATILITY | `atr_pct`, `range_to_atr` |
| VOLUME | `relative_volume`, `volume_pressure_proxy` |
| VALUE | `distance_vah_atr`, `distance_val_atr`, `distance_vwap_atr` |
| CONTEXT | `minutes_from_open`, `opening_range_position` |

La temporalidad rige señales, ejecución, ventanas de indicadores y
snapshots. MACD reutiliza EMA12, EMA26 y Signal SMA9. RSI14 y ATR14
mantienen el suavizado de Wilder y el reinicio por segmento. El retorno,
los extremos de 12 velas y la presión de volumen usan el historial local
de la sesión y del segmento. `close_location` usa la fracción sin centrar.
Los tres campos BASE se conservan en los archivos de diagnóstico para
todos los grupos. La matriz efectiva del modelo contiene solo el grupo
seleccionado, en el orden registrado.

El volumen relativo usa la mediana de la misma hora de apertura de vela
en Nueva York en las 20 sesiones regulares previas del contrato. Una
franja ausente deja ese histórico sin calcular. Después de un rollover se
reconstruye el historial con el nuevo contrato. El pipeline lee hasta 60
días naturales previos de calentamiento cuando están disponibles.
VAH, VAL y VWAP usan el historial continuo de la sesión hasta la apertura
de la vela evaluada. El rango de apertura de 09:30 a 10:00 requiere
sus velas completas y su posición se publica desde el cierre de las 10:00.
Los calentamientos, huecos y denominadores cero dejan valores ausentes.
LightGBM conserva estos valores como ausentes en el grupo seleccionado.

Desde PowerShell, establece la ruta del snapshot Parquet local y elige
una temporalidad y grupo. Con `--period validation` se evalúa 2023 con
el entrenamiento del pipeline hasta 2022. `--period diagnostic` evalúa
2024–2025. Sin `--period` se ejecutan ambos periodos.

```powershell
$env:MES_PARQUET_DIR = 'C:/ruta/al/snapshot-local'
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier all --feature-group ALL --timeframe 5 --period validation --ticks 2
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_classifier all --feature-group PRICE --timeframe 1 --period validation --ticks 2
```

También puedes usar `train` y después `predict` y `backtest` con
`--model-id` y la misma temporalidad. Cada backtest registra grupo,
versión, columnas, reglas, huellas y referencias de entrenamiento e
inferencia en el catálogo. **Explorador → Grupo de variables** filtra
los resultados. El **Resumen** presenta las métricas y el orden de
columnas usado por el modelo.

### MES-ML-FEATURE-STUDY-001

El estudio usa un único LightGBM multiclase balanceado por conjunto, con umbral direccional fijo de 0,55. BASE tiene las tres variables históricas. PRICE, VOLATILITY, VOLUME, VALUE y CONTEXT añaden sus respectivas variables a BASE en el orden del FeatureEngine. ALL usa las 18 variables.

El modelo balanceado PROFILE-DISTANCES aporta las filas y etiquetas 2R archivadas, así como el control financiero. El comando verifica sus manifiestos y coteja las velas, ATR y variables BASE con los archivos originales. Las variables sin historial suficiente conservan su valor ausente para LightGBM. Se mantiene el calentamiento de 14 días del conjunto congelado, por lo que al principio de una partición puede faltar el volumen relativo incluso sin rollover.

El entrenamiento abarca del 6 de mayo de 2019 al 31 de diciembre de 2022. El ranking se decide por F1 macro en 2023, con precisión direccional y recall direccional medio como desempates. El periodo 2024–2025 se reporta como diagnóstico por su uso anterior en investigación. Las decisiones de trading y las métricas predictivas se reportan por separado. El año 2026 queda reservado.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_feature_study --reference-model-id 4c54ed32ca989cf4a4ab4ad93d03c935939956bf67cb8a9a77a1ddc8e7eb16ad --dataset $env:MES_PARQUET_DIR
```

Los 42 backtests de 5 minutos se registran en el catálogo. En el dashboard, desmarca **Solo P&L neto positivo** para revisar los siete grupos y selecciona **Resumen** o **Velas**. El informe consolidado en `artifacts/mes_ml_classifier_001/study18/` incluye `predictive.csv`, `trading.csv`, `breakdowns.csv` y la configuración versionada. Cada run enlaza sus predicciones archivadas, operaciones, curva de equity y verificación de integridad.

#### BASE + VOLUME + VALUE

La extensión `VOLUME-VALUE` usa las tres variables BASE, las dos de VOLUME y las tres de VALUE en ese orden. Genera seis backtests nuevos, emparejados por partición y coste, e incorpora los resultados verificados de los siete grupos originales a un informe nuevo.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_feature_study --reference-model-id 4c54ed32ca989cf4a4ab4ad93d03c935939956bf67cb8a9a77a1ddc8e7eb16ad --dataset $env:MES_PARQUET_DIR --add-volume-value-to ac65642546d8ad80a38f5eddea296e5046644c68bd30c75ffb6e0d90fc257605
```

#### Eliminación iterativa de variables de ALL

`MES-ML-FEATURE-STUDY-001-ABLATION` prueba en cada ronda retirar por separado cada variable restante y reentrena el modelo balanceado con las etiquetas 2R archivadas. Evalúa 2020, 2021 y 2022 por separado, entrenando cada vez únicamente con los años anteriores disponibles. La media de F1 macro de los tres años manda y los desempates usan precisión direccional y recall medio LONG/SHORT. Retira como máximo una variable por ronda y se detiene cuando todas las retiradas empeoran el criterio. Este procedimiento encuentra un óptimo local para retiradas individuales.

El modelo seleccionado se reentrena hasta 2022 y se compara contra ALL en 2023 y 2024–2025 con 0, 1 y 2 ticks por lado. `candidates.csv` conserva las retiradas probadas y sus efectos para cada año.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_feature_ablation --all-model-id 97103d4c0c031a9564e9ab6da887991175bdb0623e50d565410c38f6f268fe3e --dataset $env:MES_PARQUET_DIR
```

### MES-RESEARCH-PARETO-001

La búsqueda económica compara cuatro conjuntos LightGBM balanceados (BASE, VOLUME, ALL y ABLATION) con ruptura de área de valor confirmada por MACD, reversión del área de valor y ruptura del rango de apertura. Usa predicciones walk-forward en 2020, 2021 y 2022 y las variables causales archivadas. Cada brazo usa el mismo motor, un contrato MES, una posición simultánea, stop de 1,5 ATR, objetivo 2R y dos ticks por lado para la selección. El refinamiento contrasta trailing frente a stop fijo y el límite opcional de dos operaciones diarias.

El ranking da preferencia a una muestra de al menos 20 operaciones por año, a más años positivos y a la relación P&L/drawdown. La frontera muestra combinaciones en las que mejorar P&L supone aceptar más drawdown. Se congelan los ganadores por familia y los extremos de la frontera antes de reproducirlos en 2023 y 2024–2025 a 0, 1 y 2 ticks por lado. Esos dos periodos ya se consultaron en estudios anteriores. 2026 sigue reservado.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_pareto --all-model-id 97103d4c0c031a9564e9ab6da887991175bdb0623e50d565410c38f6f268fe3e --ablation-model-id b4564acf23ca560c51ee802411b45509105f51cbd3c696a107ebc55f8c4ba1b8 --dataset $env:MES_PARQUET_DIR
```

#### Concurrencia y tamaño de ML VOLUME 0,65

El script reutiliza las señales direccionales y las velas de cinco minutos archivadas del finalista con stop fijo. Primero reproduce el control de una posición y un MES. Después prueba dos posiciones con un MES, una posición con dos MES y dos posiciones con dos MES. Las posiciones concurrentes se mantienen del mismo lado y cada entrada conserva sus propios stop y objetivo. Una salida intrabar libera la plaza en el cierre observable de la vela. Comisiones, slippage y P&L escalan por contrato. La simulación usa los mismos precios de fill para ambos tamaños y calcula exposición bruta y riesgo inicial abierto.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_volume_sizing --reference d138ba0a32
```

#### Comparación de concurrencia y tamaño entre ALL y VOLUME

El mismo script acepta un control ALL y conserva sus 18 variables, umbral de 0,55, trailing stop y filtro de riesgo de 2 a 12 puntos. Reproduce los seis controles ALL y genera tres variantes por periodo y escenario de costes. Verifica datos, sesiones y costes antes de incorporar los resultados archivados de VOLUME, con su umbral de 0,65 y stop fijo. `comparison.csv` incluye también las dos referencias de una posición y un MES.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_volume_sizing --reference 1c6593d27f --compare-volume d138ba0a32
```

#### Aumento del umbral con concurrencia y dos MES

`run_mes_ml_sized_thresholds` sube el umbral de ALL de 0,55 a 0,60 y el de VOLUME de 0,65 a 0,70. Usa solo los scores direccionales archivados y conserva dos posiciones simultáneas del mismo lado, dos MES por entrada y las salidas de cada versión. Reproduce primero las variantes con el umbral anterior y registra los 12 backtests de los umbrales nuevos a 0, 1 y 2 ticks por lado.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_sized_thresholds --all-reference 1c6593d27f --volume-reference d138ba0a32
```

#### Filtros y salidas iterativos

`run_mes_ml_execution_research` compara filtros horarios, de dirección y de relación con VWAP y EMA9. Reutiliza los clasificadores, las velas de 5 minutos y el motor histórico. Las rondas siguientes comparan un stop de 1,25 ATR, el filtro de riesgo máximo de 8 puntos, objetivo de 1,5R, salida por falta de 0,5R de avance después de seis velas y uso de trailing stop. La salida por falta de avance se evalúa tras el cierre de la sexta vela y se ejecuta en la apertura elegible con las protecciones activas.

Las variantes se ordenan con predicciones walk-forward de 2020–2022 a 2 ticks por lado. La comparación final incluye los ganadores de desarrollo y el filtro exploratorio de entradas antes de las 12:00 NY, motivado por resultados ya consultados. Usa hasta dos posiciones del mismo lado, dos MES por entrada y costes de 0, 1 y 2 ticks por lado. Los resultados de 2023–2025 son retrospectivos y 2026 queda reservado.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_execution_research --all-reference 1c6593d27f --volume-reference d138ba0a32
```

#### Horario completo y reducido con gestión común

`run_mes_common_exits` parte de las estrategias activas con al menos un backtest positivo y sus escenarios archivados de 0, 1 y 2 ticks. Conserva cada modelo, umbral, dirección, tamaño, concurrencia y límite de entradas por sesión. Reutiliza el stop inicial de 1,5 ATR, el objetivo 2R, el trailing a partir de +1R y la salida al terminar seis velas sin haber alcanzado +0,5R. Compara entradas de 10:00 a 15:30 NY y de 10:00 a 11:55 NY, con liquidación a las 15:55 en ambos casos.

La comparación de 2023–2025 concatena las curvas de equity con un único saldo inicial y calcula el drawdown sobre la curva continua. Local Extrema figura por separado con su ventana archivada de marzo de 2025. El informe `ranking.csv` identifica las alternativas y enlaza sus ejecuciones en el catálogo.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_common_exits
```

### Evaluación reservada de 2026

`run_mes_holdout_2026` congela la lista de configuraciones activas con P&L positivo en alguna ejecución previa a 2026. Verifica los modelos y reproduce las señales de cada control antes de abrir la partición de 2026. Ejecuta con dos ticks de slippage por lado y conserva el horario, los filtros, el umbral, el tamaño y las salidas de cada variante. El corte temporal se toma del snapshot local y la cobertura indica la última sesión elegible de Nueva York. La evaluación de 2026 requiere autorización expresa y reutiliza los modelos archivados.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_holdout_2026 --dataset $env:MES_PARQUET_DIR
```

La auditoría posterior `audit_mes_holdout_2026 --selection <id>` verifica los artefactos y desglosa las operaciones por estrategia, horario, dirección, score, riesgo, excursión favorable y motivo de salida. Los pares se cruzan por timestamp de señal y dirección para separar entradas compartidas de operaciones añadidas o desplazadas. El resumen por modelo agrupa las copias de una misma señal antes de comparar horarios.

#### Pruebas aisladas de salidas y concurrencia de VOLUME 0,65

`run_mes_volume_exit_isolation` compara el stop fijo con trailing, salida por falta de +0,5R tras seis velas y un filtro de segunda entrada, cada uno por separado. El filtro permite abrir otra posición del mismo lado si el cierre de la vela de señal es estrictamente favorable respecto al fill efectivo de la posición abierta. El filtro mide avance en precio desde un fill que ya incorpora slippage. Se usan controles de una y dos posiciones y la combinación previa de trailing y salida temporal.

Los escenarios comparten predicciones congeladas, dos contratos MES por entrada, dos ticks de slippage por lado y ventanas de entradas de 10:00 a 11:55 o 15:30 NY. El informe `trading.csv` y el cruce `paired_trades.csv` abarcan 2023, 2024–2025 y la cobertura archivada de 2026. La investigación posterior a la apertura de 2026 se registra como exploratoria en el catálogo.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_volume_exit_isolation
```

### MES-ML-EXTREMA-VOLUME-DELTA-001

Reutiliza los extremos locales de cierre con propagación de dos velas a cada lado y los extremos de mecha de `EXTREMA-NET-PNL`. Conserva los candidatos cuyo P&L hipotético neto es positivo a dos ticks por lado. Las etiquetas se simulan con el stop inicial de 1,5 ATR14, trailing a partir de un cierre de +1R y cierre horario. El filtro de etiquetas usa estas salidas deterministas antes de ajustar el modelo.

Un único LightGBM balanceado recibe MACD, cambio de RSI, distancia a EMA9, volumen relativo, presión de volumen y delta estimado. El delta repite el cálculo del dashboard sobre cada vela completa de cinco minutos. Es el volumen positivo si el cierre supera la apertura, negativo si cierra por debajo y cero si son iguales. El snapshot OHLCV carece de volumen agresor comprador y vendedor.

Con score direccional de 0,65 o mayor, la simulación abre dos MES en la apertura de la siguiente vela entre las 10:00 y las 15:30 NY. Una señal contraria confirmada cierra al siguiente open si el stop vigente no se activa primero. Si todavía se admiten entradas, puede abrirse la posición inversa en esa apertura después de cerrar la anterior. La liquidación es a las 15:55 NY y se mantiene un máximo de una posición simultánea. El backtest usa stop inicial, trailing, salida por señal contraria y liquidación horaria. Las etiquetas y el replay prescinden del objetivo fijo.

El modelo se entrena con mayo de 2019 a diciembre de 2022 y se congela para 2023, 2024–2025 y el tramo de 2026 cubierto por el snapshot. Ejecuta 0, 1 y 2 ticks por lado. El informe compara contra las variantes archivadas de VOLUME con cobertura y costes equivalentes, conservando el tamaño propio de cada referencia. 2026 ya se había consultado y el nuevo análisis es retrospectivo.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_volume_delta --dataset $env:MES_PARQUET_DIR
```

#### Variante RISK15

`MES-ML-EXTREMA-VOLUME-DELTA-001-RISK15` eleva a 15 puntos el riesgo máximo de una entrada tanto en el filtrado de etiquetas como en la ejecución. Conserva el cálculo de 1,5 ATR14, el riesgo mínimo de dos puntos y el redondeo al tick. Por encima de 15 puntos, el motor rechaza la entrada.

Regenera las etiquetas y ajusta un nuevo LightGBM balanceado con 2019–2022. En 2023, 2024–2025 y el tramo retrospectivo de 2026 compara en las mismas sesiones y a 0, 1 y 2 ticks contra los nueve controles archivados de 12 puntos. El informe conserva ambas referencias y los resultados emparejados por sesión.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_volume_delta --risk-limit 15 --dataset $env:MES_PARQUET_DIR
```

#### Variante ATR1-H5

`MES-ML-EXTREMA-VOLUME-DELTA-001-ATR1-H5` propaga dos velas a cada lado de los extremos de cierre y de mecha. Simula cada dirección por separado con 2 ticks y 0,75 USD por lado. El stop inicial se fija a un ATR14 de Wilder de la vela de señal, redondeado hacia arriba al tick, desde el fill efectivo. Las distancias válidas carecen de un mínimo o máximo adicional en puntos. El primer cierre favorable de +1R coloca el stop en el fill desde la apertura siguiente. Los nuevos cierres más favorables permiten ajustar el stop a 1R del cierre.

Una hipotética posición abierta sale en la apertura que sigue a la quinta vela completa o a las 15:55 NY, lo que ocurra antes. Una protección activa tiene prioridad sobre la salida temporal si la apertura activa el stop. Los huecos durante la simulación dejan la dirección sin evaluar. La etiqueta exige P&L neto positivo después de costes.

El backtest conserva la misma protección y prescinde del cierre a cinco velas. Sale por stop, señal contraria con score de al menos 0,65 o liquidación a las 15:55 NY. Usa dos MES, una posición simultánea y entradas de 10:00 a 15:30 NY. Las comparaciones abarcan todas las ejecuciones compatibles de VOLUME, incluidos los límites de 12 y 15 puntos, en 2023, 2024–2025 y 2026 retrospectivo a 0, 1 y 2 ticks por lado.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_ml_volume_delta --atr1-h5 --dataset $env:MES_PARQUET_DIR
```

#### ATR1-H5 · comprobación de ventanas de entrenamiento

`run_mes_atr1_h5_walkforward` ejecuta la misma estrategia ATR1-H5 sin
depender de los nueve controles históricos de otro ordenador y sin abrir
2026. Reutiliza el etiquetador, LightGBM y el replay ya existentes.
No modifica reglas, variables, balanceo, umbral 0,65, dos contratos,
horarios, comisiones ni escenarios de slippage.

El protocolo se fija antes de calcular resultados:

| Modelo | Entrenamiento (fin exclusivo) | Validación anual |
| --- | --- | --- |
| `fixed_2019_2022` | 2019-05-06 → 2023-01-01 | 2023, 2024 y 2025 por separado |
| `expanding_to_2023` | 2019-05-06 → 2024-01-01 | 2024 |
| `rolling_2020_2023` | 2020-01-01 → 2024-01-01 | 2024 |
| `expanding_to_2024` | 2019-05-06 → 2025-01-01 | 2025 |
| `rolling_2021_2024` | 2021-01-01 → 2025-01-01 | 2025 |

Son cinco modelos, siete pares entrenamiento–validación y 21 replays
(0, 1 y 2 ticks por lado). No se selecciona una ventana o umbral ganador.
Para cada año, las etiquetas se calculan una sola vez, con calentamiento
de 60 días naturales, y se verifican antes de reutilizarlas entre modelos.
Los eventos de cada etiqueta terminan en su misma sesión: no cruzan los
cortes temporales. Las variables de volumen pueden conservar `NaN`
cuando falta el historial requerido; se contabilizan y no se rellenan con
cero. Los infinitos se rechazan. El protocolo registra clases, sesiones,
valores ausentes y distancia KS de las distribuciones (sin interpretar
su p-valor como significación con velas dependientes).

```text
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_atr1_h5_walkforward --dataset data/mes/parquet/GLBX-20261118-KMQ4R7MY9M-v2
```

Los artefactos anuales, modelos e informe con `results.csv` y
`distribution_audit.json` quedan bajo `artifacts/mes_ml_classifier_001`.
Se registran los 21 escenarios en el catálogo, con el modelo, su periodo
de entrenamiento y el año de validación explícitos. Las variantes
reentrenadas se emparejan con el modelo fijo sobre el mismo año y coste.
Una comparación sin esos controles se identifica como tal; no se inventan
referencias. Las ejecuciones son investigación local y no validación LEAN.

Este contraste permite medir sensibilidad a las particiones, pero no
descarta por sí solo todos los defectos posibles del dataset o de las
etiquetas. Los periodos anteriores a 2026 ya se han inspeccionado y los
resultados siguen siendo exploratorios.

#### Resultados del contraste ATR1-H5 · 2026-12-01

Se han completado cinco entrenamientos, siete validaciones anuales y 21
replays con el protocolo anterior. Los 21 escenarios figuran en el catálogo.
No se han leído barras de 2026 en este estudio, modificado el umbral 0,65
ni cambiado las reglas de ejecución. Las etiquetas usan siempre dos ticks;
los escenarios de ejecución varían entre cero, uno y dos ticks por lado.

Resultados a **dos ticks por lado**, dos MES y 0,75 USD por contrato/lado:

| Entrenamiento | Validación | Operaciones | Neto USD | Drawdown USD |
| --- | --- | ---: | ---: | ---: |
| 2019–2022 | 2023 | 4 | +308,00 | 200,00 |
| 2019–2022 | 2024 | 4 | −42,00 | 282,00 |
| 2019–2023 | 2024 | 4 | +468,00 | 117,00 |
| 2020–2023 | 2024 | 0 | 0,00 | 0,00 |
| 2019–2022 | 2025 | 17 | −1.328,50 | 1.805,00 |
| 2019–2024 | 2025 | 5 | −300,00 | 498,50 |
| 2021–2024 | 2025 | 7 | −478,50 | 917,50 |

El entrenamiento de 2019 comienza el 6 de mayo. El caso sin operaciones
no aporta evidencia de rentabilidad ni un profit factor definido.
Todas las variantes de 2025 pierden también a cero y un tick.
Al modificar el fill, el trailing puede cambiar el recorrido de una
operación: los escenarios de costes se reproducen por separado y su P&L
no tiene que variar de forma monótona. No se aplica una segunda resta
del slippage informativo a los resultados calculados con fills.

Durante la auditoría se detectó que un stop en la reapertura podía ocultar
el motivo de hueco y permitir etiquetas con una ventana incompleta.
La corrección comprueba las barras entre entrada y salida y el máximo de
cinco velas, manteniendo la prioridad del stop en el replay. Seis targets
FLAT pasan a no evaluables: cuatro de 2019 y dos de 2020. Las 125.454 filas
de variables de 2019–2025 permanecen idénticas. Se repitió el estudio con
las etiquetas corregidas. Las 30 ejecuciones preliminares se han archivado
con un motivo y backup previo; se conservan sus modelos y artefactos.
También se corrigió el resumen financiero para admitir cero operaciones.

La AUC por dirección fuera de muestra está entre 0,56 y 0,58, frente a
0,67–0,72 en entrenamiento. El percentil 99 del score ganador direccional
queda entre 0,52 y 0,58 según el par; casi ninguna señal supera 0,65.
La ventana 2020–2023 alcanza como máximo 0,6485 en 2024 y no opera.
El entrenamiento fijo contiene 59.225 filas con etiqueta: 28.495 FLAT,
15.923 LONG y 14.807 SHORT. La escasez de entradas no se explica por una
ausencia de targets direccionales.

En filas con etiqueta evaluable, el volumen relativo falta en el
32,3–38,8 % de los entrenamientos y el 31,3–34,6 % de las validaciones.
La presión de volumen falta aproximadamente en el 22 % de ambos grupos.
Las otras cuatro variables no contienen ausentes. Se conserva el manejo
nativo de `NaN`; estas ausencias requieren revisar su relación con el
calentamiento, los contratos y los horarios, sin asumir que toda ausencia
es un defecto del proveedor. El contraste no permite descartar todos los
problemas de datos ni atribuir causalmente el resultado a una partición.
El tamaño operativo es insuficiente y el resultado es sensible a ventanas
y pequeñas correcciones de etiquetas. Además, el objetivo de etiquetado
es a cinco velas y el replay no tiene esa salida temporal: sus métricas
predictivas y financieras evalúan objetivos relacionados, pero distintos.

Informe local vigente:
`artifacts/mes_ml_classifier_001/atr1_h5_walkforward/reports/940d156faa19bcfdd8d1beb7503c5d1acbe7d781212eae9cbe7a64278349c02f/`.
Incluye `results.csv` (21 escenarios), `verified_2tick_results.csv`,
`distribution_audit.json`, `distribution_summary.json`, `verification.json`,
`label_fix_audit.json` y `dashboard_verification.json`. Los modelos y
predicciones vinculados quedan en los directorios habituales, excluidos de Git.

Comprobaciones ejecutadas: 135 pruebas de pytest aprobadas sobre etiquetado,
ejecución de investigación, particiones, métricas, catálogo y dashboard;
auditoría de los siete años y 21 escenarios con manifiestos, P&L, costes,
orden temporal y reproducción exacta de scores; `git diff --check`.
Streamlit AppTest cargó los artefactos reales del run `9a31b28ab2`,
alternando entrenamiento (2019-05-06) y validación (2023-01-03): 17 y 39
candidatos conservados, respectivamente, con variables y etiquetas
verificadas. Se comprobó el contenido serializable del gráfico; no se
realizó inspección manual del navegador ni ejecución del motor LEAN.
