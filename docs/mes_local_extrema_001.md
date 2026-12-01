# MES-LOCAL-EXTREMA-001

## Fase 1 · Ventanas y etiquetas

| Partición | Inicio NY | Fin exclusivo NY |
| --- | --- | --- |
| Entrenamiento | 2025-01-06 | 2025-02-18 |
| Validación | 2025-02-18 | 2025-03-03 |
| Test reservado | 2025-03-03 | 2025-03-17 |

El gráfico usa velas completas de cinco minutos de la sesión regular
de Nueva York. LONG es un mínimo local de los `low` y SHORT es un
máximo local de los `high`. Se exige 1 punto de prominencia y 10
velas entre extremos del mismo tipo, dentro de una sesión, segmento y contrato.
La etiqueta se asigna a la vela pivote. Los extremos de bloque y las velas
detectadas en ambas direcciones quedan sin clase. El resto es FLAT.

Los extremos son etiquetas retrospectivas. La fase 1 publica entrenamiento
y validación en **Vista → Etiquetas** y deja cerrado el test. El catálogo
contiene la ficha del experimento. El manifiesto y los archivos de etiquetas
se guardan junto al catálogo. La pantalla permite revisar las velas, el
precio del pivote, la prominencia y los recuentos por sesión.

### Filtro de recorrido

Sobre cada pivote LONG o SHORT, toma la apertura siguiente como referencia
y mide el máximo avance en su dirección durante diez velas completas,
incluida la de entrada. La ventana permanece en la misma sesión, segmento
y contrato. Descuenta una vez los costes de ida y vuelta de 2 ticks y
0,75 USD por lado, equivalentes a 1,30 puntos MES. Conserva la etiqueta si
el recorrido neto alcanza el ATR14 de Wilder al cierre del pivote.

Las etiquetas con poco recorrido pasan a FLAT en la copia filtrada. Con
ventana incompleta o ATR sin calentar quedan sin evaluar y sin clase.
El gráfico distingue ambos casos de los pivotes conservados. El resumen
concilia cuántas etiquetas cambian por partición y dirección. El
etiquetado original conserva su propio manifiesto. La métrica mide
excursión favorable retrospectiva y no simula salidas ni stops. Los
resultados previos con seis velas quedan en el archivo de la versión 1.

**Con propagación ±2 velas** añade hasta dos velas anteriores y dos
posteriores a cada pivote antes del filtro. Solo se propaga a velas FLAT
del mismo bloque. Se conservan los pivotes originales y las propuestas
en direcciones opuestas sobre una misma vela quedan sin clase. Cada
candidata usa su propia apertura siguiente, ventana de diez velas y ATR
al cierre. El selector **Etiquetado** permite comparar con **Solo pivotes**.

### Opciones para el entrenamiento

- **Iniciales** usa `target`, las etiquetas anteriores al filtro de recorrido.
- **Filtradas** usa `filtered_target`, con un recorrido neto mínimo de 1 ATR
  en diez velas y con los costes de la fase 1.

El primer contraste propuesto mantiene la misma propagación ±2 en ambas
opciones. En entrenamiento y validación hay 1.485 etiquetas direccionales
iniciales y 927 filtradas. Las 186 candidatas sin evaluación válida quedan
sin clase en la versión filtrada. Para comparar el efecto del filtro, se
contrastan las dos opciones también sobre las mismas velas evaluables.

## Indicadores para decidir en la revisión

| Familia | Primera tanda propuesta | Para una revisión posterior |
| --- | --- | --- |
| Price action | Posición del cierre en el rango, desequilibrio entre mechas y retorno de 3 velas en ATR | Distancia a máximos y mínimos de velas previas, proporción de cuerpo, retornos de 1 y 6 velas |
| Momentum | Histograma MACD y su cambio en ATR, RSI14 | Cambio de RSI14 |
| Tendencia | Distancia a EMA9 y pendiente de EMA20 en ATR | Posición relativa de EMA9 y EMA20 |
| Perfil y volumen | Distancias firmadas a VAH, VAL y POC en ATR. Volumen relativo como bloque separado | Distancia al VWAP acumulado |
| Volatilidad y contexto | Rango de la vela en ATR | Rango acumulado de la sesión y hora NY |

Los niveles del perfil se toman antes de abrir la vela evaluada. Las demás
variables usan información hasta su cierre. Los pivotes, la prominencia
retrospectiva y el recorrido futuro se usan exclusivamente al etiquetar.

Con 28 sesiones de entrenamiento y 9 de validación, la primera búsqueda
exhaustiva se propone sobre combinaciones de bloques, con el mismo
clasificador y los mismos ajustes en las dos variantes de etiquetas.
Se propone ordenar por F1 macro y acompañarlo de accuracy, precisión
y recall separados para LONG y SHORT, matriz de confusión y cobertura
de señales. El test queda para el modelo y los umbrales definitivos.

## Estudio de variables con etiquetas filtradas

Las 13 variables de la primera tanda y las 11 de la segunda se agrupan
en ocho bloques: vela, retornos, estructura, momentum, tendencia, perfil,
volumen y sesión. Se prueban las 255 combinaciones no vacías de bloques y
la referencia histórica de 11 variables. Cada clasificador LightGBM se
entrena en enero y febrero y se puntúa exclusivamente en la validación
cronológica. Se mantiene el peso balanceado por clase y la confianza
direccional mínima de 0,55 para todos los conjuntos. FLAT forma parte del
entrenamiento. Las velas sin clase quedan fuera de las métricas y del ajuste.

El comando `python -m quant_trading.research.run_mes_local_extrema_study`
reutiliza el etiquetado filtrado con propagación. Registra el ranking,
las variables, la matriz de confusión, un modelo exportado y las
predicciones de validación asociadas. **Vista → Etiquetas → Clasificadores**
muestra los resultados. El F1 macro ordena la tabla, con desempate por
precisión direccional, accuracy equilibrada y menor número de variables.
La precisión direccional es la media de la precisión LONG y SHORT, y la
cobertura es la proporción de velas evaluadas con señal LONG o SHORT.

El argumento `--oversample` repite las clases minoritarias con semilla 42
hasta alcanzar el tamaño de la mayoritaria en entrenamiento. Conserva cada
fila original etiquetada y usa un único remuestreo para los 256 modelos.
Elimina los pesos adicionales por clase en esta variante. El estudio coteja
la matriz original y las etiquetas de validación contra el archivo con pesos
y registra la comparación de ambos métodos para sus grupos ganadores.
**Balanceo de clases** en el dashboard permite consultar ambos rankings.

## Backtest del modelo con pesos por clase

`python -m quant_trading.research.run_mes_local_extrema_backtest --dataset <ruta>`
verifica el modelo ganador de nueve variables y reproduce sus predicciones
archivadas. Procesa validación y el test de marzo con el modelo y la confianza
de 0,55 congelados. El entrenamiento previo al 18 de febrero sirve como
historial de indicadores. Las entradas del backtest proceden de predicciones.

El motor opera una posición MES a la vez, con reentradas, desde las 10:00
hasta las 15:30 NY. Liquida a las 15:55. El stop inicial se calcula a 1,5 ATR,
redondeado al tick, y admite 2 a 12 puntos. El objetivo es 2R. Desde un cierre
favorable de +1R, el trailing sigue al precio a 1R sin ampliar el stop.
Los escenarios usan 0, 1 y 2 ticks y una comisión de 0,75 USD por lado.
El catálogo conserva cada ejecución y la vista **Velas** muestra las
predicciones, fills, stops y trailing archivados.
Si una sesión del backtest carece de etiquetas archivadas, **Target LONG**
y **Target SHORT** muestran la reconstrucción retrospectiva de esa sesión
a partir de las velas del run y del historial de ATR.

La opción `--risk-16-5` eleva solo el máximo de riesgo inicial de 12 a
16,50 puntos. Conserva el stop de 1,5 ATR y rechaza distancias mayores.
Empareja las sesiones y costes con el control archivado. El SHORT del
3 de marzo a las 14:45 NY motivó el cambio, por lo que marzo pasa a ser
un periodo diagnóstico para esta variante. El informe incluye el P&L
emparejado al excluir ese día.

## Auditoría de predicciones y operativa

`python -m quant_trading.research.audit_mes_local_extrema_operations --control 1feb2dbc9b`
reproduce el control de febrero con las velas, scores y costes archivados.
Simula las señales por separado y calcula una cota retrospectiva de P&L
con una sola posición simultánea. Esta cota elige operaciones conociendo
sus salidas. Sirve para medir el margen de selección sobre las señales
existentes.

La búsqueda conserva el modelo, el trailing y los costes de 2 ticks.
Prueba 81 combinaciones de confianza, límite de riesgo, dirección y
horario. El ranking y la frontera de P&L/drawdown de febrero son
exploratorios. También registra una selección en las primeras cinco
sesiones por P&L menos drawdown y su comprobación en las cuatro restantes.
Ambos tramos pertenecen a la validación ya utilizada para elegir variables.

## Posiciones concurrentes sin filtro de riesgo inicial

`python -m quant_trading.research.run_mes_local_extrema_concurrent --control 1feb2dbc9b`
reutiliza las predicciones congeladas de validación a 2 ticks. Cada
señal direccional con confianza de al menos 0,55 dentro del horario
abre su propio contrato en la apertura siguiente. Elimina el rango
admisible de riesgo de la entrada y conserva el cálculo del stop ATR,
el objetivo 2R, el trailing y el cierre de las 15:55.

El drawdown se calcula sumando las valoraciones de todas las posiciones
al mismo cierre de cinco minutos. Los contratos LONG y SHORT pueden
coexistir como posiciones simuladas independientes. El archivo
`concurrent_exposure.csv` registra la exposición bruta simultánea.

Con `--directional-filters`, una variante de la misma ejecución descarta
LONG con menos de 1 ATR hasta el máximo de las 10 velas anteriores y SHORT
cuando el volumen relativo a las 6 velas anteriores supera 1,5. Un valor
ausente deja pasar la señal, como en el análisis de febrero. El registro
coteja los fills conservados con el control concurrente e identifica cada
señal filtrada. Febrero es la muestra que motivó ambas reglas.

`python -m quant_trading.research.run_mes_local_extrema_augmented --control cc98ac63d5`
amplía el modelo de nueve variables con el histograma MACD, el cambio
de RSI14 y la distancia relativa a EMA9. Entrena con las etiquetas
filtradas originales y pesos balanceados. Vuelve a ejecutar febrero con
el umbral de 0,55, los mismos costes y filtros LONG/SHORT y la misma
operativa concurrente. La comparación registra las operaciones comunes
y las exclusivas de cada modelo. Marzo queda fuera de este contraste.
