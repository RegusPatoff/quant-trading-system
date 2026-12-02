# Catálogo y dashboard de investigación

El catálogo SQLite guarda tres entidades. **Experimento** contiene la hipótesis,
mercado, estrategia, instrumento, etiquetas, estado, notas, conclusión y
decisión, con una referencia opcional a otro experimento. **Run** pertenece a
un experimento y guarda el ID reproducible, metadatos, configuración y métricas
originales, ruta de archivos, huellas y estado. **Diario** guarda entradas
fechadas e independientes asociadas al experimento.

La base predeterminada es `artifacts/research.sqlite3`. Puedes cambiarla con
`QUANT_CATALOG` o mediante `--catalog` en el CLI. SQLite aplica claves foráneas,
transacciones de escritura y migraciones numeradas con `PRAGMA user_version`.
Los CSV y Parquet permanecen en sus propios archivos. El catálogo toma una
copia lógica de los JSON originales, y el visor abre los CSV en modo lectura
y comprueba sus huellas. Se verifica la huella del informe del snapshot antes
de cargar velas, sin hashear el histórico completo.

Un run con archivos ausentes al importar se conserva como incompleto. Un
archivo que falta más tarde se señala al consultar. Una importación idéntica
es idempotente. Una importación con ese ID y un contenido distinto genera un
error. Los errores del ejecutor se registran por separado con identificadores
de intento. Para los runs históricos, la fecha de ejecución y el estado limpio
o modificado de Git pueden ser desconocidos aunque se disponga de un commit y
de huellas de código. La fecha de registro en UTC está siempre disponible.

## Apertura local

Desde PowerShell, en la raíz del repositorio. El entorno probado usa Streamlit
1.67.0 y Plotly 7.1.0. En otro equipo instala los extras cuando falten.

```powershell
conda run -n quant-trading python -s -m pip install -e ".[mes-data,dashboard]"
conda run --no-capture-output -n quant-trading python -s -m streamlit run scripts/research_dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Abre `http://127.0.0.1:8501`. Si cambias la ubicación del catálogo, define
`$env:QUANT_CATALOG` antes de iniciar Streamlit. Usa `Ctrl+C` para detenerlo.

**Mostrar archivados**, en la barra lateral, incluye el historial archivado
en la vista actual. Para consultar también las ejecuciones con pérdidas,
desactiva **Solo P&L neto positivo**. El comando `archive-all` del catálogo
marca todas las fichas y ejecuciones existentes como archivadas. Conserva
sus identificadores, notas y artefactos. Una ejecución nueva activa su
ficha y deja archivadas sus ejecuciones anteriores.

**Solo P&L neto positivo** está activado por defecto. En el Explorador
aparece justo debajo de **Experimentos** y en el resto de vistas se
encuentra en la barra lateral. El filtro muestra las ejecuciones completadas
cuyo P&L neto es mayor que cero. Desactívalo para consultar el historial completo.

- **Explorador.** Abre **Crear hipótesis** y completa nombre, estrategia, mercado,
  hipótesis y los campos opcionales. Los filtros permiten buscar por nombre,
  estrategia, mercado y estado. El selector abre el historial del experimento.
  Los selectores **Temporalidad**, **Slippage (ticks/lado)** y **Periodo** se pueden
  combinar. Filtran el historial visible y las ejecuciones que optan al mejor P&L.
  Por defecto se listan los experimentos con ejecuciones visibles, ordenados
  por fecha y hora de su última ejecución visible en UTC. Activa **Mostrar
  fichas sin ejecuciones visibles** para consultar también sus fichas y notas.
  Para cada experimento, la tabla muestra el mayor P&L neto de las ejecuciones
  completadas que coinciden con los selectores, junto con su drawdown máximo,
  slippage en ticks por lado, temporalidad y periodo del backtest. El periodo
  muestra las fechas de inicio y fin incluidas. Cuando la señal y la ejecución usan
  velas de distinta duración, la columna muestra ambas. En caso de empate se elige
  el menor drawdown.
  La fila con el mejor P&L neto entre las que se muestran
  se resalta en verde. Al abrir la vista se selecciona el experimento más reciente.
  Si la fila seleccionada corresponde a otro experimento, se resalta en azul.
  Los experimentos de fecha desconocida quedan al final.
  **Notas, conclusión y diario** permite editar el resumen y agregar entradas
  que se conservan al cerrar la aplicación.
- **Resumen.** Muestra métricas originales, parámetros, supuestos, procedencia,
  equity y drawdown. Un aviso señala una muestra pequeña.
  Los runs de [MES-ML-CLASSIFIER-001](mes_ml_classifier_001.md) muestran
  también las métricas de clasificación por partición, las matrices de
  confusión, la distribución de scores y la comparación con MACD-BASE.
- **Estadística.** Filtra por dirección o motivo de salida. Las agrupaciones,
  acumulados y rachas se calculan sobre esa selección usando el P&L guardado.
  El histograma requiere diez operaciones y la vista mensual, dos meses.
- **Velas.** Selecciona una operación. Se consultan los minutos próximos al
  rango y a la operación. El gráfico usa Nueva York, y la unión entre la
  señal y el fill se hace en UTC con identidad del contrato y dirección.
  Con **Sesión completa** puedes elegir una fecha con operaciones, ordenada
  de más antigua a más reciente, y ver las velas de **09:30 a 16:00 NY**.
  El gráfico marca las entradas y las salidas de la ejecución seleccionada.
  VAH, VAL y POC muestran el perfil acumulado, actualizado con velas cerradas.
  Los rombos muestran las señales descartadas que figuran en el historial.
  Consulta el motivo al pasar el cursor o en **Señales descartadas**.
  La tabla de operaciones incluye los fills, el motivo de salida y el P&L neto.
  Si faltan velas, aparece un aviso.
  En LightGBM, los controles independientes separan targets retrospectivos,
  predicciones, entradas, salidas, stop-loss y take-profit. La selección
  de una operación abre su ventana de velas, con sus features y scores.
  Los targets aparecen por defecto como flechas rellenas, igual que en
  **Etiquetas**. Los rombos huecos indican predicciones al cierre y los
  triángulos grandes indican el precio de entrada. LONG queda debajo de
  la vela y SHORT encima en las marcas de target y predicción.
  En las ejecuciones con filtro por extremos, **Etiquetas en el gráfico**
  permite ver **Todas**, **Iniciales**, **Conservadas** o **Eliminadas**.
  Las flechas marcan los candidatos, los círculos azules los conservados
  y las cruces los eliminados o sin evaluar. El detalle al pasar el cursor
  muestra el motivo y el P&L hipotético o recorrido neto cuando esté disponible.
  En los modelos multicategoría, **Predicciones a mostrar** permite elegir
  **Con filtro de confianza** o **Todas (sin filtro de confianza)**.
  La segunda opción muestra la clase ganadora de cada vela con scores
  disponibles, incluyendo FLAT y direcciones con confianza insuficiente.
  Las casillas LONG, SHORT y FLAT permiten ocultar cada clase; los empates
  se muestran como FLAT, igual que en el algoritmo.
  **Umbral visual (%)** comienza con el valor registrado en la ejecución
  seleccionada, por ejemplo 55 %. En el modo filtrado se dibujan LONG y
  SHORT cuando ganan y alcanzan ese umbral, incluyendo la igualdad.
  Una línea en el panel de scores señala el umbral visual.
  Estos controles cambian únicamente el gráfico y las columnas de análisis
  visual: no reentrenan, no ejecutan backtests ni modifican operaciones,
  métricas, predicciones archivadas o criterios de riesgo.
  El tooltip de cada predicción muestra los scores LONG, SHORT y FLAT,
  la ganadora sin filtro, la decisión con el umbral visual, la decisión
  archivada y el estado histórico de ejecución. Una predicción revelada
  al bajar el umbral puede conservar `low_confidence` como estado histórico.
  El detalle de la vela y la tabla de features permiten comparar las
  decisiones visuales con las archivadas. Los modelos antiguos de dos
  clasificadores independientes conservan sus controles originales y no
  se les atribuye una tercera clase FLAT.
  **Variables por vela, predicciones y targets** incluye **Delta estimado
  (contratos)** junto a las variables del modelo. En las ejecuciones que
  usan `volume_delta`, la tabla se abre por defecto y muestra el valor
  archivado cuando está disponible. El detalle al pasar por una vela
  también lo muestra.
  En los **targets retrospectivos** de las variantes con etiquetas de
  P&L, el tooltip muestra la regla de selección, el umbral de etiquetado,
  el P&L neto hipotético, entrada, salida, motivo de salida y comisiones.
  En MULTICLASS-2R se exige alcanzar 2R y P&L neto mayor que cero; si los
  dos lados cumplen, se explica la selección por mayor P&L neto.
  El P&L proviene de `label_events.parquet`, vinculado a la ejecución por
  los identificadores de modelo/predicción, manifiesto, hashes, periodo,
  dataset, timestamp UTC de disponibilidad y dirección.
  Se muestran los costes **de etiquetado**, que pueden diferir del escenario
  de slippage del backtest: las etiquetas actuales usan 2 ticks y 0,75 USD
  por lado. Es una operación hipotética independiente de las entradas reales
  del replay. Los umbrales de confianza original y visual se identifican
  por separado; no intervienen en la selección del target.
  Se incluyen las variables archivadas de esa misma vela (`macd_diff`,
  `rsi_change`, `price_vs_ema9` y las demás features configuradas), con la
  hora de cierre en NY. La flecha permanece en la apertura de la vela.
  Si faltan o no se pueden verificar los eventos, el visor avisa y marca
  el P&L como no disponible. No lo estima a partir de las operaciones del
  backtest ni recalcula las etiquetas. Los targets de experimentos antiguos
  sin ese P&L archivado muestran únicamente la información disponible.
  La gráfica LightGBM incluye **EMA9 sobre el precio** y cruces confirmados
  entre cierre y EMA9. Debajo del precio, delta estimado y scores se añaden
  los paneles **MACD/Signal**, **RSI14/ΔRSI** y **distancia a EMA9**.
  MACD usa EMA12 menos EMA26 y su línea Signal es una **SMA9 del MACD**.
  Su histograma corresponde a `macd_diff = MACD - Signal`; los marcadores
  señalan cruces alcistas y bajistas. El RSI usa Wilder de 14 periodos;
  `rsi_change` es la diferencia respecto al RSI de la vela anterior y se
  representa en el eje derecho. Los niveles 30/50/70 son referencias
  visuales, sin introducir reglas de entrada. La distancia se representa
  como porcentaje y su tooltip conserva el valor de la feature:
  `price_vs_ema9 = (close - EMA9) / close`.
  **Alineación de indicadores** permite dibujar sobre la **Vela del target**
  (predeterminado) o sobre su **Cierre (confirmación)**. En el primer caso,
  el valor se coloca en la apertura solo para comparar velas; el tooltip
  identifica el intervalo y confirma que el dato se conoce al cierre.
  Las predicciones y ejecuciones conservan sus timestamps originales.
  Todos los paneles comparten el eje temporal y el zoom. La leyenda permite
  ocultar líneas y cruces. Los tooltips de targets y la tabla también
  muestran MACD, Signal, RSI14 y EMA9 junto a las variables del modelo.
  Los indicadores se reconstruyen con las funciones existentes sobre todo
  el histórico archivado, incluido el calentamiento y los segmentos por
  contrato o interrupción, antes de recortar la sesión o una operación.
  Se verifica su concordancia con las tres features archivadas. Si faltan
  datos o hay discrepancias, el visor avisa y conserva el gráfico anterior.
  No se reentrenan modelos, recalculan etiquetas ni ejecutan backtests.
  Al pasar el ratón sobre una **vela del precio**, el tooltip añade los
  valores de todas las variables configuradas en el experimento y su hora
  de disponibilidad al cierre, con el mismo formato que en los targets.
  La vela permanece en su timestamp de apertura. La variante terminada
  en `BALANCED-CONTEXT` muestra cinco variables, incluyendo `macd_atr` y
  `rsi14`. Si una variable no está disponible, aparece explícitamente como
  tal; no se sustituye por cero. Las vistas de estrategias sin variables
  ML conservan su tooltip de precios habitual.
  Traslada un snapshot con la opción de ruta alternativa en la vista.
  Para [MES-VAR-001](mes_var_001.md), alterna **Operaciones** y **Setups
  descartados** para ver las velas de rechazo y confirmación, niveles
  congelados, eventos y trayectoria del stop.
  Debajo del precio, **Delta estimado** muestra el volumen de cada minuto
  con el signo del movimiento entre apertura y cierre. Una vela plana
  tiene delta cero. Los Parquet OHLCV guardan volumen total por minuto.
  El delta por lado agresor requiere datos de operaciones individuales.
  Los experimentos [MACD MTF](mes_macd_mtf_001.md) incorporan un panel
  compartido de MACD, Signal, histograma y cruces, y muestran en precio
  la vela de señal, el stop ATR y el objetivo 2R. Con **Velas de precio**
  se puede ver el precio de un minuto con el MACD al confirmarse o ver
  las velas agregadas que usó el indicador. El delta estimado se calcula
  con el volumen y la dirección de cada vela mostrada.
- **Comparador.** Selecciona dos o más runs completados. La tabla usa sus
  métricas originales. Las diferencias de periodo, contrato o capital impiden
  superponer curvas. Las diferencias de datos, costes, reglas y motor se
  muestran como avisos. El comparador carece de ranking.
- **Diagnóstico F1.** Selecciona un baseline por periodo y coste de slippage.
  Las pestañas muestran el embudo y los rechazos, la comparación emparejada
  A–D, el efecto temporal de confirmar y las excursiones y salidas.
  El [informe de F1](fvab_f1_diagnostics.md) incluye los resultados y la
  metodología de las ablaciones.

## Registrar backtests

Puedes consultar el ID del experimento en el explorador o con `list`.
El wrapper llama al ejecutor existente y registra sus artefactos sin cambiar
el hash. Usa una clasificación acorde a la intención de la prueba.

```powershell
$env:MES_PARQUET_DIR = 'C:\DATA\DATOS\MARKET\DATABENTO\MES\parquet\GLBX-20261118-KMQ4R7MY9M-v2'
$experimentId = 'ID_DEL_EXPERIMENTO'
conda run -n quant-trading python -s -m quant_trading.research.registry list
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.registry run-mes-orb $experimentId --start 2024-10-07 --end 2024-10-12 --commission 0.75 --output artifacts/mes_orb
```

Para un backtest ya existente, ejecuta `import-run EXPERIMENT_ID DIRECTORIO_RUN`
con el mismo módulo. `--dataset` permite asociar la ruta al snapshot. La
corrida del 7–11 de octubre de 2024 está registrada en el catálogo local bajo
`MES_ORB_BASELINE`, con el ID original y clasificación de exploración.

## Entrenamiento y validación de ATR1-H5

Para los nuevos runs ATR1-H5 con protocolo cronológico, **Velas → Datos
del modelo** permite alternar entre **Validación** y **Entrenamiento**.
Cada opción muestra únicamente las sesiones de su propio periodo. El
entrenamiento se identifica como dentro de muestra y no muestra fills
operativos. Los rombos y filtros de **Target LONG/SHORT** permiten ver
etiquetas iniciales, conservadas y eliminadas, con sus motivos y P&L.
El tooltip de la vela y la tabla conservan las seis variables y los tres
scores. La visualización de entrenamiento usa los valores archivados;
no reconstruye indicadores desde una sesión recortada.

Los archivos se verifican contra el manifiesto del modelo para entrenar
y contra el de predicción para validar. **Resumen** etiqueta las particiones
con sus fechas reales, en lugar de suponer siempre 2019–2022 / 2023.
Desmarca **Solo P&L neto positivo** para inspeccionar también los escenarios
perdedores y selecciona el año/coste/modelo de la ejecución que quieres ver.
Estos datos son los de ATR1-H5; la página **Etiquetas** dedicada a
MES-LOCAL-EXTREMA-001 corresponde a otro experimento.

## Copia de seguridad y restauración

Detén nuevas importaciones mientras copias el conjunto de archivos. Crea un
snapshot consistente de SQLite con el subcomando `backup`.

```powershell
conda run -n quant-trading python -s -m quant_trading.research.registry backup 'D:\RESPALDOS\quant-lab\artifacts\research.sqlite3'
```

Copia también los directorios de artefactos que referencian los runs y una
copia de los snapshots Parquet, o conserva su ubicación y huella. El backup
de SQLite conserva las referencias. Para restaurar, ubica la base junto a los
artefactos con la misma estructura relativa que en origen y apunta
`QUANT_CATALOG` a la copia restaurada. Las rutas externas al árbol del
catálogo requieren conservar su relación relativa o volver al árbol original.
En Windows, las referencias entre unidades son absolutas. El visor ofrece una
ruta alternativa para el Parquet si cambia su ubicación. Verifica que el
catálogo abre, que los CSV pasan la comprobación SHA-256 y que el visor carga
las velas antes de retirar el respaldo anterior.

## Alcance

El esquema admite hipótesis de distintos mercados y estrategias. Esta primera
versión espera los cinco artefactos CSV/JSON del ejecutor y el visor Parquet
está conectado al esquema Databento MES. Nuevos motores pueden producir el
mismo contrato de exportación o añadir adaptadores. La vista de velas exige que
los minutos pertenezcan al instrumento de la operación. La corrida histórica
actual conserva su identidad numérica, sin ticker negociable confirmado.
