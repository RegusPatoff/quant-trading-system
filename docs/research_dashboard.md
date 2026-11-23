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

- **Explorador.** Abre **Crear hipótesis** y completa nombre, estrategia, mercado,
  hipótesis y los campos opcionales. Los filtros permiten buscar por nombre,
  estrategia, mercado y estado. El selector abre el historial del experimento.
  Los experimentos se ordenan por fecha y hora de su última ejecución en UTC.
  Al abrir la vista se selecciona el más reciente y su fila se muestra en azul.
  Puedes seleccionar otro experimento. Los de fecha desconocida quedan al final.
  **Notas, conclusión y diario** permite editar el resumen y agregar entradas
  que se conservan al cerrar la aplicación.
- **Resumen.** Muestra métricas originales, parámetros, supuestos, procedencia,
  equity y drawdown. Un aviso señala una muestra pequeña.
- **Estadística.** Filtra por dirección o motivo de salida. Las agrupaciones,
  acumulados y rachas se calculan sobre esa selección usando el P&L guardado.
  El histograma requiere diez operaciones y la vista mensual, dos meses.
- **Velas.** Selecciona una operación. Se consultan los minutos próximos al
  rango y a la operación. El gráfico usa Nueva York, y la unión entre la
  señal y el fill se hace en UTC con identidad del contrato y dirección.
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
  la vela de señal, el stop ATR y el objetivo 2R.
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
