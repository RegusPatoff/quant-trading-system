# Histórico MES de Databento

La ingestión lee el lote mensual local de `GLBX.MDP3`, esquema `ohlcv-1m`,
instrumento continuo `MES.n.0`. El rango solicitado es
`[2019-05-06, 2026-11-01)` UTC. El lote inspeccionado contiene 90 CSV.ZST,
`metadata.json`, `manifest.json` y `condition.json`, sin subdirectorios.
Los 92 archivos declarados en el manifiesto se verifican por tamaño y SHA-256.
El informe contiene las huellas de todos los archivos y las versiones usadas.

## Uso desde PowerShell

Ejecuta desde la raíz del repositorio con el entorno `quant-trading`.
Se verificó con Python 3.11.11, pandas 3.1.1, PyArrow 26.0.1,
Zstandard 0.25.0 y NumPy 2.4.6. Si faltan estas dependencias en otro equipo,
instala el extra opcional con `conda run -n quant-trading python -m pip install -e ".[mes-data]"`.

```powershell
$source = 'C:\DATA\DATOS\MARKET\DATABENTO\MES\GLBX-20261118-KMQ4R7MY9M'
$env:MES_PARQUET_DIR = 'C:\DATA\DATOS\MARKET\DATABENTO\MES\parquet\GLBX-20261118-KMQ4R7MY9M-v2'

conda run --no-capture-output -n quant-trading python -m quant_trading.data.databento_mes inspect $source
conda run --no-capture-output -n quant-trading python -m quant_trading.data.databento_mes import $source $env:MES_PARQUET_DIR
```

El importador descomprime en memoria un archivo a la vez, ordena las barras y
escribe Parquet comprimido por año y mes UTC. Publica el directorio completo
mediante un renombrado al terminar. Reutiliza el snapshot si coinciden la
versión del formato, las huellas del lote y la presencia de los Parquet. Para
un lote distinto, usa un directorio de destino nuevo. Los originales se abren
en modo lectura. La ingestión funciona con archivos locales y prescinde del SDK
de Databento y de credenciales.

## Lectura y semana de referencia

```powershell
@'
from quant_trading.data.databento_mes import load_mes_bars

bars = load_mes_bars("2024-10-07", "2024-10-12", timezone="America/New_York")
candles = bars.set_index("bar_start_ny")[["open", "high", "low", "close", "volume"]]
print(f"{len(candles):,} bars of one minute")
print(candles.head())
print(bars[["instrument_id", "contract_symbol"]].drop_duplicates())
'@ | conda run --no-capture-output -n quant-trading python -
```

Los límites sin zona se interpretan en UTC. Si quieres delimitar fechas civiles
de Nueva York, pasa límites con zona explícita. El filtro es
`start <= bar_start_utc < end` y PyArrow lo aplica con poda de particiones antes
de convertir a pandas. Puedes pasar `directory=...` como alternativa a
`MES_PARQUET_DIR`. Para otra zona, `timezone` añade columnas `bar_start_local`
y `bar_end_local`; UTC y Nueva York siempre se entregan.

| Columnas | Tipo y significado |
| --- | --- |
| `ts_event`, `bar_start_utc`, `bar_end_utc` | Timestamp UTC con precisión de nanosegundos. El original representa el inicio inclusivo, el final se deriva sumando un minuto. Una señal que utiliza el cierre solo puede evaluarlo a partir de ese final. |
| `bar_start_ny`, `bar_end_ny` | Los mismos instantes en `America/New_York`, con DST. |
| `open`, `high`, `low`, `close` | `float64`, puntos de índice originales, sin ajuste por rollover. Un tick de 0,25 puntos es exactamente representable. |
| `volume` | Entero anulable, volumen en contratos. |
| `instrument_id`, `publisher_id`, `rtype` | Enteros anulables si están en el CSV. |
| `symbol`, `contract_symbol` | Símbolo de origen y símbolo negociable, respectivamente. Este lote solo ofrece el alias continuo. |
| `contract_changed` | Booleano anulable. Cambio respecto a la barra anterior del snapshot mediante símbolo negociable reconocible o, en su ausencia, mediante identificador. Nulo cuando falta una comparación del mismo tipo. |

`MES.n.0` representa el primer contrato por interés abierto en la convención
de Databento. Los IDs se conservan junto con fecha y editor. Al faltar un mapeo
local de ID y fecha a símbolo negociable, `contract_symbol` queda nulo. Un
cambio detectado se atribuye a la primera barra observada con la nueva identidad.
Para comparar con LEAN, primero concilia contrato, zona, rango y sesiones.  
[Semántica OHLCV](https://databento.com/docs/schemas/ohlcv) ·
[Simbología continua](https://databento.com/docs/conventions/symbology)

## Auditoría

`quality.json` reside en el snapshot. Incluye inventario, rangos, recuentos
anuales, duplicados por timestamp, nulos de origen y normalizados, precios
finitos/positivos/alineados al tick y consistencia OHLC, volúmenes inválidos,
negativos o cero, cambios de contrato y cobertura. Los duplicados y anomalías
OHLCV se conservan y cuentan. Un timestamp ilegible, fuera de rango o un
solapamiento entre archivos bloquea la publicación, porque impide ordenar el
lote de forma fiable.

La referencia semanal de CME contempla la pausa diaria de 17:00 a 18:00,
la de 16:15 a 16:30 y el cierre del viernes al domingo, en hora de Nueva York.
El informe lista fechas UTC sin barras y tramos de al menos cinco minutos
ausentes durante el horario habitual. Es una aproximación que requiere
contrastar festivos, cierres anticipados y cambios históricos de horario.
Databento solo emite barras de minutos con operaciones, así que un hueco
requiere investigación antes de clasificarlo como pérdida de datos.
`condition.json` aporta condiciones diarias del proveedor, sin granularidad
de minuto. No se rellenan huecos ni se calculan ajustes de precios.  
[Horario CME Globex](https://www.cmegroup.com/articles/faqs/micro-e-mini-equity-index-futures-frequently-asked-questions.html)
