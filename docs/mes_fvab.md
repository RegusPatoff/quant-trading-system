# MES Failed Value Area Breakout · MES-FVAB-001 v1.0.0

La hipótesis es que una ruptura fallida del área de valor previa puede revertir
con expectativa positiva después de costes. El catálogo conserva el estado
`EXPLORATORY` y la decisión pendiente. El backtest usa el Parquet existente.

La [auditoría de operaciones](fvab_audit.md) documenta trayectorias, excursiones
y propuestas para nuevas pruebas independientes.
La [estrategia FVAB-002](mes_fvab_002.md) registra por separado la confirmación
direccional y las salidas por rechazo de niveles congelados.

## Perfil y calendario

- `ohlcv_uniform_range_v1` convierte LOW y HIGH a ticks enteros de 0,25 puntos.
  Reparte el volumen entero entre todos los ticks inclusivos y asigna una unidad
  adicional a los ticks más bajos hasta agotar el resto. El histograma conserva
  exactamente el volumen. Es una aproximación que desconoce el volumen real
  negociado por precio. La interfaz acepta otro constructor de histograma cuando
  se disponga de trades individuales.
- `value_area_expansion_v1` elige el máximo del histograma. Si hay empate, usa el
  precio más cercano al centro del rango de precios y después el más bajo.
  Desde el POC incorpora el vecino de mayor volumen, con prioridad inferior en
  empates, hasta alcanzar al menos el 70 %. Los ticks vacíos intermedios cuentan
  como niveles de volumen cero. La cobertura exacta se calcula mediante una
  fracción y se exporta como decimal.
- Se cruzan los calendarios locales XNYS y CMES de `exchange-calendars` con las
  barras reales de MES. Se exige una ventana normal de 09:30 a 16:00 NY para el
  perfil. Festivos y fines de semana ordinarios permiten usar la última sesión
  programada, mientras que un cierre temprano o una incidencia de una sesión
  programada bloquean el arrastre. Los calendarios genéricos pueden omitir
  excepciones específicas de MES. Se registran incompletitud y ventanas
  degradadas según el informe local. La disponibilidad se mide con barras
  observadas y una ausencia puede corresponder a un minuto sin transacciones.
- El perfil se construye después de procesar las decisiones del día y solo se
  usa en la siguiente sesión admisible. Requiere los 390 minutos, OHLCV válido
  y un par único `publisher_id/instrument_id`. Si difiere del contrato actual,
  la sesión se omite. El control de integridad y rollover de una sesión completa
  es un filtro retrospectivo de la muestra. Los niveles, señales y fills no usan
  precios futuros. Las cifras describen la muestra retenida y el filtro de
  integridad no debe interpretarse como una regla operable en tiempo real.

## Señal y ejecución

Cada setup se inicia en la transición al superar VAH + 0,50 o caer a VAL − 0,50.
La máquina conserva una sola dirección activa, extremo, ruptura, número de
barras y deadline. Se confirma con cierre a una distancia de 0,25 puntos
hacia el interior, desde la barra de ruptura hasta su tercera sucesora.
Una barra que rompe ambos límites cancela el episodio y registra ambigüedad.
Un bloque incompleto cancela el setup y exige observar una nueva transición.

La señal se conoce al final del bloque de cinco minutos. El fill modelado
utiliza el OPEN del minuto que empieza en ese límite, entre 09:35 y 11:30
NY inclusive. Si falta ese minuto se cancela la entrada. Tras aceptar una
entrada, se bloquean las restantes. El stop queda a 0,50 puntos del extremo
del setup. El riesgo tras slippage debe estar entre 4 y 16 puntos inclusive.
El objetivo de 1,5 R se redondea hacia fuera al tick, al alza en long y a la
baja en short. El capital inicial simulado es 100.000 USD.

En cada minuto se procesa la barra anterior cerrada y, a continuación, la
apertura elegible y las protecciones del minuto nuevo. El stop prevalece si
ambos extremos resultan alcanzables. Un gap adverso usa la apertura más
slippage. El objetivo limitado se aproxima como un fill por toque al precio
límite, sin reconstruir cola ni mejorar el precio. La salida por horario
se ejecuta al OPEN de las 12:00 antes de considerar sus extremos. Un hueco
con posición abierta provoca salida al primer OPEN posterior observado de la
misma sesión. Si ese precio falta, se detiene la corrida. Nunca se transporta
una posición a otra fecha. [Especificación de MES](https://www.cmegroup.com/markets/equities/sp/micro-e-mini-sandp-500.contractSpecs.html)

Los escenarios aplican 0, 1 o 2 ticks adversos en las ejecuciones de mercado
y stop. El objetivo limitado conserva su precio. Comisiones y tasas se
configuran por lado y contrato. El bruto usa precios efectivos, el neto
resta comisiones y tasas, y el slippage modelado se informa por separado.
`R` es el neto dividido por el riesgo inicial efectivo en USD.

## Ejecución y revisión

Desde PowerShell, en la raíz del repositorio:

```powershell
$env:MES_PARQUET_DIR = 'C:\DATA\DATOS\MARKET\DATABENTO\MES\parquet\GLBX-20261118-KMQ4R7MY9M-v2'
# Instalar en otro equipo si falta el extra.
conda run -n quant-trading python -s -m pip install -e ".[mes-data,fvab]"
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.run_mes_fvab --start 2024-10-07 --end 2024-10-12 --commission 0.75 --fee 0 --output artifacts/mes_fvab
```

Para desarrollo, usa `--start 2019-05-06 --end 2024-01-01 --phase development`.
Para validación, usa `--start 2024-01-01 --end 2026-01-01 --phase validation`.
El año 2026 permanece reservado. El periodo de validación incluye la semana
ya revisada técnicamente y no representa una muestra completamente intacta.
La tarifa de 0,75 USD por contrato y lado es ilustrativa, con tasas adicionales
de cero en estas ejecuciones.

Cada escenario publica los cinco archivos habituales y `profile_levels.csv`,
`quality_report.json`, `run_manifest.json` y `research_report.md`. El manifiesto
verifica SHA-256 del contenido. El informe de calidad desglosa sesiones,
contratos, perfiles inválidos, huecos, setups y rechazos. Con muestra suficiente
se estima un intervalo exploratorio de expectativa mediante bloques circulares
de cuatro semanas, 2.000 remuestras y semilla fija. El método conserva
dependencia local y puede omitir dependencias de mayor duración o cambios de
régimen. Las métricas sin denominador se exportan como `null` con su motivo.

Abre el [dashboard](research_dashboard.md) habitual, selecciona
`MES-FVAB-001` y el run que quieras consultar. **Velas** muestra POC, VAH y VAL
previos junto con señal, fills, stop y objetivo. Los CSV de perfiles y el
informe de calidad quedan accesibles en el directorio de cada run.
