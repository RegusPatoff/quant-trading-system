# Experimento local MES ORB

`quant_trading.research.mes_orb` valida datos, detecta rupturas, aplica límites
y simula fills para una hipótesis fija. `quant_trading.research.run_mes_orb`
reutiliza el [lector Parquet](databento_mes.md), calcula métricas y publica los
resultados. El [algoritmo LEAN del repositorio](../strategies/mes_orb/README.md)
declara v0.1.3. Atribuir esa versión a una corrida de Cloud requiere los
registros o el código desplegado de dicha corrida.

## Ejecución

Desde PowerShell en la raíz del repositorio, con el extra `mes-data` disponible
en el entorno `quant-trading`:

```powershell
$env:MES_PARQUET_DIR = 'C:\DATA\DATOS\MARKET\DATABENTO\MES\parquet\GLBX-20261118-KMQ4R7MY9M-v2'
conda run --no-capture-output -n quant-trading python -m quant_trading.research.run_mes_orb --start 2024-10-07 --end 2024-10-12 --output artifacts/mes_orb --commission 0.75
```

Fechas civiles de Nueva York con final excluido. `--dataset` permite
seleccionar otro snapshot. La comisión de 0,75 USD es un supuesto ilustrativo
por contrato y lado. `--slippage-ticks` y `--contracts` tienen valor inicial
de uno. CME especifica 5 USD por punto y 0,25 puntos por tick.  
[Especificación MES de CME](https://www.cmegroup.com/markets/equities/sp/micro-e-mini-sandp-500.contractSpecs.html)

## Datos y ejecución

- Se exige un único par `publisher_id` e `instrument_id` en todo el intervalo.
  Cualquier marca de rollover bloquea la corrida. El ticker negociable se
  exporta si está disponible. Para conciliar con LEAN hace falta el mapeo fechado
  de los IDs al ticker y vencimiento. Los precios se usan sin ajuste.
- Se requiere OHLCV válido y timestamps únicos de minuto en UTC. Un rango
  incompleto impide señales en esa sesión. Las ventanas de cinco minutos
  incompletas y las candidatas que carecen de minuto de entrada se omiten.
  Si falta un minuto con posición abierta o falta una salida ejecutable, la
  corrida se detiene. Los huecos se registran y quedan sin rellenar.
- Rango `[09:30, 09:45)` NY. Tras el rango, un cierre de cinco minutos fuera
  de sus extremos genera una candidata hasta las 11:30 en exclusiva. La primera
  candidata elegible abre la única posición de la sesión. Las demás candidatas
  quedan disponibles para diagnóstico. Se usan límites de riesgo de precio de
  150 USD por operación y un presupuesto diario de 200 USD. Se comprueba tanto
  el riesgo al precio de la señal como al precio de entrada modelado.
- La decisión se conoce al cierre de la barra de cinco minutos. Para el fill
  se usa la apertura de la siguiente barra de un minuto más slippage adverso.
  Ambos timestamps coinciden en el límite entre barras. El cierre de la señal
  y el precio de ejecución se guardan por separado.
- El stop se coloca al otro extremo del rango. Un gap adverso usa la apertura
  y un toque intraminuto usa el nivel del stop, ambos con slippage. Los toques
  intraminuto se fechan al cierre, cuando se confirma el extremo de OHLC.
  Si el stop y el cierre que confirma el objetivo coinciden, se da prioridad
  al stop.
- El objetivo se fija a 1,5 R desde el fill y se redondea hacia fuera al tick.
  Un cierre de minuto que lo alcanza solicita salida a la siguiente apertura.
  El límite diario se revisa al cierre de minuto y la salida se ejecuta a la
  siguiente apertura. La salida programada usa la apertura de las 15:55 NY.
- LEAN decide fills a partir de su motor y sus datos. El experimento local
  aproxima fills completos con OHLC y costes fijos. Quedan fuera los spreads,
  la profundidad, las órdenes parciales, el margen, el filtro de vencimiento
  cercano y un calendario de sesiones reducidas.

## Resultados y visualización

La corrida genera `config.json`, `signals.csv`, `trades.csv`, `equity.csv`
y `metrics.json`. El ID deriva de parámetros, huellas de código y datos, Git
y versiones. `artifacts/` está excluido de Git.

Ganadoras, perdedoras, promedios, expectativa y profit factor se calculan con
P&L neto por operación. El bruto incorpora slippage y el neto resta comisión.
El slippage informativo ya está incluido en el fill. El drawdown se mide
desde máximos de la equity al cierre de minuto, con valoración de la posición
abierta y comisión de entrada. Los cocientes sin denominador se exportan
como `null`. La exposición suma duraciones aproximadas. Sharpe y PSR quedan
fuera de esta prueba.

Un futuro visor de velas puede leer el intervalo del Parquet y unir en UTC los
eventos exportados. En el gráfico puede mostrar hora de Nueva York y marcadores
distintos para decisiones, fills y salidas, junto con niveles de rango, stop y
objetivo.
