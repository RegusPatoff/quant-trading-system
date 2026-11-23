# MES-FVAB-001-C · salida por invalidación

Variante exploratoria, hija de MES-FVAB-001 v1.0.0. Conserva la simulación de
entradas, perfiles, contratos, stop, objetivo, costes y calendario. Los
controles son los runs auditados y archivados antes de definir la variante.

## Regla congelada

Con posición abierta, se solicita salida si una barra completa de cinco
minutos cierra estrictamente sobre el VAH en SHORT o bajo el VAL en LONG.
La igualdad y las barras incompletas carecen de efecto. El cierre de la
barra marca la disponibilidad y la solicitud de la orden. El fill de
mercado se modela en la apertura elegible de un minuto, con slippage adverso.
Una apertura y el cierre del bloque anterior pueden compartir timestamp.
El precio de la orden es la apertura, con independencia del cierre usado
para observar la invalidación.

Los fills originales ocurridos antes de la confirmación tienen prioridad.
Una vez confirmada, se mantienen las protecciones. Si al primer OPEN
elegible se cruza un stop o un objetivo, se da prioridad a esa protección.
Cuando la orden llega a las 12:00 NY o después, prevalece el cierre horario.
Si falta el minuto esperado, se conserva la intención hasta el primer OPEN
disponible de esa sesión. Se conserva la política original para
ambigüedades intrabar durante la vigencia de las protecciones. Tras un fill
de salida se liquida la posición una sola vez y la sesión queda sin reentrada.

## Diseño emparejado

Se comprueban el manifiesto de control, huellas, sesiones completas y
exclusiones, todas las señales y las entradas, tamaños, stops, objetivos y
comisiones. Las sesiones elegibles sin operación aportan cero. El estimando
principal es la media de `PnL_C − PnL_control` en USD por sesión elegible.
Cada escenario conserva el mismo histórico y se informa por separado.
Los escenarios de costes comparten observaciones.

El intervalo exploratorio del 95 % usa 5.000 remuestras con bloques
circulares de cuatro semanas de calendario y semilla 1. Suma el delta y
el número de sesiones de los bloques juntos, y divide en cada remuestra.
La serie incluye semanas sin trade y las dos estrategias permanecen
emparejadas. La dependencia más allá del bloque y los cambios de régimen
siguen siendo posibles.

El 5 de enero de 2024 y los agregados de 2024–2025 intervinieron en la
formulación de la hipótesis. Desarrollo y diagnóstico son exploratorios.
El comando ofrece tres periodos fijos hasta 2025. El año 2026 permanece
reservado.

## Resultados observados

Los netos incluyen 0,75 USD por contrato y lado, con cero tasas adicionales.
Los intervalos son USD por sesión elegible.

| Periodo | Ticks | Control USD | C USD | Delta USD | Delta por sesión | Intervalo 95 % |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Desarrollo | 2 | −2.178,50 | −2.484,75 | −306,25 | −0,280 | [−1,116; +0,523] |
| Desarrollo | 1 | −1.447,75 | −1.666,50 | −218,75 | −0,200 | [−1,004; +0,575] |
| Desarrollo | 0 | −607,50 | −783,75 | −176,25 | −0,161 | [−0,941; +0,589] |
| Diagnóstico 2024–2025 | 2 | −795,75 | −935,75 | −140,00 | −0,299 | [−1,376; +0,740] |
| Diagnóstico 2024–2025 | 1 | −386,00 | −452,25 | −66,25 | −0,142 | [−1,153; +0,829] |
| Diagnóstico 2024–2025 | 0 | −229,25 | −228,00 | +1,25 | +0,003 | [−1,018; +0,992] |

En desarrollo hubo 1.095 sesiones elegibles y 120 exclusiones fuera de fin
de semana. Motivos: 45 sin perfil previo, 42 festivos bursátiles, 18 sin
barras MES, nueve cierres anticipados, cinco sesiones degradadas y una
discrepancia de contrato. En diagnóstico hubo 468 sesiones elegibles y 55
exclusiones fuera de fin de semana: 21 festivos, 17 sin perfil previo, ocho
sin barras MES, seis cierres anticipados y tres sesiones degradadas. A dos
ticks entraron 309 y 153 operaciones y quedaron 786 y 315 sesiones a cero.

| Métrica a dos ticks | Desarrollo, control → C | Diagnóstico, control → C |
| --- | ---: | ---: |
| Profit factor | 0,734 → 0,657 | 0,798 → 0,735 |
| Tasa de acierto | 35,60 % → 27,83 % | 39,22 % → 30,07 % |
| Expectativa USD por operación | −7,05 → −8,04 | −5,20 → −6,12 |
| Expectativa en R | −0,198 → −0,225 | −0,110 → −0,158 |
| Duración media en minutos | 40,96 → 27,02 | 30,25 → 19,81 |
| Drawdown máximo USD | 2.573,00 → 2.554,00 | 1.004,25 → 1.090,75 |
| Comisiones USD | 463,50 → 463,50 | 229,50 → 229,50 |
| Slippage modelado USD | 1.322,50 → 1.365,00 | 635,00 → 657,50 |

C adelantó 121 y 53 salidas. Evitó 76 y 35 stops del control. También
perdió 17 y 9 objetivos y empeoró 25 y 14 operaciones originalmente
ganadoras. Estas categorías se pueden solapar. Las operaciones con salida
modificada sumaron −2.781,50 → −3.087,75 USD en desarrollo y
−1.182,00 → −1.322,00 USD en diagnóstico.

Por motivo de salida del control, los deltas de las operaciones modificadas
fueron +1.520,00 USD en stops, −1.462,50 USD en objetivos y −363,75 USD en
cierres horarios en desarrollo. En diagnóstico fueron +705,00 USD,
−657,50 USD y −187,50 USD, respectivamente.

| Año | Sesiones | Operaciones | Delta USD a dos ticks |
| --- | ---: | ---: | ---: |
| 2019, desde mayo | 144 | 27 | −73,75 |
| 2020 | 230 | 67 | −166,25 |
| 2021 | 242 | 76 | −260,00 |
| 2022 | 241 | 70 | −182,50 |
| 2023 | 238 | 69 | +376,25 |
| 2024 | 236 | 78 | +33,75 |
| 2025 | 232 | 75 | −173,75 |

Por dirección, el delta LONG / SHORT fue −50,00 / −256,25 USD en desarrollo
y −8,75 / −131,25 USD en diagnóstico. La reducción de tiempo en mercado se
repite. La mejora del drawdown no se repite a dos ticks y el rendimiento
neto empeora en ambos periodos. Con cero ticks el diagnóstico presenta un
delta de +1,25 USD, demasiado pequeño para distinguirlo del ruido de muestreo.

### Trazabilidad del 5 de enero de 2024

El short mantuvo la entrada 4.752,25 a las 10:15 NY, stop 4.760,50 y objetivo
4.739,75. La vela de 10:50–10:55 cerró en 4.757,75, por encima del VAH
4.756,25. A las 10:55 solicitó el cierre y la apertura elegible de 4.757,75
dio una recompra de 4.758,25 después de dos ticks. La igualdad entre apertura
y cierre de señal fue propia de ese minuto. El resultado fue −30,00 USD
brutos, −31,50 USD netos con 1,50 USD de comisión y +13,75 USD de delta
frente al stop original de las 11:17. El stop y el objetivo iniciales
coinciden en ambos brazos.

## Reproducir y visualizar

Desde PowerShell, en la raíz del repositorio y con el catálogo existente:

```powershell
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.run_mes_fvab_c --period integration --ticks 2
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.run_mes_fvab_c --period development --ticks 2 1 0
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.run_mes_fvab_c --period diagnostic --ticks 2 1 0
```

La ruta del Parquet procede del registro de control. Puede sustituirse con
`--dataset` si el snapshot se movió. Debe conservar la misma huella.
Los artefactos se guardan bajo `artifacts/mes_fvab_c/<run_id>`.
`paired_sessions.csv` contiene el emparejamiento con ceros y
`paired_operations.csv` el detalle con fills, costes, intenciones y
resultado de cada brazo. `comparison.json` resume diferencias por año y
dirección, y `metrics.json` conserva las métricas habituales.

En el dashboard selecciona **MES-FVAB-001-C**. En **Comparador** selecciona
la ejecución del control y la de C para el mismo periodo y coste.
**Velas** distingue la confirmación de invalidación del fill de salida.
