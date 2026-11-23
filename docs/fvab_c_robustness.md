# Robustez y reproducibilidad de FVAB-002-F1-NO-CONFIRM

La corrida de **+685,00 USD** se reprodujo con el mismo identificador y los
mismos artefactos. Su rentabilidad es frágil. El neto cae a **+197,25 USD**
con 1 tick por lado y a **−821,50 USD** con 2. La mayor ganadora aporta
**+673,50 USD** a 0 ticks y supera el límite de riesgo para entrar a 2 ticks.

## Identificación y reproducción

- **Experimento.** `MES-FVAB-002-F1-NO-CONFIRM`, variante C, motor local
  `1.0.0`. La señal se consolida al cierre del fallo de cinco minutos
  y conserva los filtros F1 originales. El modo es investigación histórica.
- **Run de +685,00 USD.** `9510e8a08ca4864347fa40e034c685246684373fd472daf61cfe3263d5a88186`.
  Registrado con ejecución el 22 de noviembre de 2026 a las 15:33:21 UTC.
- **Periodo de datos.** 1 de enero de 2024 inclusive a 1 de enero de 2026
  exclusivo, hora de Nueva York, con 468 sesiones elegibles. El calentamiento
  comienza el 18 de diciembre de 2023 y la última barra leída por el motor
  es del 31 de diciembre de 2025 a las 21:59 UTC.
- **Dataset.** Snapshot Parquet `GLBX-20261118-KMQ4R7MY9M-v2` de Databento,
  `GLBX.MDP3`, `MES.n.0` continuo, `ohlcv-1m`, precios sin ajuste. Se
  seleccionaron 715.110 barras incluyendo el calentamiento. La huella del
  informe del snapshot es
  `5badaf6655d836b07299dc8afa3c4975b5ed2fbf98bec7955e19f12764d47d32`
  y la de las barras seleccionadas
  `94eea0875574896b752f4e905fd1534e94d6329afabfd2cbb6512896ec82b905`.
- **Código.** HEAD de Git `e4fe6cbd89a05819084cad2d7b77cae8f013f2e6`
  con cambios locales. Las nueve huellas SHA-256 de los módulos registrados
  coinciden con el código usado en la repetición. El HEAD por sí solo
  identifica el commit de partida. Entorno archivado con Python 3.11.11,
  pandas 3.1.1, NumPy 2.4.6, PyArrow 26.0.1, exchange-calendars 4.13.3 y
  tzdata 2026.6.
- **Costes y límites.** Un MES, 5 USD por punto, 0,25 puntos por tick,
  0,75 USD de comisión por lado, 0 USD de tasas adicionales y riesgo
  efectivo permitido de 4 a 16 puntos, inclusive. La corrida positiva
  usa 0 ticks de slippage por lado.

| Ticks por lado | ID reproducido | Archivos coincidentes |
| --- | --- | ---: |
| 0 | `9510e8a08ca4864347fa40e034c685246684373fd472daf61cfe3263d5a88186` | 12 |
| 1 | `c001d1ca355c7f88a34a2886ffb8fe5139f39acce4d6b62a6a8fbe2e3a8632c0` | 12 |
| 2 | `7aeae73774291982c524074c2ffcd29502899ee483b418c465a080926480e0d4` | 12 |

Se recalculó cada ID a partir del JSON de configuración ordenado, se
compararon los archivos byte a byte mediante SHA-256 y se comprobó que el
capital final reproduce el P&L de las operaciones cerradas. Los tres runs
comparten reglas, datos, calendario y versiones. Cambian el coste esperado
por lado y el identificador de su control F1 correspondiente.

## Conciliación del P&L y sensibilidad

Se contrastaron las **392 operaciones** con el OPEN de entrada del contrato
correcto y con su referencia de salida. Las salidas de mercado usan el OPEN
del minuto elegible. Los stops observados se dispararon dentro del minuto,
con el nivel stop como referencia de precio. El bruto archivado incorpora
el deslizamiento de entrada y salida. El neto se obtiene al restar del
bruto comisiones y tasas. La columna de slippage cuantifica el coste ya
incorporado en los fills.

| Ticks por lado | Bruto a precios de referencia | Slippage entrada + salida | Bruto archivado | Comisiones | Neto |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | +872,50 | 0,00 + 0,00 | +872,50 | 187,50 | **+685,00** |
| 1 | +701,25 | 157,50 + 157,50 | +386,25 | 189,00 | **+197,25** |
| 2 | +95,00 | 352,50 + 352,50 | −610,00 | 211,50 | **−821,50** |

| Ticks por lado | Operaciones | Neto USD | USD/sesión | Profit factor neto | Drawdown máx. USD | Acierto | USD/operación |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 125 | +685,00 | +1,46 | 1,278 | 513,50 | 39,2 % | +5,48 |
| 1 | 126 | +197,25 | +0,42 | 1,077 | 598,75 | 37,3 % | +1,57 |
| 2 | 141 | −821,50 | −1,76 | 0,738 | 1.265,50 | 34,0 % | −5,83 |

Al subir el coste, F1 desplaza su precio de referencia estimado y puede
cambiar la aprobación del gate. El riesgo efectivo también se vuelve a
medir sobre el fill. En 2 ticks hay **99 entradas idénticas** a las de
0 ticks por minuto, dirección y contrato, **26 exclusivas de 0 ticks** y
**42 exclusivas de 2 ticks**, que pueden incluir reemplazos en la misma
sesión. A precios de referencia, las entradas comunes tuvieron el mismo
P&L agregado. La pérdida de **1.506,50 USD** frente a 0 ticks se descompone
en **−777,50 USD** por el conjunto de operaciones que cambia, **−705,00 USD**
de slippage y **−24,00 USD** de comisiones adicionales. Para 1 tick,
las cifras son −171,25, −315,00 y −1,50 USD, con 106 entradas comunes.

### El SHORT del 10 de abril de 2025

El cierre de fallo de las **09:35 NY** fue 5.373,75 y el stop previsto
5.389,25. El OPEN de entrada fue 5.373,50. El gate estructural autorizó
la señal en los tres costes. A 2 ticks, el precio candidato cae a 5.373,00
y el riesgo supera el máximo de 16 puntos. Las dos señales posteriores
de esa sesión se rechazaron por riesgo y por espacio, respectivamente.

| Ticks | Fill o precio candidato | Riesgo efectivo | Salida al mediodía NY | Neto del SHORT |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5.373,50 | 15,75 puntos | 5.238,50 | +673,50 USD |
| 1 | 5.373,25 | 16,00 puntos | 5.238,75 | +671,00 USD |
| 2 | 5.373,00 · rechazado | 16,25 puntos | — | — |

## Resultados por año, trimestre y mes

P&L neto en USD. Las sesiones y los periodos se agrupan por Nueva York.
El CSV de calendario incluye también número de operaciones, profit factor,
acierto y expectativas por grupo.

| Año o trimestre | 0 ticks | 1 tick | 2 ticks |
| --- | ---: | ---: | ---: |
| **2024** | **−217,00** | **−402,25** | **−667,50** |
| 2024 T1 | +125,00 | +101,50 | +28,50 |
| 2024 T2 | −144,25 | −207,75 | −271,75 |
| 2024 T3 | −76,25 | −126,50 | −205,50 |
| 2024 T4 | −121,50 | −169,50 | −218,75 |
| **2025** | **+902,00** | **+599,50** | **−154,00** |
| 2025 T1 | +187,50 | +182,00 | +135,75 |
| 2025 T2 | +663,25 | +431,75 | −371,50 |
| 2025 T3 | +22,25 | −32,75 | −43,50 |
| 2025 T4 | +29,00 | +18,50 | +125,25 |

| Mes | 2024 · 0 / 1 / 2 ticks | 2025 · 0 / 1 / 2 ticks |
| --- | ---: | ---: |
| Enero | −30,75 / −30,25 / −35,25 | +46,50 / +40,00 / +27,50 |
| Febrero | +37,75 / +21,25 / −39,25 | −0,25 / −15,25 / +10,00 |
| Marzo | +118,00 / +110,50 / +103,00 | +141,25 / +157,25 / +98,25 |
| Abril | −119,25 / −124,75 / −171,25 | +576,00 / +505,00 / −248,00 |
| Mayo | −32,00 / −85,00 / −97,50 | −27,00 / −136,50 / −151,50 |
| Junio | +7,00 / +2,00 / −3,00 | +114,25 / +63,25 / +28,00 |
| Julio | −73,25 / −29,50 / −64,75 | −14,00 / −50,00 / +7,00 |
| Agosto | −28,50 / −92,00 / −112,00 | +67,75 / +51,25 / +38,75 |
| Septiembre | +25,50 / −5,00 / −28,75 | −31,50 / −34,00 / −89,25 |
| Octubre | −119,50 / −104,00 / −143,00 | −148,25 / −128,50 / −231,50 |
| Noviembre | +89,00 / +35,50 / +15,50 | +43,00 / +35,50 / +226,50 |
| Diciembre | −91,00 / −101,00 / −91,25 | +134,25 / +111,50 / +130,25 |

## Concentración, dirección y distribución

| Ticks | Aporte de las 5 mayores | Aporte de las 10 mayores | Neto sin las 5 | Neto sin las 10 |
| --- | ---: | ---: | ---: | ---: |
| 0 | +1.290,00 · 41,0 % | +1.835,00 · 58,3 % | −605,00 | −1.150,00 |
| 1 | +1.277,50 · 46,0 % | +1.737,50 · 62,6 % | −1.080,25 | −1.540,25 |
| 2 | +767,50 · 33,2 % | +1.246,25 · 53,9 % | −1.589,00 | −2.067,75 |

Los porcentajes representan la proporción de la suma de ganancias netas
de las operaciones ganadoras. A 0 ticks, el SHORT del 10 de abril por sí
solo explica **el 98,3 % del neto total**. Al retirarlo, quedan +11,50 USD.
A 1 tick, al retirar la misma operación, quedan −473,75 USD. Las cuatro
siguientes a 0 ticks aportaron +158,50, +157,25, +152,25 y +148,50 USD.
Las fechas y salidas de las diez mayores por escenario se conservan en
`top_winners.csv`. Estas exclusiones son medidas de concentración ex post.

| Ticks | Lado | Operaciones | Neto USD | Profit factor | Acierto | USD/operación |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | LONG | 70 | +182,50 | 1,128 | 35,7 % | +2,61 |
| 0 | SHORT | 55 | +502,50 | 1,486 | 43,6 % | +9,14 |
| 1 | LONG | 70 | −168,75 | 0,887 | 35,7 % | −2,41 |
| 1 | SHORT | 56 | +366,00 | 1,339 | 39,3 % | +6,54 |
| 2 | LONG | 77 | −178,00 | 0,898 | 33,8 % | −2,31 |
| 2 | SHORT | 64 | −643,50 | 0,537 | 34,4 % | −10,05 |

A 0 ticks hubo 49 ganadoras y 76 perdedoras. La mediana de P&L por
operación fue **−22,75 USD** frente a una media de **+5,48 USD**. Las
ganadoras tuvieron mediana de +36,00 USD y rango de +1,00 a +673,50 USD.
Las perdedoras tuvieron mediana de −30,25 USD y rango de −70,25 a −7,75
USD. Las ganadoras duraron una mediana de **30 minutos**, frente a **8**
en las perdedoras. Para el total de operaciones, la mediana fue de
17 minutos, con percentiles 25 y 75 de 6 y 36 minutos, y rango de 1 a
145. A 1 y 2 ticks la duración mediana del total fue de 15 minutos.
Los cuantiles completos están en `distribution.csv`. La expectativa
media en R fue negativa en los tres costes (−0,022, −0,129 y −0,234).

## Comparación con FVAB original

El control original es **MES-FVAB-001**. También se incluye **MES-FVAB-002**
y el control directo **FVAB-002-F1** para distinguir el efecto frente a cada
versión. Los pares usan el mismo Parquet, rango, calendario, comisiones y
slippage configurado. Con FVAB-001, el objetivo limitado conserva su
regla histórica de ejecución a precio límite. El emparejamiento asigna
cero a las sesiones elegibles sin operación.

| Ticks | FVAB-001 · ops. / neto USD | FVAB-002 · neto USD | F1 · neto USD | C · neto USD | C − FVAB-001 · USD/sesión con IC 95 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 147 / −229,25 | −1.009,50 | −239,00 | +685,00 | +1,95 [−1,28 a +5,48] |
| 1 | 149 / −386,00 | −1.454,00 | −248,25 | +197,25 | +1,25 [−2,05 a +4,77] |
| 2 | 153 / −795,75 | −2.041,50 | −232,75 | −821,50 | −0,06 [−3,27 a +3,27] |

Los intervalos emparejados usan 5.000 remuestras circulares de bloques de
cuatro semanas de calendario y semilla 1. Los tres frente a FVAB-001
incluyen cero. A 2 ticks, C acumula un drawdown de 1.265,50 USD frente a
1.004,25 USD de FVAB-001 y pierde 25,75 USD adicionales. Frente a su control
directo F1 pierde 588,75 USD adicionales a ese coste. En C a 0 ticks, el
intervalo exploratorio de la expectativa por operación va de **−4,86 a
+18,16 USD** con el bootstrap de cuatro semanas archivado.

## Conclusión

La ejecución es **reproducible y económicamente inestable en esta muestra**.
Los costes cambian tanto el precio como las operaciones elegidas. La
rentabilidad positiva aparece en un año, depende de una ganadora excepcional
y desaparece a 2 ticks. La expectativa en R permanece negativa en los tres
escenarios. Estas señales, junto con los intervalos amplios y el uso previo
de 2024–2025 en el diseño, dejan abierta la existencia de una ventaja
estadística fuera de muestra.

## Registro y comprobaciones

Las repeticiones están en `artifacts/fvab_c_robustness/replay/C`. Los runs
históricos conservan sus IDs y rutas originales en el catálogo. Se añadió
una entrada en el diario permanente de `MES-FVAB-002-F1-NO-CONFIRM` con la
ruta `artifacts/fvab_c_robustness/analysis`. Allí se publican los CSV de
escenarios, calendario, dirección, distribución, ganadoras, conciliación de
fills y comparaciones por sesión, junto con `audit.json`.

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_fvab_diagnostics --period diagnostic --arms C --ticks 0 1 2 --output artifacts/fvab_c_robustness/replay
conda run --no-capture-output -n quant-trading python -s -B scripts/audit_fvab_c_robustness.py
conda run --no-capture-output -n quant-trading python -s -B -m pytest -q -p no:cacheprovider
```

Pasaron las **205 pruebas** del repositorio, con 28 avisos de deprecación
de pandas en pruebas existentes. Todas las verificaciones y cálculos se
hicieron con archivos locales y el periodo de simulación termina el 31 de
diciembre de 2025.
