# Diagnóstico estructural de MES-FVAB-002-F1

En 2024–2025, F1 ejecutó **71 operaciones a 0 ticks** y perdió **239,00 USD**
netos. Con 2 ticks ejecutó **66** y perdió **232,75 USD**. El filtro con más
rechazos fue el requisito de tener al menos **1R de recorrido favorable**.
La confirmación añade 5 o 10 minutos y suele deteriorar el precio potencial
de entrada. Eliminarla duplicó la frecuencia en 2024–2025 y empeoró el
resultado con 2 ticks. El objetivo fijo de 1,5R tuvo un efecto de signo
distinto entre los dos periodos.

## Datos y configuraciones

Se reutilizó el motor local de investigación de MES y el snapshot Parquet
archivado de Databento `GLBX.MDP3`, `MES.n.0`, `ohlcv-1m`. Las sesiones
de referencia y de operación requieren continuidad de contrato según
`publisher_id` e `instrument_id`. Los perfiles reparten el volumen OHLCV
uniformemente en el rango y expanden el área de valor conforme a
`ohlcv_uniform_range_v1` y `value_area_expansion_v1`. Las señales usan barras
completas de cinco minutos y la ejecución usa minutos de Nueva York.

- **Desarrollo.** 6 de mayo de 2019 a 31 de diciembre de 2023. 1.095 sesiones
  elegibles. 2019 es parcial.
- **Diagnóstico.** 1 de enero de 2024 a 31 de diciembre de 2025. 468 sesiones
  elegibles. Los resultados y operaciones de ese periodo ya habían influido
  en F1. Ambas ventanas son exploratorias. El periodo reservado de 2026
  queda excluido.
- **Costes.** Un MES, tick de 0,25 puntos a 1,25 USD, 0,75 USD de comisión por
  lado y 0 USD de tasas adicionales en el modelo archivado. Se probaron 0,
  1 y 2 ticks adversos por ejecución de mercado o stop. El *limit fill* de
  D respeta el precio objetivo y aplica slippage a la entrada.

| Brazo | Definición |
| --- | --- |
| A | FVAB-002-F1 archivado. Gate por POC y espacio, confirmación direccional y salida por rechazo. |
| B | FVAB-002 archivado. Mismas reglas que A salvo ausencia del gate. |
| C | F1 autoriza al cierre del fallo. El stop queda en el extremo conocido entonces más 0,50 puntos por el lado adverso. Se conservan gate, entradas en el primer OPEN elegible y salidas de A. El snapshot y el precio de decisión pasan al instante del fallo. |
| D | Mismas señales, fills y stops que A. Retira la salida por rebote o rechazo y activa el objetivo fijo original de 1,5R con su redondeo a tick. Conserva el stop, la prioridad de protección y el cierre horario. |

Las comparaciones verifican huella de los datos seleccionados, supuestos,
reglas comunes, calendario y cobertura por sesión. El emparejamiento incluye
cero P&L en las sesiones elegibles sin operación. El IC percentil del 95 %
se obtiene con 5.000 remuestras conjuntas de bloques de cuatro semanas de
calendario, circulares y semilla 1. Se divide el total de cada muestra por sus
sesiones elegibles. Los escenarios de coste comparten datos y los intervalos
son descriptivos, sin corrección por comparaciones múltiples.

## Embudo de entradas

| Periodo y coste | Sesiones | Rupturas | Fallos | Confirmaciones | Entradas |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2019–2023 · 2 ticks | 1.095 | 3.523 | 1.900 · 53,9 % | 1.059 · 55,7 % | 156 · 14,7 % |
| 2024–2025 · 2 ticks | 468 | 1.529 | 864 · 56,5 % | 463 · 53,6 % | 66 · 14,3 % |
| 2024–2025 · 0 ticks | 468 | 1.513 | 853 · 56,4 % | 457 · 53,6 % | 71 · 15,5 % |

Los porcentajes toman como denominador la etapa de señales anterior. Puede
haber varias rupturas por sesión y una sola entrada como máximo. Para
2024–2025 a 0 ticks hubo 3,23 rupturas por sesión y se operó en el 15,2 %
de las sesiones elegibles. El motor dio prioridad a PREVIOUS cuando ambos
orígenes produjeron el mismo sentido en la misma barra. Las filas se
atribuyen al snapshot que originó el setup.

| Año · dirección · origen, 0 ticks | Rupturas | Fallos | Confirmaciones | Entradas |
| --- | ---: | ---: | ---: | ---: |
| 2024 · LONG · CURRENT | 208 | 140 | 76 | 9 |
| 2024 · LONG · PREVIOUS | 130 | 61 | 32 | 9 |
| 2024 · SHORT · CURRENT | 224 | 136 | 62 | 12 |
| 2024 · SHORT · PREVIOUS | 174 | 73 | 42 | 12 |
| 2025 · LONG · CURRENT | 230 | 155 | 90 | 8 |
| 2025 · LONG · PREVIOUS | 131 | 62 | 38 | 5 |
| 2025 · SHORT · CURRENT | 235 | 142 | 74 | 10 |
| 2025 · SHORT · PREVIOUS | 181 | 84 | 43 | 6 |

| Rechazo de señal en 2024–2025 | Principal, 0 ticks | Cualquier causa, 0 ticks | Principal, 2 ticks | Cualquier causa, 2 ticks |
| --- | ---: | ---: | ---: | ---: |
| Espacio inferior a 1R | 302 | 333 | 319 | 347 |
| POC a menos de 2 ticks | 38 | 38 | 31 | 31 |
| Sin nivel favorable verificable | 29 | 29 | 32 | 32 |
| Riesgo efectivo inferior a 4 puntos | 6 | 6 | 5 | 5 |
| Riesgo efectivo superior a 16 puntos | 11 | 11 | 10 | 10 |

A 0 ticks, el gate rechazó 369 de 457 señales y 17 más se rechazaron por
riesgo efectivo. En 31 coincidieron espacio y POC. El motor solo evalúa el
riesgo con el OPEN para señales que pasan el gate. La causa principal sigue
la prioridad del motor y las causas secundarias reflejan comprobaciones
ejecutadas.

Además, 603 setups agotaron el plazo para confirmar fallo, 353 agotaron
la confirmación direccional y 100 se cancelaron por horario. Hubo 33 barras
con rupturas contrapuestas que no abrieron setup. De 731 fechas, se excluyeron
208 días de fin de semana, 21 festivos de contado, 17 sin perfil previo válido,
8 sin barras MES, 6 de sesión corta y 3 por degradación del proveedor. En
desarrollo hubo además una exclusión explícita por discordancia del contrato
con el de referencia. La vista de embudo conserva los desgloses de cada coste.

## Entrar tras el fallo o esperar la confirmación

La reconstrucción usa el primer OPEN del mismo contrato que el motor habría
podido emplear tras cada cierre, con el slippage del escenario. Calcula
riesgo, distancias a ambos POC y al primer obstáculo favorable usando los
perfiles disponibles en ese instante. El movimiento entre señales usa las
barras completas anteriores al segundo OPEN. Esta geometría describe el
precio potencial de ejecución. La decisión F1 original usa el cierre de
la señal más slippage, antes del OPEN. Las observaciones sin confirmación
se conservan con sus campos posteriores vacíos.

| Medida a 2 ticks | 2019–2023 | 2024–2025 |
| --- | ---: | ---: |
| Fallos / parejas con dos OPEN observables | 1.900 / 1.059 | 864 / 463 |
| Pares con 5 min / 10 min de espera | 809 / 250 | 367 / 96 |
| Segundo precio peor para la dirección | 1.044 · 98,6 % | 457 · 98,7 % |
| Empeoramiento mediano de entrada | 9 ticks | 11 ticks |
| Aumento mediano de riesgo | 10 ticks | 12 ticks |
| Excursión favorable mediana durante la espera | 14 ticks | 17 ticks |
| Geo. inferior a 1R al fallo / a la confirmación | 759 / 760 | 318 / 341 |
| Pasó de al menos 1R a menos de 1R, entre pares con ambos ratios | 182 / 978 | 84 / 430 |
| POC a menos de 2 ticks al fallo / a la confirmación | 121 / 107 | 46 / 32 |

El empeoramiento de precio es esperado al condicionar la muestra a un cierre
que debe avanzar en la dirección de la entrada. En diagnóstico, 84 parejas
cruzaron por debajo de 1R, mientras que la proximidad al POC disminuyó en
conjunto. C prueba el efecto económico operativo, incluida la entrada en
setups que habrían caducado esperando la segunda confirmación.

## Efecto de F1

En 2024–2025 a 0 ticks, B ejecutó 238 entradas. F1 descartó 179 de esas
operaciones (75,2 %), conservó 59 y añadió 12 reemplazos posteriores en
sesiones que quedaron disponibles. Las descartadas incluyeron 62 ganadoras,
con 2.197,00 USD netos no capturados, y 117 perdedoras, con 3.035,50 USD de
pérdidas netas evitadas. Los reemplazos aportaron −68,00 USD. El saldo
emparejado fue +770,50 USD a favor de F1.

A 2 ticks, F1 descartó 472 de 602 entradas del control en desarrollo
(78,4 %) y 189 de 241 en diagnóstico (78,4 %). Las pérdidas evitadas
fueron 8.167,25 y 3.938,75 USD. Se descartaron 168 y 59 ganadoras, por
5.800,50 y 2.102,75 USD netos. Hubo 26 y 14 reemplazos con −406,50 y
−27,25 USD netos. En diagnóstico descendió la pérdida tanto en LONG
(−1.138,00 a −177,75 USD) como en SHORT (−903,50 a −55,00 USD). Las
comparaciones anuales se leen abajo. El CSV `discarded_baseline_trades.csv`
de cada A contiene el resultado simulado y los costes de cada descarte.

| Espacio al autorizar a 2 ticks | 2019–2023, n / USD netos medios | 2024–2025, n / USD netos medios |
| --- | ---: | ---: |
| De 1,0 a menos de 1,5R | 71 / −1,54 | 28 / −20,70 |
| De 1,5 a menos de 2,0R | 29 / −16,54 | 8 / +31,16 |
| 2,0 R o más | 56 / −17,66 | 30 / +3,25 |

La correlación de rangos de Spearman entre espacio y P&L cambió de −0,139
a +0,167. El grupo intermedio en diagnóstico solo tiene ocho operaciones.
Estos cortes describen la muestra y quedan fuera de las reglas.

## Sensibilidad y comparación emparejada

Cada celda de A–D muestra **operaciones / USD netos / USD por sesión**.
El delta se define como brazo menos A.

| Periodo | Ticks | A | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: |
| Desarrollo | 0 | 138 / −868,25 / −0,79 | 588 / −367,00 / −0,34 | 223 / +308,00 / +0,28 | 138 / −533,25 / −0,49 |
| Desarrollo | 1 | 145 / −923,75 / −0,84 | 600 / −1.573,75 / −1,44 | 239 / −1.076,00 / −0,98 | 145 / −455,00 / −0,42 |
| Desarrollo | 2 | 156 / −1.577,75 / −1,44 | 602 / −3.538,00 / −3,23 | 259 / −1.564,75 / −1,43 | 156 / −1.117,75 / −1,02 |
| Diagnóstico | 0 | 71 / −239,00 / −0,51 | 238 / −1.009,50 / −2,16 | 125 / +685,00 / +1,46 | 71 / −495,25 / −1,06 |
| Diagnóstico | 1 | 73 / −248,25 / −0,53 | 241 / −1.454,00 / −3,11 | 126 / +197,25 / +0,42 | 73 / −485,75 / −1,04 |
| Diagnóstico | 2 | 66 / −232,75 / −0,50 | 241 / −2.041,50 / −4,36 | 141 / −821,50 / −1,76 | 66 / −285,25 / −0,61 |

| Periodo | Ticks | B − A · USD/sesión [IC 95 %] | C − A · USD/sesión [IC 95 %] | D − A · USD/sesión [IC 95 %] |
| --- | ---: | ---: | ---: | ---: |
| Desarrollo | 0 | +0,46 [−1,41 a +2,59] | +1,07 [−0,46 a +2,77] | +0,31 [−0,19 a +0,78] |
| Desarrollo | 1 | −0,59 [−2,47 a +1,55] | −0,14 [−1,45 a +1,18] | +0,43 [−0,08 a +0,94] |
| Desarrollo | 2 | −1,79 [−3,70 a +0,30] | +0,01 [−1,47 a +1,45] | +0,42 [−0,08 a +0,92] |
| Diagnóstico | 0 | −1,65 [−3,92 a +0,59] | +1,97 [−1,00 a +5,37] | −0,55 [−1,58 a +0,41] |
| Diagnóstico | 1 | −2,58 [−4,91 a −0,28] | +0,95 [−1,62 a +4,11] | −0,51 [−1,53 a +0,45] |
| Diagnóstico | 2 | −3,86 [−6,28 a −1,41] | −1,26 [−3,03 a +0,45] | −0,11 [−1,13 a +0,91] |

C aumenta sistemáticamente las entradas. A 2 ticks, añadió 103 en
desarrollo y 75 en diagnóstico, con deltas de +13,00 y −588,75 USD. A
0 ticks el P&L fue positivo en ambos periodos, con expectativa media
en R negativa en ambos (−0,069 y −0,022).
D conservó exactamente las entradas de A y mejoró el P&L en los tres
costes de desarrollo. En 2024–2025, empeoró en los tres. A 2 ticks cerró
33 de 156 por objetivo en desarrollo y 21 de 66 en diagnóstico. Cada IC
de C y D incluye cero.

### Métricas adicionales a 2 ticks

| Periodo · brazo | Frecuencia | Acierto | Profit factor | USD por trade | Media en R | Drawdown máx. USD | Comisiones / slippage USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Desarrollo · A | 14,2 % | 33,3 % | 0,593 | −10,11 | −0,302 | 1.711,25 | 234,00 / 780,00 |
| Desarrollo · B | 55,0 % | 35,5 % | 0,687 | −5,88 | −0,169 | 3.662,25 | 903,00 / 3.010,00 |
| Desarrollo · C | 23,7 % | 31,3 % | 0,741 | −6,04 | −0,245 | 1.749,25 | 388,50 / 1.295,00 |
| Desarrollo · D | 14,2 % | 35,3 % | 0,707 | −7,17 | −0,230 | 1.256,25 | 234,00 / 697,50 |
| Diagnóstico · A | 14,1 % | 39,4 % | 0,873 | −3,53 | −0,094 | 650,50 | 99,00 / 330,00 |
| Diagnóstico · B | 51,5 % | 32,8 % | 0,626 | −8,47 | −0,186 | 2.153,75 | 361,50 / 1.205,00 |
| Diagnóstico · C | 30,1 % | 34,0 % | 0,738 | −5,83 | −0,234 | 1.265,50 | 211,50 / 705,00 |
| Diagnóstico · D | 14,1 % | 43,9 % | 0,835 | −4,32 | −0,055 | 781,50 | 99,00 / 277,50 |

### Año y dirección a 2 ticks

Cada celda indica **operaciones / USD netos**. La vista de diagnóstico muestra
este mismo desglose en los tres costes.

| Año · dirección | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| 2019 parcial · LONG | 6 / −17,75 | 40 / −207,50 | 4 / +4,00 | 6 / −19,00 |
| 2019 parcial · SHORT | 6 / +22,25 | 32 / −199,25 | 10 / −133,75 | 6 / +46,00 |
| 2020 · LONG | 8 / −217,00 | 64 / +171,50 | 19 / +240,25 | 8 / −217,00 |
| 2020 · SHORT | 23 / −587,00 | 60 / −100,00 | 32 / −410,50 | 23 / −552,00 |
| 2021 · LONG | 6 / −125,25 | 64 / −521,00 | 14 / −87,25 | 6 / −111,50 |
| 2021 · SHORT | 26 / −41,50 | 76 / −442,75 | 29 / −317,25 | 26 / +183,50 |
| 2022 · LONG | 20 / −168,75 | 59 / +142,75 | 47 / +294,50 | 20 / −237,50 |
| 2022 · SHORT | 15 / −293,75 | 64 / −517,25 | 43 / −604,50 | 15 / −87,50 |
| 2023 · LONG | 20 / +66,25 | 77 / −1.143,00 | 34 / −228,50 | 20 / +133,75 |
| 2023 · SHORT | 26 / −215,25 | 66 / −721,50 | 27 / −321,75 | 26 / −256,50 |
| 2024 · LONG | 16 / −27,75 | 66 / −582,75 | 35 / −371,25 | 16 / −182,75 |
| 2024 · SHORT | 22 / −4,25 | 64 / −251,00 | 35 / −296,25 | 22 / +42,00 |
| 2025 · LONG | 10 / −150,00 | 56 / −555,25 | 42 / +193,25 | 10 / −143,75 |
| 2025 · SHORT | 18 / −50,75 | 55 / −652,50 | 29 / −347,25 | 18 / −0,75 |

## Excursiones y salidas de A

| Medida a 2 ticks | Desarrollo | Diagnóstico |
| --- | ---: | ---: |
| MFE / MAE medianas en R | 0,617 / 0,965 | 0,748 / 1,000 |
| Suma de máximos latentes brutos · USD | 5.695,00 | 3.366,25 |
| P&L bruto realizado · USD | −1.343,75 | −133,75 |
| Beneficio devuelto bruto · mediana / suma USD | 41,25 / 7.038,75 | 46,88 / 3.500,00 |
| Operaciones con toque favorable observable | 32 de 156 | 17 de 66 |
| Minutos medianos hasta observar toque / del toque a la salida | 17 / 8 | 27 / 14 |
| Perdedoras tras observar ≥0,5R / ≥1R / ≥1,5R | 34 / 14 / 2 | 13 / 7 / 2 |
| Stops · n / USD netos | 77 / −3.366,75 | 35 / −1.700,00 |
| Rebote o rechazo · n / USD netos | 31 / +1.348,50 | 14 / +925,25 |
| Cierre horario · n / USD netos | 48 / +440,50 | 17 / +542,00 |

En las 71 operaciones a 0 ticks, MFE y MAE medianas fueron 0,762R y 1,000R.
El devuelto bruto mediano fue 45,00 USD. Veinte perdedoras llegaron a 0,5R,
siete a 1R y una a 1,5R. La mayor parte de la devolución total a 2 ticks
correspondió a operaciones cerradas por stop. El P&L positivo de las
salidas por rechazo describe el subconjunto que alcanzó y rechazó un nivel.
D permite contrastar qué cambia al sustituir esa salida.

El beneficio devuelto es el máximo latente observable menos el P&L bruto
realizado, con mínimo cero. Puede incluir deterioro por debajo de la
entrada. La cifra suma máximos de distintos instantes. El motor conserva
solo apertura y precio de disparo cuando el orden de los extremos de la
barra terminal es ambiguo. Para cada nivel favorable se publica el primer
minuto observable de contacto y el cierre de la barra que lo confirma, o
la apertura cuando coincide exactamente con el cierre simulado de la
posición. Los extremos posteriores a la salida quedan excluidos. Un stop
y un objetivo en la misma barra dan prioridad al stop en el motor.

## Próxima hipótesis

Priorizar un **estudio de eventos del patrón de fallo**, antes de encadenar
otra variante de entrada o salida. Definir de antemano el evento al cierre
del fallo, medir MFE y MAE simétricas del mismo contrato en una ventana fija,
y contrastar con minutos de control de la misma hora y volatilidad previa.
Usar sesiones emparejadas, slippage de 2 ticks como escenario principal y
los dos periodos exploratorios por separado. La pregunta es si el fallo
produce movimiento favorable superior al adverso y al control antes de
introducir la salida. Esa prueba responde de forma más directa a la ventaja
del patrón. Aquí, el deterioro de precio durante la confirmación se repite,
pero C empeora a 2 ticks en diagnóstico y D también pierde a esos costes.
Las muestras pequeñas, la aproximación OHLCV y la dependencia del coste
limitan lo que puede atribuirse a los componentes actuales.

## Registro y reproducción

C y D se registraron como hijos de F1 en el catálogo local
`artifacts/research.sqlite3`. Cada uno tiene seis ejecuciones históricas y
una prueba de integración entre el 7 y el 11 de octubre de 2024 a 2 ticks.
El catálogo conserva los resultados y las configuraciones originales de A
y B. Los IDs completos y las huellas están en los manifiestos.

| Periodo · ticks | A | B | C | D |
| --- | --- | --- | --- | --- |
| Desarrollo · 0 | `9ec2b37b` | `1d11299e` | `ae039a7e` | `0cb88c3b` |
| Desarrollo · 1 | `434e14b4` | `c657f27b` | `202b540a` | `3c531ce7` |
| Desarrollo · 2 | `67bfe05b` | `49b5b839` | `d56cae95` | `a282aa4e` |
| Diagnóstico · 0 | `b1b413fc` | `f6370b95` | `9510e8a0` | `0c125555` |
| Diagnóstico · 1 | `206b4bc8` | `55da05a6` | `c001d1ca` | `31bfe45e` |
| Diagnóstico · 2 | `d1f00142` | `21f5ec11` | `7aeae737` | `14f1d904` |

Desde PowerShell, con el snapshot y catálogo accesibles:

```powershell
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_fvab_diagnostics --period integration --ticks 2
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_fvab_diagnostics --period development
conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_fvab_diagnostics --period diagnostic
```

Consulta **Diagnóstico F1** en el [dashboard](research_dashboard.md) para
explorar por periodo, coste, año, dirección y origen. El diagnóstico A/B
queda bajo `artifacts/fvab_diagnostics/<run A>`, con el embudo, los tiempos de
confirmación, las excursiones, el calendario y el delta por sesión. La
carpeta `observations` contiene caducidades y toques minuto a minuto. Los
runs nuevos están en los subdirectorios `C` y `D`, con un
`paired_sessions.csv` y `comparison.json` por ensayo.

## Verificación

`conda run --no-capture-output -n quant-trading python -s -B -m pytest -q -p no:cacheprovider`
completó **205 pruebas**, con 28 avisos de deprecación de pandas en pruebas
existentes. Se verificaron con Streamlit AppTest el orden, la selección y
el resaltado del explorador y las cuatro pestañas del diagnóstico con el
catálogo real. La verificación de manifiestos cubrió los siete pares A/B y
las catorce corridas C/D, incluidas las dos de integración.
