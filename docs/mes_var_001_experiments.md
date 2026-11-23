# MES-VAR-001 · Tres experimentos sobre confirmación, costes y falta de continuación

Cada experimento conserva el stop estructural y el trailing de MES-VAR-001.
Se ejecuta por separado contra los controles archivados de la misma ventana
y coste. Los tres umbrales se fijaron antes de lanzar las corridas.

| Variante | Cambio aislado |
| --- | --- |
| A · `MES-VAR-001-FIRST-CONFIRM` | La primera vela posterior debe confirmar. Si falla, el setup caduca y la búsqueda continúa con un nuevo rechazo. |
| B · `MES-VAR-001-COST-RISK` | La suma estimada de comisiones, tasas y slippage de ida y vuelta debe ser como máximo el 25 % del riesgo inicial estimado en USD. El riesgo de 1 a 6 puntos continúa aplicándose antes del filtro adicional. A 2 ticks y 0,75 USD de comisión por lado, el umbral implica al menos 5,25 puntos de riesgo estimado. |
| C · `MES-VAR-001-NO-CONTINUATION` | Tras cinco velas completas desde el fill, solicita salida si el movimiento favorable observado sigue por debajo de 0,25R efectivo. Sale al siguiente OPEN con slippage. Una invalidación ya solicitada conserva prioridad. La protección sigue activa y un gap a través del stop se ejecuta según el stop vigente. |

Los datos, los costes y el calendario de cada run se comprueban contra su
control. Se comparan **1.138 sesiones de 2019–2023** y **485 de 2024–2025**,
incluidas las sesiones con P&L cero. La primera ventana empieza el 6 de
mayo de 2019. El corte final es el 1 de enero de 2026 exclusivo, hora
de Nueva York. Ambas ventanas ya se usaron para formular hipótesis.

La métrica principal es el **P&L neto por sesión elegible a 2 ticks por
lado**. Los resultados a 0 y 1 tick evalúan sensibilidad al coste. Se
estiman intervalos percentiles al 95 % con 5.000 remuestras circulares
emparejadas de bloques de cuatro semanas, semilla 1. Los experimentos
comparten datos y los intervalos son descriptivos.

## Resultados

Cada celda muestra **operaciones / P&L neto en USD**. Los prefijos
identifican el run en el catálogo.

| Periodo | Ticks | Control | A · primera vela | B · coste/riesgo | C · continuación |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2019–2023 | 0 | 581 / −252,75 | 477 / −214,25 · `03b6184f` | 581 / −252,75 · `62c1a446` | 581 / −165,25 · `0951f708` |
| 2019–2023 | 1 | 555 / −1.417,50 | 457 / −1.091,75 · `48476b91` | 474 / −1.023,50 · `5f09c212` | 555 / −1.242,50 · `50e74c8b` |
| 2019–2023 | 2 | 528 / −2.884,50 | 435 / −2.423,75 · `c9dcd7ca` | 157 / −343,00 · `51997883` | 528 / −2.662,00 · `3c452e94` |
| 2024–2025 | 0 | 211 / −297,75 | 166 / −524,00 · `fb19088d` | 211 / −297,75 · `52d80669` | 211 / −222,75 · `d71e4503` |
| 2024–2025 | 1 | 198 / −694,50 | 155 / −826,25 · `35729026` | 188 / −658,25 · `33ab4074` | 198 / −638,25 · `26668a29` |
| 2024–2025 | 2 | 190 / −1.021,25 | 147 / −1.004,25 · `5ab92b15` | 83 / −358,25 · `e4172cd6` | 190 / −920,00 · `26b248d5` |

### Escenario principal a 2 ticks por lado

| Periodo | Variante | P&L USD/sesión | Mejora total USD | Delta USD/sesión [IC 95 %] | Profit factor | Drawdown máx. USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2019–2023 | Control | −2,535 | — | — | 0,562 | 2.953,75 |
| 2019–2023 | A | −2,130 | +460,75 | +0,405 [−0,230 a +1,039] | 0,553 | 2.435,50 |
| 2019–2023 | B | −0,301 | +2.541,50 | +2,233 [+1,587 a +2,874] | 0,838 | 556,50 |
| 2019–2023 | C | −2,339 | +222,50 | +0,196 [−0,097 a +0,486] | 0,550 | 2.719,00 |
| 2024–2025 | Control | −2,106 | — | — | 0,594 | 1.145,50 |
| 2024–2025 | A | −2,071 | +17,00 | +0,035 [−0,932 a +1,012] | 0,510 | 1.111,75 |
| 2024–2025 | B | −0,739 | +663,00 | +1,367 [+0,296 a +2,455] | 0,700 | 514,50 |
| 2024–2025 | C | −1,897 | +101,25 | +0,209 [−0,156 a +0,534] | 0,600 | 1.061,50 |

- **A. Primera confirmación.** En desarrollo a 2 ticks omitió 190
  entradas del control, incluidas 68 ganadoras. Generó 97 entradas nuevas,
  66 en sesiones donde ya operaba el control. En diagnóstico omitió 86
  entradas, incluidas 36 ganadoras, y generó 43 entradas nuevas, 34 en
  sesiones compartidas. La pequeña mejora a 2 ticks en diagnóstico se
  invierte a 0 y 1 tick.
- **B. Coste relativo al riesgo.** A 2 ticks omitió 398 entradas del
  control en desarrollo, incluidas 147 ganadoras, y 123 en diagnóstico,
  incluidas 46 ganadoras. Las 27 y 16 entradas nuevas, respectivamente,
  fueron reemplazos en sesiones ya operadas por el control. Mejoró
  respecto al control en cada año a 2 ticks, con ambos sentidos todavía
  en pérdida. A 0 ticks autorizó las mismas entradas que el control.
- **C. Falta de continuación.** Conservó exactamente las entradas en
  los seis escenarios largos. A 2 ticks ejecutó 99 y 32 salidas nuevas.
  Convirtió 22 y 7 ganadoras originales en pérdidas y rescató más P&L
  de las pérdidas de lo que cedió en las ganadoras. La mejora neta se
  observó en los seis escenarios y todos sus intervalos incluyen cero.

B merece el siguiente contraste por su mejora a 2 ticks y menor
drawdown. Sus netos siguen siendo negativos y la actividad disminuye
de 528 a 157 operaciones en desarrollo y de 190 a 83 en diagnóstico.
Un control con la misma frecuencia permitiría evaluar qué parte del
efecto viene de seleccionar señales y qué parte de operar menos.

## Reproducir

Desde PowerShell en la raíz del repositorio, con el catálogo y Parquet
locales disponibles:

```powershell
foreach ($arm in 'A','B','C') {
    conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_var --period integration --variant $arm --ticks 2
    conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_var --period development --variant $arm --ticks 2 1 0
    conda run --no-capture-output -n quant-trading python -s -B -m quant_trading.research.run_mes_var --period diagnostic --variant $arm --ticks 2 1 0
}
```

Los runs se registran como experimentos hijos de `MES-VAR-001` y
quedan en `artifacts/mes_var_001_experiments/<variante>`. Los manifiestos
incluyen `paired_sessions.csv` con el P&L del control, la variante y su
delta por sesión. El **Explorador** muestra el delta medio emparejado
y su intervalo, y la vista **Velas** admite las operaciones y descartes
de los tres experimentos.

Los puntos de extensión de la política y el ejecutor conservan la ruta
original de la estrategia. Cambia la huella del código compartido al
repetir un run antiguo con esta versión. Los manifiestos archivados
conservan sus hashes e IDs.

## Verificación

Pasaron **286 pruebas** con `pytest -q -p no:cacheprovider`. Las pruebas
nuevas cubren caducidad y nuevo setup, autorización y costes, el quinto
minuto con prioridad de stop, el gap y el emparejamiento de sesiones. Se
verificaron los manifiestos de los **21 runs nuevos**, tres de integración
y 18 de los periodos largos, y los de sus controles. Los tres experimentos
se mantienen en el estado `EXPLORATORY`.
