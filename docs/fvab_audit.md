# Auditoría de operaciones MES-FVAB-001

El [experimento C](fvab_c.md) describe el contraste emparejado posterior de
la salida por invalidación, manteniendo este diagnóstico como evidencia
exploratoria.

## Caso del 5 de enero de 2024

Short de validación con dos ticks, un contrato y cierre por stop. Todas las
horas de este caso se expresan en Nueva York.

| Medida | Valor |
| --- | ---: |
| Entrada a las 10:15 | 4.752,25 |
| VAH / VAL / POC del 4 de enero | 4.756,25 / 4.739,75 / 4.746,50 |
| ATR14 de cinco minutos disponible en la entrada | 6,55 puntos |
| Distancia al VAH / VAL | 4,00 / 12,50 puntos |
| Distancia al VAH / VAL normalizada | 0,61 / 1,91 ATR |
| Recorrido favorable disponible hasta POC | 5,75 puntos · 0,70 R |
| MFE registrada a las 10:17 | 5,25 puntos · 26,25 USD · 0,64 R |
| MAE registrada a las 11:17 | 8,25 puntos · 41,25 USD · 1,00 R |
| Tiempo hasta 0,5 R favorable | 2 minutos |
| Primer cierre de cinco minutos de nuevo sobre el VAH | 10:55 · 4.757,75 · 40 minutos |
| Cierre previo de cinco minutos fuera del área | 10:10 · 4.757,25 |
| Duración y salida | 62 minutos · stop a las 11:17 |
| Bruto / comisión / neto | −43,75 / 1,50 / −45,25 USD |
| Slippage incluido en los fills | 5,00 USD |

El precio avanzó a favor en los dos primeros minutos y quedó a medio punto
del POC. Después volvió a cerrar sobre el VAH y acabó en el stop. Este caso
ilustra pérdida de una reversión que sí empezó. Una regla de falta de
continuación formulada solo como «no alcanzar 0,5 R» no lo habría señalado
después de los primeros dos minutos. La MAE emplea el nivel del stop
observable. El fill adverso y la comisión explican que la pérdida neta
superara 1 R.

## Qué comportamientos se repiten

La auditoría usa las nueve corridas congeladas del catálogo, seis históricas
y tres de integración. La semana de integración está contenida en validación.
Los escenarios de costes también comparten fechas. Las tablas siguientes
comparan cohortes del escenario de dos ticks y conservan cada periodo por
separado. `n` indica operaciones, y la media es P&L neto USD por operación.

| Cohorte | Desarrollo n / media | Validación n / media |
| --- | ---: | ---: |
| Entrada a más de 4 puntos del borde activo | 97 / −13,61 | 49 / −11,17 |
| Entrada a 0,5 ATR o menos del borde | 113 / −1,89 | 74 / −1,48 |
| POC favorable a 0–0,5 R, excluido cero | 91 / −8,23 | 36 / −12,54 |
| POC favorable a más de 0,5 y hasta 1 R | 63 / +5,92 | 35 / +2,46 |
| POC favorable a más de 1 R | 125 / −10,81 | 71 / −5,41 |
| Cierra de nuevo fuera del área con posición abierta | 121 / −22,99 | 53 / −22,30 |
| Sin ese cierre de invalidación observado | 188 / +3,21 | 100 / +3,86 |
| MFE inferior a 0,5 R | 118 / −44,42 | 64 / −43,82 |
| MFE de 0,5 a menos de 1 R | 55 / −30,05 | 26 / −31,21 |
| MAE de 1 a menos de 1,5 R | 168 / −45,07 | 85 / −45,06 |
| Duración hasta 15 minutos | 123 / −20,21 | 76 / −19,63 |
| LONG | 156 / −4,29 | 77 / −9,42 |
| SHORT | 153 / −9,87 | 76 / −0,92 |
| Cierre previo fuera del área | 152 / −2,30 | 72 / −4,31 |
| Sin cierre previo fuera del área | 157 / −11,65 | 81 / −5,99 |

La distancia elevada al borde y el cierre posterior fuera del área merecen
pruebas separadas. La distancia en puntos fue menos estable al variar costes.
En validación con un tick, la media fue −2,72 USD lejos del borde y −2,53 USD
cerca, y con cero ticks el grupo lejano obtuvo −0,48 frente a −2,02 USD.
La invalidación separó las medias con el mismo signo en los seis escenarios.
La relación con el POC no fue monótona. Una distancia
potencial superior a 1 R también tuvo media negativa en ambos periodos.
La separación por cierre previo fue mucho menor en validación. La dirección
relativamente peor cambió de SHORT en desarrollo a LONG en validación.

Los extremos de MFE, MAE y la duración se conocen después de entrar y
dependen de las salidas originales. Agrupar por esas variables describe
trayectorias. El resultado favorable de un grupo por duración o la relación
entre MAE de 1 R y stop no estima el efecto de una regla alternativa.
La invalidación solo se observa mientras el trade sigue vivo. Parte de las
operaciones pueden salir antes de que haya un cierre completo disponible.

| Año | n | Media USD |
| --- | ---: | ---: |
| 2019, desde mayo | 27 | +2,57 |
| 2020 | 67 | −3,38 |
| 2021 | 76 | −5,55 |
| 2022 | 70 | −2,52 |
| 2023 | 69 | −20,63 |
| 2024 | 78 | −6,05 |
| 2025 | 75 | −4,32 |

El año parcial de 2019 y los grupos con pocas observaciones merecen lectura
descriptiva. Por ejemplo, la cohorte de distancia superior a 2 ATR en
validación contiene solo dos operaciones.

## Medidas y límites

- Distancias absolutas al VAH y VAL, y distancia favorable con signo hasta
  POC. El borde activo es VAH para SHORT y VAL para LONG. El ratio POC divide
  la distancia favorable por el riesgo inicial efectivo en puntos.
- ATR14 es la media simple de 14 rangos verdaderos de cinco minutos
  consecutivos, con un cierre precedente. Usa barras cerradas y del mismo
  contrato, y puede incluir negociación extendida anterior a la apertura.
  Si falta una barra, queda sin dato.
- Las excursiones son magnitudes de precio respecto al fill efectivo de
  entrada, sin aplicar comisión ni otro slippage de salida. Se usan los
  extremos de minutos completos vividos. Para la barra terminal se añade
  la apertura cuando es posterior a la entrada y el nivel de salida
  observable, excluyendo sus restantes extremos. La apertura de entrada
  precede al fill modelado. El tiempo de un extremo intraminuto es el
  cierre del minuto que lo hace observable. Los extremos de la barra de
  salida cuyo orden se desconoce pueden reducir la MFE medida.
- La invalidación requiere un cierre completo de cinco minutos sobre VAH
  en SHORT o bajo VAL en LONG, estrictamente entre entrada y salida.
  El cierre al mismo timestamp de salida queda excluido. Para medir
  continuación, `reached_half_r` distingue un toque observado del umbral
  de una operación cerrada sin alcanzarlo.
- Los netos se concilian con los runs archivados, con comisiones y
  slippage informados por separado. No se reinterpretan sus fills.

## Variantes propuestas, sin ejecutar

Cada variante debe compararse individualmente con FVAB v1.0.0 sobre las
mismas sesiones, costes, capital y política de datos. Mantener fijas las
otras cuatro modificaciones. Registrar una hipótesis, criterio de éxito,
métrica primaria y máximo de configuraciones antes de simular. Fijar umbrales
en desarrollo o mediante criterio económico independiente. Comparar también
neto por sesión elegible, número de operaciones, drawdown, estabilidad por
año y sensibilidad a costes. Para las diferencias frente a baseline, usar
bloques temporales emparejados por sesión o semana, incluidas sesiones sin
operación.

| Variante | Único cambio que se probaría |
| --- | --- |
| A · Distancia máxima | Medir la distancia al borde activo con el fill elegible modelado y rechazar si supera un único límite preregistrado. Fijar de antemano si la unidad será puntos o ATR. |
| B · Ratio mínimo al POC | Exigir que el POC esté en dirección favorable y que el recorrido en R supere el mínimo preregistrado. Mantener el objetivo original. Medir cuántas operaciones elimina y cómo cambia el neto por sesión, dada la falta de monotonicidad observada. |
| C · Invalidación | Tras una entrada, un cierre confirmado de cinco minutos fuera del borde activo solicita salida a la siguiente apertura elegible. Mantener prioridad de stop y objetivo mientras la orden de salida aún no se ha ejecutado. |
| D · Falta de continuación | Fijar de antemano un plazo desde el fill. Si al vencer no se observó 0,5 R favorable en minutos completados, solicitar salida a la siguiente apertura elegible. Contar las posiciones ya cerradas como tales. |
| E · Mecha frente a cierre | Exigir un cierre fuera del área en una vela completa anterior a la confirmación, dentro del episodio. La confirmación en la vela de ruptura queda en la categoría de rechazo sin cierre previo. Mantener idénticos stop, objetivo y costes. |

El **5 de enero de 2024 influyó en el diseño**. También se exploraron los
resultados agregados de 2024–2025 para este diagnóstico. Ese periodo debe
tratarse como observado para estas variantes. Mantener 2026 reservado y
congelar las reglas y los criterios antes de una evaluación futura.

## Artefactos y dashboard

Desde la raíz del repositorio, con los Parquet de los runs accesibles:

```powershell
conda run --no-capture-output -n quant-trading python -s -m quant_trading.research.fvab_audit
```

Cada auditoría se guarda bajo `artifacts/fvab_audit/<run>/<auditoría>` con
`operations.csv`, `aggregates.csv` y `audit.json`. En el dashboard habitual,
abre **Auditoría FVAB**, elige el run y filtra por dirección o motivo de
salida. La vista muestra P&L medio por cohorte, tamaño de muestra, dispersión
MFE/MAE y el detalle por operación.
