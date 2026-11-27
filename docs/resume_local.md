# Retomar la investigación en otro ordenador

El código de Git no incluye datos, catálogo, modelos ni resultados privados.
La versión recuperada inicialmente del remoto fue `247458a`.

Comprobación inicial en este equipo (2026-11-27): instalados los extras `mes-data`, `fvab`,
`dashboard` y `ml` con sus versiones de `pyproject.toml`. Pasaron 10 pruebas con
`python -s -m pytest -q tests/test_databento_mes.py tests/test_research_catalog.py
--tb=short`; `pip check` no encontró dependencias rotas. Se validó la sintaxis
PowerShell del lanzador y se obtuvo HTTP 200 del arranque de Streamlit en loopback.
El servidor temporal se detuvo al terminar; no se creó el catálogo de trabajo.
Se detectaron después 90 Parquet y `quality.json` en la ruta indicada. La lectura
real de `[2024-10-07, 2024-10-12)` UTC devolvió 6.780 barras, todas de un minuto;
la última termina en 2024-10-11 21:00 UTC. Es una comprobación de lectura, no una
auditoría integral ni un backtest. La restauración del historial sigue pendiente:
en ese momento faltaban `artifacts/research.sqlite3` y los artefactos asociados.
Esa comprobación inicial no ejecutó entrenamientos ni backtests.

Después se confirmó que no había respaldo disponible del otro ordenador y se
creó un catálogo nuevo. Se reconstruyeron los controles de investigación y se
ejecutaron MULTICLASS-2R con reentradas y sus variantes `BALANCED` y
`BALANCED-CONTEXT`, a 0, 1 y 2 ticks, en 2023 y 2024–2025. No se ha recuperado
el historial perdido; los experimentos locales son nuevas ejecuciones.
Los resultados y comandos están en [la guía LightGBM](mes_ml_classifier_001.md).
2026 permanece reservado. La verificación más reciente pasó 280 pruebas;
los replays de investigación no se han validado dentro de LEAN.

## Dónde copiar los datos

Usa esta ubicación dentro de la raíz del proyecto:

```text
data/mes/parquet/GLBX-20261118-KMQ4R7MY9M-v2/
    quality.json
    year=2019/
        month=5/
            ...parquet
    ...
artifacts/
    research.sqlite3
    mes_ml_classifier_001/
    mes_macd_mtf_001/
    ...resto de resultados originales...
```

En este equipo, la raíz es `C:\CODE\quant-trading-system`.
Copia el snapshot completo con todas sus particiones y metadatos, sin renombrar,
mezclar o regenerar los archivos. Los CSV.ZST originales son otro dataset; si los
conservas, pueden guardarse aparte bajo `data/mes/raw/`.
`data/`, `artifacts/`, Parquet y SQLite están excluidos de Git.

Para recuperar exactamente el historial, conserva el árbol completo de `artifacts`.
El catálogo por sí solo no contiene modelos, velas, predicciones ni CSV de resultados.
Genera su respaldo consistente en origen con el comando `registry backup` de
[la guía del catálogo](research_dashboard.md). No sustituyas una base abierta o
mezcles respaldos de momentos distintos. Si ya existe una copia local, consérvala
por separado antes de restaurar otra.

## Entorno y arranque

Desde PowerShell en la raíz, si faltan dependencias:

```powershell
conda run -n quant-trading python -s -m pip install -e ".[mes-data,fvab,dashboard,ml]"
conda run -n quant-trading python -s -m pip check
```

Tras copiar los datos y el historial:

```powershell
.\scripts\start_research.ps1
```

Abre `http://127.0.0.1:8501`. El script configura `MES_PARQUET_DIR` y
`QUANT_CATALOG` únicamente en su proceso y los hereda Streamlit. Funciona desde
cualquier carpeta y no cambia el perfil de PowerShell. Detén el servidor con Ctrl+C.

Si una política corporativa impide ejecutar scripts, no hace falta cambiarla:

```powershell
Set-Location C:\CODE\quant-trading-system
$env:MES_PARQUET_DIR = (Resolve-Path 'data/mes/parquet/GLBX-20261118-KMQ4R7MY9M-v2').Path
$env:QUANT_CATALOG = (Resolve-Path 'artifacts/research.sqlite3').Path
conda run --no-capture-output -n quant-trading python -s -m streamlit run scripts/research_dashboard.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
```

Si solo tienes Parquet y quieres un catálogo nuevo, usa
`.\scripts\start_research.ps1 -AllowEmptyCatalog`. Eso no restaura experimentos.
Puedes usar rutas externas con `-DataDirectory` y `-CatalogPath`.

## Cómo localizar el punto donde se dejó el trabajo

1. Desmarca **Solo P&L neto positivo** para recuperar todo el historial visible.
2. Ordena por última ejecución y revisa las notas, conclusión y diario. Sin el
   catálogo anterior no puede determinarse cuál fue la última ejecución real.
3. Los últimos documentos incluyen MACD MTF y variantes LightGBM, hasta
   `MULTICLASS-2R-MULTI-ENTRY-BALANCED-CONTEXT`. Las variantes nuevas están
   documentadas como investigación exploratoria y no han sido elegidas para
   producción. Consulta los manifiestos del catálogo que hayas restaurado para
   saber qué ejecuciones están disponibles en ese ordenador.
4. En **Velas**, usa la ruta alternativa del snapshot cuando el run conserve la
   ruta del otro equipo. La variable de entorno no reescribe las referencias
   guardadas en el catálogo. Conserva `quality.json` para validar su identidad.
5. Comprueba huellas, CSV disponibles y carga de velas antes de entrenar de nuevo.
   La documentación ML reserva 2026 como periodo final; no lo utilices para ajustar
   modelos o elegir umbrales al retomar la investigación.

Los replays locales documentados son aproximaciones de investigación, no una
validación de ejecución en LEAN ni una autorización para paper o real. Esta puesta
en marcha no descarga datos, reentrena, lanza backtests ni conecta IBKR.
