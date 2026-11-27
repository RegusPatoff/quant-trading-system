[CmdletBinding()]
param(
    [string]$DataDirectory = 'data/mes/parquet/GLBX-20261118-KMQ4R7MY9M-v2',
    [string]$CatalogPath = 'artifacts/research.sqlite3',
    [ValidateRange(1024, 65535)][int]$Port = 8501,
    [switch]$AllowEmptyCatalog
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
function Resolve-ProjectPath([string]$Value) {
    if ([System.IO.Path]::IsPathRooted($Value)) {
        return [System.IO.Path]::GetFullPath($Value)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $projectRoot $Value))
}

$datasetPath = Resolve-ProjectPath $DataDirectory
$databasePath = Resolve-ProjectPath $CatalogPath
if (-not (Test-Path -LiteralPath $datasetPath -PathType Container)) {
    throw "Copia el snapshot Parquet completo en: $datasetPath"
}
if (-not (Test-Path -LiteralPath (Join-Path $datasetPath 'quality.json') -PathType Leaf)) {
    throw 'Falta quality.json. Selecciona la raiz del snapshot, no una particion ni la carpeta de CSV originales.'
}
if (-not (Get-ChildItem -LiteralPath $datasetPath -Filter '*.parquet' -File -Recurse | Select-Object -First 1)) {
    throw 'El snapshot no contiene archivos Parquet.'
}
if (-not (Test-Path -LiteralPath $databasePath -PathType Leaf) -and -not $AllowEmptyCatalog) {
    throw "Falta el catalogo: $databasePath. Restaura artifacts completo; para comenzar sin historial usa -AllowEmptyCatalog."
}
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw 'Conda no esta disponible en esta terminal. Ejecuta desde Anaconda PowerShell Prompt.'
}

# Solo variables del proceso; no se cambian perfiles ni configuracion global.
$env:MES_PARQUET_DIR = $datasetPath
$env:QUANT_CATALOG = $databasePath
Write-Host 'Modo: investigacion local. Sin conexiones de broker.'
Write-Host "Datos: $datasetPath"
Write-Host "Catalogo: $databasePath"
Write-Host "Dashboard: http://127.0.0.1:$Port (Ctrl+C para detener)"
Push-Location $projectRoot
try {
    & conda run --no-capture-output -n quant-trading python -s -m streamlit run scripts/research_dashboard.py --server.address 127.0.0.1 --server.port $Port --server.headless true --browser.gatherUsageStats false
    if ($LASTEXITCODE -ne 0) { throw "Streamlit termino con codigo $LASTEXITCODE" }
}
finally {
    Pop-Location
}
