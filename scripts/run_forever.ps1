# Superviseur Windows : relance EdgeRunner s'il plante (le runner gère déjà
# ses propres erreurs ; ceci couvre les crashs du process Python lui-même).
# Usage : powershell -ExecutionPolicy Bypass -File scripts\run_forever.ps1 [-Dashboard]
param([switch]$Dashboard, [int]$Port = 8050)

$ErrorActionPreference = "Continue"
$dataDir = if ($env:EDGERUNNER_DATA_DIR) { $env:EDGERUNNER_DATA_DIR } else { Join-Path $HOME ".edgerunner" }
$stopFile = Join-Path $dataDir "STOP"

while ($true) {
    $pyArgs = @("-m", "edgerunner", "run")
    if ($Dashboard) { $pyArgs += @("--dashboard", "--port", $Port) }
    & python @pyArgs
    $code = $LASTEXITCODE
    if ($code -eq 0 -or $code -eq 2) { Write-Host "EdgeRunner terminé (code $code)."; break }  # arrêt demandé / déjà lancé
    Write-Host "EdgeRunner a quitté avec le code $code — relance dans 30 s"
    Start-Sleep -Seconds 30
}
