# Superviseur Windows : relance EdgeRunner si le process Python plante
# (le runner gere deja ses propres erreurs ; ceci couvre les crashs du process lui-meme).
# Usage : powershell -ExecutionPolicy Bypass -File scripts\run_forever.ps1 [-Dashboard]
# NB : fichier volontairement en ASCII pur (Windows PowerShell 5.1 lit les .ps1 sans BOM en ANSI).
param([switch]$Dashboard, [int]$Port = 8050)

$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)

while ($true) {
    $pyArgs = @("-m", "edgerunner", "run")
    if ($Dashboard) { $pyArgs += @("--dashboard", "--port", $Port) }
    & python @pyArgs
    $code = $LASTEXITCODE
    if ($code -eq 0 -or $code -eq 2) { Write-Host "EdgeRunner termine (code $code)."; break }  # arret demande / deja lance
    Write-Host "EdgeRunner a quitte avec le code $code - relance dans 30 s"
    Start-Sleep -Seconds 30
}
