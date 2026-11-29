# Enregistre une tache planifiee Windows qui lance EdgeRunner a l'ouverture de session
# et le relance s'il s'arrete. A executer manuellement (une fois) :
#   powershell -ExecutionPolicy Bypass -File scripts\install_windows_task.ps1
# Desinstaller : Unregister-ScheduledTask -TaskName EdgeRunner -Confirm:$false
# NB : fichier volontairement en ASCII pur (Windows PowerShell 5.1 lit les .ps1 sans BOM en ANSI).
param([int]$CheckMinutes = 10)
$repo = Split-Path -Parent $PSScriptRoot
$script = Join-Path $repo "scripts\run_forever.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`" -Dashboard" `
    -WorkingDirectory $repo
$ErrorActionPreference = "Stop"
# Trigger et principal limites a l'utilisateur courant : pas besoin de droits administrateur.
$user = "$env:USERDOMAIN\$env:USERNAME"
$atLogon = New-ScheduledTaskTrigger -AtLogOn -User $user
# Filet de securite : run_forever.ps1 ne couvre pas un kill qui l'emporte avec Python
# (fermeture de console : code 0xC000013A), et RestartCount ne joue que si la tache
# echoue a DEMARRER. On relance donc toutes les $CheckMinutes min ; MultipleInstances
# IgnoreNew + le verrou du runner (code 2) evitent tout doublon.
$periodic = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $CheckMinutes)
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 5) -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -StartWhenAvailable -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "EdgeRunner" -Action $action -Trigger @($atLogon, $periodic) -Settings $settings `
    -Principal $principal -Description "Recherche d'edges 24/7" -Force | Out-Null
Write-Host "Tache 'EdgeRunner' installee (relance auto toutes les $CheckMinutes min). Dashboard : http://127.0.0.1:8050"
Write-Host "Arret durable : Disable-ScheduledTask -TaskName EdgeRunner, puis python -m edgerunner stop"
Write-Host "Pensez a desactiver la mise en veille (Parametres > Alimentation) pour un vrai 24/7."
