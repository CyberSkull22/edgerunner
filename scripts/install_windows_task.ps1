# Enregistre une tache planifiee Windows qui lance EdgeRunner a l'ouverture de session
# et le relance s'il s'arrete. A executer manuellement (une fois) :
#   powershell -ExecutionPolicy Bypass -File scripts\install_windows_task.ps1
# Desinstaller : Unregister-ScheduledTask -TaskName EdgeRunner -Confirm:$false
# NB : fichier volontairement en ASCII pur (Windows PowerShell 5.1 lit les .ps1 sans BOM en ANSI).
$repo = Split-Path -Parent $PSScriptRoot
$script = Join-Path $repo "scripts\run_forever.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`" -Dashboard" `
    -WorkingDirectory $repo
$ErrorActionPreference = "Stop"
# Trigger et principal limites a l'utilisateur courant : pas besoin de droits administrateur.
$user = "$env:USERDOMAIN\$env:USERNAME"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 5) -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -StartWhenAvailable
Register-ScheduledTask -TaskName "EdgeRunner" -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "Recherche d'edges 24/7" -Force | Out-Null
Write-Host "Tache 'EdgeRunner' installee. Dashboard : http://127.0.0.1:8050"
Write-Host "Pensez a desactiver la mise en veille (Parametres > Alimentation) pour un vrai 24/7."
