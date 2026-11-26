# Enregistre une tâche planifiée Windows qui lance EdgeRunner à l'ouverture de session
# et le relance s'il s'arrête. À exécuter manuellement (une fois) :
#   powershell -ExecutionPolicy Bypass -File scripts\install_windows_task.ps1
# Désinstaller : Unregister-ScheduledTask -TaskName EdgeRunner -Confirm:$false
$repo = Split-Path -Parent $PSScriptRoot
$script = Join-Path $repo "scripts\run_forever.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`" -Dashboard" `
    -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 5) -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -StartWhenAvailable
Register-ScheduledTask -TaskName "EdgeRunner" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Recherche d'edges 24/7" -Force
Write-Host "Tâche 'EdgeRunner' installée. Dashboard : http://127.0.0.1:8050"
Write-Host "Pensez à désactiver la mise en veille (Paramètres > Alimentation) pour un vrai 24/7."
