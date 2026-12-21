#requires -Version 5.1
[CmdletBinding(SupportsShouldProcess, DefaultParameterSetName = 'Register')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Register')]
    [ValidateNotNullOrEmpty()]
    [string]$MoectMcpPath,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')]
    [string]$TaskName = 'PersonalMemory-WeChatSync',
    [Parameter(ParameterSetName = 'Register')]
    [ValidateNotNullOrEmpty()]
    [ValidatePattern('^(?:[01][0-9]|2[0-3]):[0-5][0-9]$')]
    [string[]]$Times = @('12:30', '20:30'),
    [Parameter(Mandatory, ParameterSetName = 'Unregister')]
    [switch]$Unregister
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$taskPath = '\'
if ($Unregister) {
    if ($PSCmdlet.ShouldProcess("$taskPath$TaskName", 'Unregister scheduled task')) {
        $existing = Get-ScheduledTask -TaskPath $taskPath | Where-Object { $_.TaskName -eq $TaskName }
        if ($existing) {
            Unregister-ScheduledTask -TaskPath $taskPath -TaskName $TaskName -Confirm:$false
            Write-Output "Unregistered: $taskPath$TaskName"
        } else {
            Write-Output "Not registered: $taskPath$TaskName"
        }
    }
    return
}

$repo = Split-Path -Parent $PSScriptRoot
$wrapper = Join-Path $PSScriptRoot 'run_wechat_sync_hidden.vbs'
$wscript = Join-Path $env:SystemRoot 'System32\wscript.exe'
foreach ($requiredPath in @($MoectMcpPath, $wrapper, $wscript, (Join-Path $repo '.venv\Scripts\python.exe'))) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "Required file was not found: $requiredPath"
    }
}
$moectMcp = (Get-Item -LiteralPath $MoectMcpPath).FullName
$account = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::FromHours(2)) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5)
$arguments = "//B //NoLogo `"$wrapper`" `"$moectMcp`""
$taskAction = New-ScheduledTaskAction -Execute $wscript -Argument $arguments -WorkingDirectory $repo
$now = Get-Date
$triggers = foreach ($time in ($Times | Select-Object -Unique)) {
    $offset = [TimeSpan]::ParseExact($time, 'hh\:mm', [Globalization.CultureInfo]::InvariantCulture)
    $at = $now.Date.Add($offset)
    if ($at -le $now) { $at = $at.AddDays(1) }
    New-ScheduledTaskTrigger -Daily -At $at
}
if ($PSCmdlet.ShouldProcess("$taskPath$TaskName", 'Register scheduled task')) {
    Register-ScheduledTask -TaskPath $taskPath -TaskName $TaskName -Action $taskAction -Trigger $triggers `
        -Principal $principal -Settings $settings -Description 'Local allowlisted WeChat sync through Moect MCP.' -Force | Out-Null
    Write-Output "Registered: $taskPath$TaskName"
} elseif ($WhatIfPreference) {
    Write-Output ([pscustomobject]@{
        TaskName = $TaskName
        Execute = $taskAction.Execute
        Arguments = $taskAction.Arguments
        LogonType = [string]$principal.LogonType
        MultipleInstances = [string]$settings.MultipleInstances
        TriggerTimes = @($triggers | ForEach-Object { ([datetime]$_.StartBoundary).ToString('HH:mm') })
    } | ConvertTo-Json -Compress)
}
