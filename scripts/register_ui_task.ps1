#requires -Version 5.1
[CmdletBinding(SupportsShouldProcess)]
param(
    [ValidateSet('Register', 'Unregister', 'Start', 'Stop', 'Status')]
    [string]$Action = 'Status',
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')]
    [string]$TaskPrefix = 'PersonalMemory',
    [ValidateSet('127.0.0.1', 'localhost', '::1')]
    [string]$BindHost = '127.0.0.1',
    [ValidateRange(1024, 65535)]
    [int]$Port = 3789,
    [switch]$NoStartNow,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$pythonw = Join-Path $repo '.venv\Scripts\pythonw.exe'
$taskPath = '\'
$taskName = "$TaskPrefix-WebUI"
$account = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$arguments = "-m personal_memory.cli ui --host $BindHost --port $Port --no-open"
$description = "Local personal-memory Web UI daemon on http://${BindHost}:${Port}/ (loopback only)."

if ($DryRun) {
    Write-Output "Dry run: $Action"
    Write-Output "Task: $taskPath$taskName"
    Write-Output "  Description: $description"
    Write-Output "  Trigger: AtLogOn ($account)"
    Write-Output "  Execute: `"$pythonw`" $arguments"
    Write-Output "  Working directory: $repo"
    Write-Output "  Principal: $account (Interactive, Limited)"
    Write-Output "  Settings: ExecutionTimeLimit=PT0S, IgnoreNew, allow battery, RestartCount=3 / 1m"
    return
}

if ($Action -eq 'Register') {
    if (-not (Test-Path -LiteralPath $pythonw -PathType Leaf)) {
        throw "Required file was not found: $pythonw"
    }
    $principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet `
        -StartWhenAvailable `
        -MultipleInstances IgnoreNew `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -RestartCount 3 `
        -RestartInterval (New-TimeSpan -Minutes 1)
    $taskAction = New-ScheduledTaskAction -Execute $pythonw -Argument $arguments -WorkingDirectory $repo
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $account
    if ($PSCmdlet.ShouldProcess("$taskPath$taskName", 'Register scheduled task')) {
        Register-ScheduledTask -TaskPath $taskPath -TaskName $taskName -Action $taskAction `
            -Trigger $trigger -Principal $principal -Settings $settings -Description $description -Force | Out-Null
        Write-Output "Registered: $taskPath$taskName"
        if (-not $NoStartNow) {
            Start-ScheduledTask -TaskPath $taskPath -TaskName $taskName
            Write-Output "Started: $taskPath$taskName"
        }
    }
    return
}

$match = Get-ScheduledTask -TaskPath $taskPath | Where-Object { $_.TaskName -eq $taskName }
if (-not $match) {
    Write-Output "Not registered: $taskPath$taskName"
    return
}

function Stop-UiProcesses {
    param([int]$TargetPort)
    $pattern = "*personal_memory.cli ui*--port $TargetPort*"
    Get-CimInstance Win32_Process -Filter "Name='pythonw.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like $pattern } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

switch ($Action) {
    'Unregister' {
        if ($PSCmdlet.ShouldProcess("$taskPath$taskName", 'Unregister scheduled task')) {
            if ($match.State -eq 'Running') {
                Stop-ScheduledTask -TaskPath $taskPath -TaskName $taskName
            }
            Stop-UiProcesses -TargetPort $Port
            Unregister-ScheduledTask -TaskPath $taskPath -TaskName $taskName -Confirm:$false
            Write-Output "Unregistered: $taskPath$taskName"
        }
    }
    'Start' {
        if ($PSCmdlet.ShouldProcess("$taskPath$taskName", 'Start scheduled task')) {
            Start-ScheduledTask -TaskPath $taskPath -TaskName $taskName
            Write-Output "Started: $taskPath$taskName"
        }
    }
    'Stop' {
        if ($PSCmdlet.ShouldProcess("$taskPath$taskName", 'Stop scheduled task')) {
            Stop-ScheduledTask -TaskPath $taskPath -TaskName $taskName
            Stop-UiProcesses -TargetPort $Port
            Write-Output "Stopped: $taskPath$taskName"
        }
    }
    'Status' {
        Write-Output "$taskPath$taskName : $($match.State)"
    }
}
