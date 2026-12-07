#requires -Version 5.1
[CmdletBinding(SupportsShouldProcess)]
param(
    [ValidateSet('Register', 'Unregister', 'Status')]
    [string]$Action = 'Status',
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')]
    [string]$TaskPrefix = 'PersonalMemory',
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$wrapper = Join-Path $PSScriptRoot 'run_dream_hidden.vbs'
$wscript = Join-Path $env:SystemRoot 'System32\wscript.exe'
$taskPath = '\'
$account = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$dreamRetryCount = 3
$dreamRetryMinutes = 5
$tasks = @(
    @{
        Name = "$TaskPrefix-DaytimeHarvest"
        Command = 'harvest'
        Times = @('09:00', '12:00', '15:00', '18:00', '21:00', '00:00')
        Description = 'Local conversation harvest. No API calls.'
    }
    @{
        Name = "$TaskPrefix-NightlyDream"
        Command = 'dream'
        Times = @('01:00')
        Description = 'Nightly personal-memory consolidation.'
    }
)

# 先处理预览分支，正式注册和删除只在对应的执行分支进行 (DryRun)

if ($DryRun) {
    Write-Output "Dry run: $Action"
    foreach ($task in $tasks) {
        Write-Output "Task: $taskPath$($task.Name)"
        Write-Output "  Description: $($task.Description)"
        Write-Output "  Triggers: Daily (local time) $($task.Times -join ', ')"
        Write-Output "  Execute: `"$wscript`" //B //NoLogo `"$wrapper`" $($task.Command)"
        Write-Output "  Working directory: $repo"
        Write-Output "  Principal: $account (Interactive, Limited)"
        $settingsSummary = '  Settings: StartWhenAvailable=True, IgnoreNew, allow battery, no wake, 2h execution limit'
        if ($task.Command -eq 'dream') {
            $settingsSummary += ", RestartCount=$dreamRetryCount / ${dreamRetryMinutes}m"
        }
        Write-Output $settingsSummary
    }
    return
}

if ($Action -eq 'Register') {
    foreach ($requiredPath in @($wrapper, $wscript, (Join-Path $repo '.venv\Scripts\python.exe'))) {
        if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
            throw "Required file was not found: $requiredPath"
        }
    }
    $principal = New-ScheduledTaskPrincipal -UserId $account -LogonType Interactive -RunLevel Limited
    $commonSettings = @{
        StartWhenAvailable = $true
        MultipleInstances = 'IgnoreNew'
        AllowStartIfOnBatteries = $true
        DontStopIfGoingOnBatteries = $true
        ExecutionTimeLimit = [TimeSpan]::FromHours(2)
    }
    foreach ($task in $tasks) {
        if ($task.Command -eq 'dream') {
            # 夜间任务失败时重试，给本机网关留出启动时间 (Magpie)

            $settings = New-ScheduledTaskSettingsSet @commonSettings -RestartCount $dreamRetryCount `
                -RestartInterval (New-TimeSpan -Minutes $dreamRetryMinutes)
        } else {
            $settings = New-ScheduledTaskSettingsSet @commonSettings
        }
        $arguments = "//B //NoLogo `"$wrapper`" $($task.Command)"
        $taskAction = New-ScheduledTaskAction -Execute $wscript -Argument $arguments -WorkingDirectory $repo
        $triggers = foreach ($time in $task.Times) {
            $at = [datetime]::Today.Add([TimeSpan]::ParseExact($time, 'hh\:mm', [Globalization.CultureInfo]::InvariantCulture))
            New-ScheduledTaskTrigger -Daily -At $at
        }
        if ($PSCmdlet.ShouldProcess("$taskPath$($task.Name)", 'Register scheduled task')) {
            Register-ScheduledTask -TaskPath $taskPath -TaskName $task.Name -Action $taskAction `
                -Trigger $triggers -Principal $principal -Settings $settings -Description $task.Description -Force | Out-Null
            Write-Output "Registered: $taskPath$($task.Name)"
        }
    }
    return
}

$existing = Get-ScheduledTask -TaskPath $taskPath
foreach ($task in $tasks) {
    $match = $existing | Where-Object { $_.TaskName -eq $task.Name }
    if (-not $match) {
        Write-Output "Not registered: $taskPath$($task.Name)"
    } elseif ($Action -eq 'Unregister') {
        if ($PSCmdlet.ShouldProcess("$taskPath$($task.Name)", 'Unregister scheduled task')) {
            Unregister-ScheduledTask -TaskPath $taskPath -TaskName $task.Name -Confirm:$false
            Write-Output "Unregistered: $taskPath$($task.Name)"
        }
    } else {
        Write-Output "$taskPath$($task.Name) : $($match.State)"
    }
}
