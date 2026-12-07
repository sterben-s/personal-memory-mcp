#requires -Version 5.1
[CmdletBinding(SupportsShouldProcess)]
param(
    [ValidateSet('Register', 'Unregister', 'Status')]
    [string]$Action = 'Status',
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')]
    [string]$TaskPrefix = 'PersonalMemory',
    [DayOfWeek]$WeeklyDay = 'Saturday',
    [ValidatePattern('^(?:[01][0-9]|2[0-3]):[0-5][0-9]$')]
    [string]$WeeklyTime = '13:00',
    [ValidateRange(1, 31)]
    [int]$MonthlyDay = 20,
    [ValidatePattern('^(?:[01][0-9]|2[0-3]):[0-5][0-9]$')]
    [string]$MonthlyTime = '15:00',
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
        Cadence = 'Daily'
        Times = @('09:00', '12:00', '15:00', '18:00', '21:00', '00:00')
        Description = 'Local conversation harvest. No API calls.'
    }
    @{
        Name = "$TaskPrefix-NightlyDream"
        Command = 'dream'
        Cadence = 'Daily'
        Times = @('01:00')
        Description = 'Nightly personal-memory consolidation.'
    }
    @{
        Name = "$TaskPrefix-WeeklyDream"
        Command = 'weekly-dream'
        Cadence = 'Weekly'
        Description = 'Weekly personal-memory consolidation.'
    }
    @{
        Name = "$TaskPrefix-MonthlyDream"
        Command = 'monthly-dream'
        Cadence = 'Monthly'
        Description = 'Monthly personal-memory consolidation.'
    }
)

function Get-ClockOffset([string]$Time) {
    [TimeSpan]::ParseExact($Time, 'hh\:mm', [Globalization.CultureInfo]::InvariantCulture)
}

function New-MonthlyTaskXml($Task, [datetime]$Now, [string]$Arguments) {
    $scheduler = New-Object -ComObject 'Schedule.Service'
    $scheduler.Connect()
    $definition = $scheduler.NewTask(0)
    $definition.RegistrationInfo.Description = $Task.Description
    $definition.Principal.UserId = $account
    $definition.Principal.LogonType = 3  # TASK_LOGON_INTERACTIVE_TOKEN
    $definition.Principal.RunLevel = 0   # TASK_RUNLEVEL_LUA

    $settings = $definition.Settings
    $settings.StartWhenAvailable = $true
    $settings.MultipleInstances = 2     # TASK_INSTANCES_IGNORE_NEW
    $settings.DisallowStartIfOnBatteries = $false
    $settings.StopIfGoingOnBatteries = $false
    $settings.WakeToRun = $false
    $settings.ExecutionTimeLimit = 'PT2H'
    $settings.RestartCount = $dreamRetryCount
    $settings.RestartInterval = "PT${dreamRetryMinutes}M"

    $trigger = $definition.Triggers.Create(4)  # TASK_TRIGGER_MONTHLY
    $trigger.DaysOfMonth = 1 -shl ($MonthlyDay - 1)
    $trigger.MonthsOfYear = 4095
    $trigger.Enabled = $true
    $month = $Now.Date.AddDays(1 - $Now.Day)
    do {
        $candidate = $month.AddDays($MonthlyDay - 1).Add((Get-ClockOffset $MonthlyTime))
        $month = $month.AddMonths(1)
    } until ($candidate -lt $month -and $candidate -gt $Now)
    $trigger.StartBoundary = $candidate.ToString("yyyy-MM-dd'T'HH:mm:ss", [Globalization.CultureInfo]::InvariantCulture)

    $exec = $definition.Actions.Create(0)  # TASK_ACTION_EXEC
    $exec.Path = $wscript
    $exec.Arguments = $Arguments
    $exec.WorkingDirectory = $repo
    $definition.XmlText
}

if ($DryRun) {
    Write-Output "Dry run: $Action"
    foreach ($task in $tasks) {
        Write-Output "Task: $taskPath$($task.Name)"
        Write-Output "  Description: $($task.Description)"
        switch ($task.Cadence) {
            'Daily' { Write-Output "  Triggers: Daily (local time) $($task.Times -join ', ')" }
            'Weekly' { Write-Output "  Triggers: Weekly (local time) $WeeklyDay $WeeklyTime" }
            'Monthly' { Write-Output "  Triggers: Monthly (local time) day $MonthlyDay $MonthlyTime, native calendar trigger" }
        }
        Write-Output "  Execute: `"$wscript`" //B //NoLogo `"$wrapper`" $($task.Command)"
        Write-Output "  Working directory: $repo"
        Write-Output "  Principal: $account (Interactive, Limited)"
        $settingsSummary = '  Settings: StartWhenAvailable=True, IgnoreNew, allow battery, no wake, 2h execution limit'
        if ($task.Command -ne 'harvest') {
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
    $now = Get-Date
    foreach ($task in $tasks) {
        $arguments = "//B //NoLogo `"$wrapper`" $($task.Command)"
        if (-not $PSCmdlet.ShouldProcess("$taskPath$($task.Name)", 'Register scheduled task')) { continue }
        if ($task.Cadence -eq 'Monthly') {
            $xml = New-MonthlyTaskXml $task $now $arguments
            Register-ScheduledTask -TaskPath $taskPath -TaskName $task.Name -Xml $xml -Force | Out-Null
        } else {
            if ($task.Command -ne 'harvest') {
                $settings = New-ScheduledTaskSettingsSet @commonSettings -RestartCount $dreamRetryCount `
                    -RestartInterval (New-TimeSpan -Minutes $dreamRetryMinutes)
            } else {
                $settings = New-ScheduledTaskSettingsSet @commonSettings
            }
            $taskAction = New-ScheduledTaskAction -Execute $wscript -Argument $arguments -WorkingDirectory $repo
            if ($task.Cadence -eq 'Weekly') {
                $offset = (7 + [int]$WeeklyDay - [int]$now.DayOfWeek) % 7
                $at = $now.Date.AddDays($offset).Add((Get-ClockOffset $WeeklyTime))
                if ($at -le $now) { $at = $at.AddDays(7) }
                $triggers = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $WeeklyDay -At $at
            } else {
                $triggers = foreach ($time in $task.Times) {
                    $at = $now.Date.Add((Get-ClockOffset $time))
                    if ($at -le $now) { $at = $at.AddDays(1) }
                    New-ScheduledTaskTrigger -Daily -At $at
                }
            }
            Register-ScheduledTask -TaskPath $taskPath -TaskName $task.Name -Action $taskAction `
                -Trigger $triggers -Principal $principal -Settings $settings -Description $task.Description -Force | Out-Null
        }
        Write-Output "Registered: $taskPath$($task.Name)"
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
