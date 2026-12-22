Option Explicit

Dim args, command, cliArgs, fso, repo, python, shell, exitCode
Set args = WScript.Arguments
command = "dream"
If args.Count >= 1 Then command = LCase(args(0))
Select Case command
    Case "harvest"
        cliArgs = "harvest"
    Case "dream"
        cliArgs = "dream --wait-lock 90"
    Case "weekly-dream"
        cliArgs = "weekly-dream --days 7 --wait-lock 2700"
    Case "monthly-dream"
        cliArgs = "monthly-dream --days 30 --wait-lock 2700"
    Case Else
        FailStartup "unknown", 2
End Select
If args.Count > 1 Then FailStartup command, 2

On Error Resume Next
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
If Err.Number <> 0 Then FailStartup command, 4
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
python = fso.BuildPath(repo, ".venv\Scripts\python.exe")
If Err.Number <> 0 Then FailStartup command, 4
If Not fso.FileExists(python) Then FailStartup command, 3

shell.CurrentDirectory = repo
If Err.Number <> 0 Then FailStartup command, 4
exitCode = shell.Run(Chr(34) & python & Chr(34) & " -m personal_memory.cli " & cliArgs, 0, True)
If Err.Number <> 0 Then FailStartup command, 4
WScript.Quit exitCode

Sub FailStartup(ByVal task, ByVal code)
    On Error Resume Next
    WriteStartupFailure task, code
    WScript.Quit code
End Sub

Sub WriteStartupFailure(ByVal task, ByVal code)
    ' Only a known, existing local log directory may receive a startup record.
    ' The launcher cannot parse a custom TOML safely when Python cannot start.
    On Error Resume Next
    Dim fs, sh, environment, root, logs, folder, parent, stamp, moment, token, temp, target, stream
    Err.Clear
    Set fs = CreateObject("Scripting.FileSystemObject")
    Set sh = CreateObject("WScript.Shell")
    Set environment = sh.Environment("PROCESS")
    root = environment("PERSONAL_MEMORY_REPO")
    If root = "" Then
        If environment("PERSONAL_MEMORY_CONFIG") <> "" Then Exit Sub
        If environment("USERPROFILE") = "" Then Exit Sub
        root = fs.BuildPath(environment("USERPROFILE"), "ai-memory")
    End If
    If Err.Number <> 0 Or Mid(root, 2, 2) <> ":\" Then Exit Sub
    root = fs.GetAbsolutePathName(root)
    logs = fs.BuildPath(root, "logs")
    If Err.Number <> 0 Or Not fs.FolderExists(logs) Then Exit Sub
    ' Reject junctions and symbolic links all the way to the drive root.
    folder = logs
    Do While folder <> ""
        If (fs.GetFolder(folder).Attributes And 1024) <> 0 Then Exit Sub
        If Err.Number <> 0 Then Exit Sub
        parent = fs.GetParentFolderName(folder)
        If parent = folder Then Exit Do
        folder = parent
    Loop
    If Err.Number <> 0 Then Exit Sub

    moment = Now
    stamp = Year(moment) & "-" & Right("0" & Month(moment), 2) & "-" & Right("0" & Day(moment), 2) & _
        "T" & Right("0" & Hour(moment), 2) & ":" & Right("0" & Minute(moment), 2) & ":" & Right("0" & Second(moment), 2)
    token = fs.GetTempName
    temp = fs.BuildPath(logs, token)
    target = fs.BuildPath(logs, "launcher-failure-" & Replace(stamp, ":", "") & "-" & token & ".log")
    If Err.Number <> 0 Then Exit Sub
    Set stream = fs.CreateTextFile(temp, False, False)
    If Err.Number <> 0 Then Exit Sub
    stream.WriteLine "time=" & stamp
    stream.WriteLine "command=" & task
    stream.WriteLine "exit_code=" & code
    stream.Close
    If Err.Number = 0 Then fs.MoveFile temp, target
    If fs.FileExists(temp) Then fs.DeleteFile temp, True
End Sub
