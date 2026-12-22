Option Explicit

Dim args, fso, scriptsDir, repo, python, syncScript, shell, processEnv, quote, exitCode
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
Set args = WScript.Arguments
If args.Count <> 1 Then LaunchFailed 2
quote = Chr(34)
If Len(args(0)) = 0 Or InStr(args(0), quote) > 0 Then LaunchFailed 2

scriptsDir = fso.GetParentFolderName(WScript.ScriptFullName)
repo = fso.GetParentFolderName(scriptsDir)
python = fso.BuildPath(repo, ".venv\Scripts\python.exe")
syncScript = fso.BuildPath(scriptsDir, "sync_moect_mcp.py")
If Not fso.FileExists(python) Or Not fso.FileExists(syncScript) Then LaunchFailed 3

On Error Resume Next
shell.CurrentDirectory = repo
If Err.Number <> 0 Then LaunchFailed 4
Set processEnv = shell.Environment("Process")
processEnv("PM_WECHAT_SYNC_COMMAND") = quote & python & quote & " " & quote & syncScript & quote & " --moect-mcp " & quote & args(0) & quote
If Err.Number <> 0 Then LaunchFailed 4
exitCode = shell.Run("%PM_WECHAT_SYNC_COMMAND%", 0, True)
If Err.Number <> 0 Then LaunchFailed 4
WScript.Quit exitCode

Function TwoDigits(value)
    TwoDigits = Right("0" & value, 2)
End Function

Sub LaunchFailed(code)
    ' Python configuration is unavailable here. Record only the last launcher failure.
    On Error Resume Next
    Dim root, folder, target, stream, t, stamp
    root = shell.Environment("Process")("LOCALAPPDATA")
    If Len(root) = 0 Or Not fso.FolderExists(root) Then WScript.Quit code
    folder = fso.BuildPath(root, "PersonalMemory")
    If Not fso.FolderExists(folder) Then fso.CreateFolder folder
    If (fso.GetFolder(folder).Attributes And 1024) <> 0 Then WScript.Quit code
    target = fso.BuildPath(folder, "wechat-sync-launch.json")
    If fso.FileExists(target) Then
        If (fso.GetFile(target).Attributes And 1024) <> 0 Then WScript.Quit code
    End If
    t = Now
    stamp = Year(t) & "-" & TwoDigits(Month(t)) & "-" & TwoDigits(Day(t)) & "T" & TwoDigits(Hour(t)) & ":" & TwoDigits(Minute(t)) & ":" & TwoDigits(Second(t))
    Set stream = fso.CreateTextFile(target, True, False)
    stream.Write "{""exit_code"":" & code & ",""last_attempt_at"":""" & stamp & """}" & vbLf
    stream.Close
    WScript.Quit code
End Sub
