Option Explicit

Dim args, fso, scriptsDir, repo, python, syncScript, shell, processEnv, quote, exitCode
Set args = WScript.Arguments
If args.Count <> 1 Then WScript.Quit 2
quote = Chr(34)
If Len(args(0)) = 0 Or InStr(args(0), quote) > 0 Then WScript.Quit 2

Set fso = CreateObject("Scripting.FileSystemObject")
scriptsDir = fso.GetParentFolderName(WScript.ScriptFullName)
repo = fso.GetParentFolderName(scriptsDir)
python = fso.BuildPath(repo, ".venv\Scripts\python.exe")
syncScript = fso.BuildPath(scriptsDir, "sync_moect_mcp.py")
If Not fso.FileExists(python) Or Not fso.FileExists(syncScript) Then WScript.Quit 3

Set shell = CreateObject("WScript.Shell")
On Error Resume Next
shell.CurrentDirectory = repo
If Err.Number <> 0 Then WScript.Quit 4
Set processEnv = shell.Environment("Process")
processEnv("PM_WECHAT_SYNC_COMMAND") = quote & python & quote & " " & quote & syncScript & quote & " --moect-mcp " & quote & args(0) & quote
If Err.Number <> 0 Then WScript.Quit 4
exitCode = shell.Run("%PM_WECHAT_SYNC_COMMAND%", 0, True)
If Err.Number <> 0 Then WScript.Quit 4
WScript.Quit exitCode
