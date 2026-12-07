Option Explicit

Dim args, command, cliArgs, fso, repo, python, shell, exitCode
Set args = WScript.Arguments
If args.Count > 1 Then WScript.Quit 2
command = "dream"
If args.Count = 1 Then command = LCase(args(0))
Select Case command
    Case "harvest"
        cliArgs = "harvest"
    Case "dream"
        cliArgs = "dream --wait-lock 90"
    Case "weekly-dream"
        cliArgs = "weekly-dream --days 7 --wait-lock 120"
    Case "monthly-dream"
        cliArgs = "monthly-dream --days 30 --wait-lock 120"
    Case Else
        WScript.Quit 2
End Select

Set fso = CreateObject("Scripting.FileSystemObject")
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
python = fso.BuildPath(repo, ".venv\Scripts\python.exe")
If Not fso.FileExists(python) Then WScript.Quit 3

Set shell = CreateObject("WScript.Shell")
On Error Resume Next
shell.CurrentDirectory = repo
If Err.Number <> 0 Then WScript.Quit 4
exitCode = shell.Run(Chr(34) & python & Chr(34) & " -m personal_memory.cli " & cliArgs, 0, True)
If Err.Number <> 0 Then WScript.Quit 4
WScript.Quit exitCode
