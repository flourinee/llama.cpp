@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0opencode.ps1" -Action restore %*
pause
