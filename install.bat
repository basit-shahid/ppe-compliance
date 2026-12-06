@echo off
REM Double-click to set up the PPE compliance project on Windows.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
pause
