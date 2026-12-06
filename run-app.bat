@echo off
REM Double-click to start the PPE compliance web app on Windows.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-app.ps1" %*
