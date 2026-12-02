@echo off
setlocal
cd /d "%~dp0.."
set "PIXI=%LOCALAPPDATA%\pixi\bin\pixi.exe"
if not exist "%PIXI%" set "PIXI=pixi"
if "%~1"=="" (
  "%PIXI%" run launcher
) else (
  "%PIXI%" run python apps/launcher/launcher.py %*
)
