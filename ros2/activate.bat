@echo off
rem pixi activation (pixi.toml). Overlay exists after `pixi run build`.
if exist "%~dp0install\setup.bat" call "%~dp0install\setup.bat"
rem Shared Fast DDS localhost SHM profile for relay, Foxglove, recorder, autonomy stack.
set "FASTRTPS_DEFAULT_PROFILES_FILE=%~dp0..\bridge\config\fastdds.xml"
rem RoboStack win-64 foxglove-bridge installs foxglove.dll / foxglove_cpp_shared.dll in Library\lib.
set "PATH=%~dp0install\bin;%PATH%;%CONDA_PREFIX%\Library\lib"
