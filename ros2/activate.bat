@echo off
rem pixi activation (pixi.toml). Overlay exists after `pixi run build`.
if exist "%~dp0install\setup.bat" call "%~dp0install\setup.bat"
rem Shared Fast DDS localhost SHM profile for relay, Foxglove, recorder, autonomy stack.
set "FASTRTPS_DEFAULT_PROFILES_FILE=%~dp0..\bridge\config\fastdds.xml"
rem RoboStack win-64 foxglove-bridge installs foxglove.dll / foxglove_cpp_shared.dll in Library\lib.
set "PATH=%~dp0install\bin;%PATH%;%CONDA_PREFIX%\Library\lib"
rem acados (README, Python env section): third_party\acados is a junction to the build outside the repo.
rem acados_template reads ACADOS_SOURCE_DIR; acados.dll/blasfeo/hpipm sit in bin, qpOASES_e.dll in lib.
for %%I in ("%~dp0..\third_party\acados") do set "AC_ACADOS_DIR=%%~fI"
if exist "%AC_ACADOS_DIR%\bin\acados.dll" set "ACADOS_SOURCE_DIR=%AC_ACADOS_DIR%"
if exist "%AC_ACADOS_DIR%\bin\acados.dll" set "PATH=%PATH%;%AC_ACADOS_DIR%\bin;%AC_ACADOS_DIR%\lib"
set "AC_ACADOS_DIR="
