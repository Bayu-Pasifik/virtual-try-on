@echo off
call "%~dp0env.bat"
cd /d "%~dp0"
".venv\Scripts\python.exe" -m app.main %*
