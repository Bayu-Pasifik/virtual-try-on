@echo off
rem Create .venv with the uv-managed Python on D:\program and install requirements.
call "%~dp0env.bat"
cd /d "%~dp0"
if not exist .venv uv venv .venv --python 3.11.16 || exit /b 1
uv pip install --python .venv\Scripts\python.exe -r requirements.txt || exit /b 1
echo Setup done.
