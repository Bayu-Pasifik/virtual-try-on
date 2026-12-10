@echo off
rem Create .venv with the uv-managed Python on D:\program and install requirements.
rem   setup.bat        base app (CPU)
rem   setup.bat gpu    + PyTorch cu128 and ML extras (BiRefNet cutout, HD snapshot)
call "%~dp0env.bat"
cd /d "%~dp0"
if not exist .venv uv venv .venv --python 3.11.16 || exit /b 1
uv pip install --python .venv\Scripts\python.exe -r requirements.txt || exit /b 1
if /i "%~1"=="gpu" (
  rem PyTorch index only: PyPI ships CPU-only Windows wheels.
  uv pip install --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 -r requirements-gpu.txt || exit /b 1
  uv pip install --python .venv\Scripts\python.exe -r requirements-ml.txt || exit /b 1
  .venv\Scripts\python.exe -c "import torch; print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
)
echo Setup done.
