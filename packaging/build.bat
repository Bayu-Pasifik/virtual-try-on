@echo off
rem Build the CPU onedir package into D:\program\vto-build\dist\VirtualTryOn (T3.1).
call "%~dp0..\env.bat"
cd /d "%~dp0.."
.venv\Scripts\pyinstaller.exe packaging\vto.spec --noconfirm --distpath D:\program\vto-build\dist --workpath D:\program\vto-build\work || exit /b 1
echo Built: D:\program\vto-build\dist\VirtualTryOn\VirtualTryOn.exe
