@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto fail
python -m PyInstaller --noconfirm --windowed --onefile --name ARES main.py
if errorlevel 1 goto fail
echo.
echo Hazir: dist\ARES.exe
pause
exit /b 0
:fail
echo Derleme basarisiz oldu.
pause
exit /b 1