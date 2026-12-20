@echo off
pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm --windowed --onefile --name ARES main.py
echo Hazir: dist\ARES.exe