@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Menyiapkan pertama kali, tunggu beberapa menit...
  python -m venv .venv || goto fail
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
)
".venv\Scripts\python.exe" app.py
exit /b
:fail
echo Gagal menyiapkan. Pastikan Python 3.11 atau lebih baru sudah terpasang.
pause
