@echo off
setlocal enabledelayedexpansion
title Ocypus Clip PRO

:: Change directory safely to current folder (handling spaces in path)
cd /d "%~dp0"

echo ===================================================
echo        Starting Ocypus Clip PRO (Auto-Setup)
echo ===================================================

:: 1. Ensure standard Node.js installation paths are in PATH if missing
where npm >nul 2>&1
if errorlevel 1 (
    if exist "%ProgramFiles%\nodejs" set "PATH=%ProgramFiles%\nodejs;!PATH!"
    if exist "C:\Program Files (x86)\nodejs" set "PATH=C:\Program Files (x86)\nodejs;!PATH!"
    if exist "%LOCALAPPDATA%\Programs\nodejs" set "PATH=%LOCALAPPDATA%\Programs\nodejs;!PATH!"
)

:: Verify Node.js and NPM
where npm >nul 2>&1
if errorlevel 1 (
    echo.
    echo [ERROR] npm tidak ditemukan di system PATH!
    echo Silakan install Node.js 18+ dari https://nodejs.org/
    echo.
    pause
    exit /b 1
)

:: 2. Ensure frontend packages are installed
if not exist "%~dp0node_modules\" (
    echo [SETUP] Menginstal paket frontend npm install...
    call npm install
    if errorlevel 1 (
        echo [ERROR] npm install gagal.
        pause
        exit /b 1
    )
)

:: 3. Setup Python Virtual Environment (venv) if missing
if exist "%~dp0venv\Scripts\python.exe" goto :venv_ready

echo [SETUP] Membuat Virtual Environment Python 3.12...
py -3.12 -m venv "%~dp0venv" >nul 2>&1
if exist "%~dp0venv\Scripts\python.exe" goto :venv_created

py -3.11 -m venv "%~dp0venv" >nul 2>&1
if exist "%~dp0venv\Scripts\python.exe" goto :venv_created

if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv "%~dp0venv" >nul 2>&1
    if exist "%~dp0venv\Scripts\python.exe" goto :venv_created
)

py -3.10 -m venv "%~dp0venv" >nul 2>&1
if exist "%~dp0venv\Scripts\python.exe" goto :venv_created

python -m venv "%~dp0venv" >nul 2>&1

:venv_created
if not exist "%~dp0venv\Scripts\python.exe" (
    echo [WARNING] Tidak dapat membuat venv otomatis. Mencoba menggunakan Python sistem...
    goto :run_app
)

echo [SETUP] Virtual environment berhasil dibuat.
echo [SETUP] Menginstal dependensi backend dari requirements.txt...
call "%~dp0venv\Scripts\pip" install -r "%~dp0backend\requirements.txt"

:venv_ready
set "PATH=%~dp0venv\Scripts;!PATH!"

:: 4. Verify backend packages
"%~dp0venv\Scripts\python.exe" -c "import fastapi, uvicorn, cv2, PIL, yt_dlp, whisper" >nul 2>&1
if errorlevel 1 (
    echo [SETUP] Menginstal atau memperbarui dependensi backend...
    call "%~dp0venv\Scripts\pip" install -r "%~dp0backend\requirements.txt"
)

:run_app
:: 5. Open browser automatically after 3 seconds
start /b "" cmd /c "ping 127.0.0.1 -n 4 >nul & start http://localhost:5173"

echo.
echo [INFO] Web App:    http://localhost:5173
echo [INFO] Backend:    http://localhost:8000
echo ===================================================
echo Ocypus Clip PRO aktif! Jangan tutup jendela ini.
echo ===================================================
echo.

:: 6. Run the application
call npm run dev
if errorlevel 1 (
    echo.
    echo [WARNING] Aplikasi berhenti dengan error code %errorlevel%.
    echo Jendela ini ditahan agar Anda bisa membaca pesan log di atas.
    pause
)
