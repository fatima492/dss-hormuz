@echo off
setlocal
cd /d "%~dp0"
set "LOG=%~dp0windows_run_log.txt"
echo ==== Windows reproducibility run: %date% %time% ==== > "%LOG%"
echo Folder: %cd% >> "%LOG%"

set "PY="
where py >nul 2>&1 && set "PY=py"
if not defined PY (where python >nul 2>&1 && set "PY=python")
if not defined PY (
  echo ERROR: Python was not found. Install Python 3.12+ from python.org and tick "Add python.exe to PATH". >> "%LOG%"
  type "%LOG%"
  pause
  exit /b 1
)
echo Python launcher: %PY% >> "%LOG%"
%PY% --version >> "%LOG%" 2>&1

for /f "delims=" %%r in ('%PY% -c "import sys;print('requirements.txt' if sys.version_info>=(3,12) else 'requirements-py310-311.txt')"') do set "REQ=%%r"
echo Requirements file: %REQ% >> "%LOG%"

if not exist ".venv\Scripts\python.exe" (
  echo --- creating .venv >> "%LOG%"
  %PY% -m venv .venv >> "%LOG%" 2>&1
)
echo --- installing packages (first run downloads them; a few minutes) >> "%LOG%"
echo Installing packages, please wait...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r %REQ% >> "%LOG%" 2>&1
echo --- installed versions >> "%LOG%"
".venv\Scripts\python.exe" -c "import sys,platform,numpy,pandas,scipy,matplotlib;print('Python',sys.version.split()[0],platform.platform());print('numpy',numpy.__version__,'pandas',pandas.__version__,'scipy',scipy.__version__,'matplotlib',matplotlib.__version__)" >> "%LOG%" 2>&1

echo --- run_all.py >> "%LOG%"
echo Running the analysis, please wait...
".venv\Scripts\python.exe" run_all.py >> "%LOG%" 2>&1
echo run_all exit code: %errorlevel% >> "%LOG%"
echo ==== finished: %date% %time% ==== >> "%LOG%"
type "%LOG%"
echo.
echo Done. The full log is in windows_run_log.txt. You can close this window.
pause
