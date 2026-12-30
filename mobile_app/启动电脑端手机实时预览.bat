@echo off
setlocal
cd /d "%~dp0"
where pythonw >nul 2>nul
if %errorlevel%==0 (
  start "" pythonw "%~dp0preview_server.py"
  exit /b 0
)
where py >nul 2>nul
if %errorlevel%==0 (
  start "" py -3 "%~dp0preview_server.py"
  exit /b 0
)
where python >nul 2>nul
if %errorlevel%==0 (
  start "" python "%~dp0preview_server.py"
  exit /b 0
)
echo [TianYuan] 未在 PATH 中找到 Python 3，请先安装 Python 3.10+ 后重试。
pause
