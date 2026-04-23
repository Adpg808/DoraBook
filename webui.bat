@echo off
REM Dora-Book Web UI 启动脚本 (Windows)

setlocal enabledelayedexpansion

cd /d "%~dp0"

:check_flask
python -c "import flask" >nul 2>&1
if %errorlevel% equ 0 (
    goto :start_server
)

goto :install_flask

:install_flask
echo Flask 未安装，正在安装...
if exist "venv" (
    echo 使用现有虚拟环境...
    call venv\Scripts\activate.bat
    pip install flask
) else (
    echo.
    set /p create_venv="是否创建虚拟环境? (y/n): "
    if /i "!create_venv!"=="y" (
        python -m venv venv
        call venv\Scripts\activate.bat
        pip install flask
    ) else (
        echo 尝试使用 --user 安装...
        python -m pip install --user flask
    )
)

:start_server
if exist "venv" (
    call venv\Scripts\activate.bat
)

echo ==================================
echo   Dora-Book Web UI
echo ==================================
echo.
echo 正在启动服务器...
echo 请在浏览器中打开: http://127.0.0.1:8080
echo.
echo 按 Ctrl+C 停止服务器
echo.

python -m dora_book.webui.app %*

endlocal
