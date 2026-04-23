#!/bin/bash
# Dora-Book Web UI 启动脚本

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

check_flask() {
    python3 -c "import flask" 2>/dev/null
}

install_flask() {
    echo "Flask 未安装，正在安装..."
    if [[ -d "venv" ]]; then
        echo "使用现有虚拟环境..."
        source venv/bin/activate
        pip install flask
    else
        read -p "是否创建虚拟环境? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            python3 -m venv venv
            source venv/bin/activate
            pip install flask
        else
            echo "尝试使用 --user 安装..."
            python3 -m pip install --user --break-system-packages flask
        fi
    fi
}

if ! check_flask; then
    install_flask
fi

if [[ -d "venv" ]]; then
    source venv/bin/activate
fi

echo "=================================="
echo "  Dora-Book Web UI"
echo "=================================="
echo ""
echo "正在启动服务器..."
echo "请在浏览器中打开: http://127.0.0.1:8080"
echo ""
echo "按 Ctrl+C 停止服务器"
echo ""

python3 -m dora_book.webui.app "$@"
