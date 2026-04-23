#!/usr/bin/env python3
"""
Dora-Book Web UI 启动脚本

使用方法:
    python start_webui.py [--host HOST] [--port PORT] [--debug]
"""

import sys
import importlib.util
from pathlib import Path


def check_flask():
    """检查 Flask 是否已安装"""
    return importlib.util.find_spec("flask") is not None


def main():
    # 确保可以导入 dora_book
    script_dir = Path(__file__).parent
    sys.path.insert(0, str(script_dir))

    if not check_flask():
        print("=" * 60)
        print("  错误: Flask 未安装")
        print("=" * 60)
        print()
        print("请先安装 Flask:")
        print()
        print("  方式 1: 使用 pip 安装")
        print("    pip install flask")
        print()
        print("  方式 2: 使用虚拟环境")
        print("    python3 -m venv venv")
        print("    source venv/bin/activate  # Windows: venv\\Scripts\\activate")
        print("    pip install flask")
        print()
        print("  方式 3: 运行 webui.sh 自动安装")
        print("    chmod +x webui.sh")
        print("    ./webui.sh")
        print()
        return 1

    from dora_book.webui.app import main as app_main

    print("=" * 60)
    print("  Dora-Book Web UI")
    print("=" * 60)
    print()
    print("正在启动服务器...")

    # 解析参数并启动
    app_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
