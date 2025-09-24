#!/usr/bin/env python3
"""
启动Canal桌面音频可视化小组件
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from canal_desktop_widget import main

if __name__ == "__main__":
    print("启动Canal桌面音频可视化小组件...")
    print("小组件将显示在屏幕程序坞上方")
    print("按Ctrl+C或关闭窗口来退出")
    print()
    main()