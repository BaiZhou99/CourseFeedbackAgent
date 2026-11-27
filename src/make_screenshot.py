# -*- coding: utf-8 -*-
"""
make_screenshot.py
将 main.py 的真实终端输出渲染为终端风格截图（PNG），用于实验报告。
"""
import os
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "outputs", "terminal_screenshot.png")

# 运行 main.py 捕获真实输出
py = sys.executable
proc = subprocess.run([py, os.path.join(HERE, "main.py")],
                      capture_output=True, text=True, encoding="utf-8")
lines = proc.stdout.splitlines()

# 字体：使用支持中文的等宽/系统字体，确保截图中文可读
font_candidates = [
    "C:/Windows/Fonts/msyh.ttc",      # 微软雅黑（中英文均清晰）
    "C:/Windows/Fonts/simhei.ttf",    # 黑体
    "C:/Windows/Fonts/consola.ttf",
]
font_path = next((p for p in font_candidates if os.path.exists(p)), None)
font = ImageFont.truetype(font_path, 15) if font_path else ImageFont.load_default()

line_h = 22
pad = 24
width = 1080
height = pad * 2 + line_h * len(lines)
img = Image.new("RGB", (width, height), (30, 30, 30))
draw = ImageDraw.Draw(img)

# 窗口标题栏
draw.rectangle([0, 0, width, 28], fill=(45, 45, 48))
draw.text((12, 6), "VSCode Terminal - python src/main.py", font=font, fill=(220, 220, 220))
for i, dot in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
    draw.ellipse([width - 70 + i * 20, 8, width - 58 + i * 20, 20], fill=dot)

y = 28 + pad
for line in lines:
    # 简单着色
    color = (212, 212, 212)
    if line.startswith("=") or line.startswith("[") or "准确率" in line or "F1" in line:
        color = (106, 199, 123)
    elif "输入:" in line:
        color = (218, 218, 218)
    elif "路由=" in line:
        color = (115, 185, 240)
    draw.text((pad, y), line, font=font, fill=color)
    y += line_h

img.save(OUT)
print(f"终端截图已保存: {OUT}  ({width}x{height})")
