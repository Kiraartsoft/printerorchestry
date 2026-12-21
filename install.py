#!/usr/bin/env python3
"""Установка зависимостей на любом свежем Python: python install.py (внутри venv)."""
import subprocess, sys
from pathlib import Path

pip = [sys.executable, "-m", "pip", "install"]
here = Path(__file__).resolve().parent
subprocess.check_call(pip + ["-r", str(here / "requirements.txt")])
# --no-deps: метаданные basic-pitch тянут старые пакеты, которых нет для новых Python.
# Используется только его ONNX-модель, всё нужное уже стоит из requirements.txt.
subprocess.check_call(pip + ["--no-deps", "basic-pitch==0.4.0"])
print("\nГотово. Запуск: python gui.py")
