# Lerobot ACT/SmolVLA/PI0 mujoco

## 概述

本项目参考 <https://github.com/jeongeun980906/lerobot-mujoco-tutorial?tab=readme-ov-file>，尝试将机械臂换为SO-101在mujoco下复现具身智能算法。
同时也尝试在真机上采集数据并训练与测试

## 环境配置

本项目使用 [uv](https://github.com/astral-sh/uv) 进行 Python 环境构建及包管理，方便快速还原环境。
注：请确保电脑装有显卡，本项目采用的是torch+cu126

1. **安装 uv** (如果您尚未安装):

    ```bash
    # Windows (PowerShell)
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    # macOS / Linux
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

2. **同步依赖**: 在项目根目录下运行:

    ```powershell
    uv sync
    ```
