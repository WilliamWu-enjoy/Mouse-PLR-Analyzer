# Mouse PLR Analyzer V1.1

## 安装

```bash
conda create -n mouse_plr python=3.11
conda activate mouse_plr
pip install -r requirements.txt
```

## 运行

```bash
python tune_detector_v11.py "/完整路径/Video.raw" --frame 0
```

首次运行框选眼睛 ROI。窗口依次显示：拟合结果、增强图、自适应暗区掩膜、反光掩膜。

- `S`：保存配置
- `Q` 或 `Esc`：保存并退出
