# 热插拔模型插件目录 (`plugins/`)

将任意 `.py` 插件文件放入本目录后，在运行中的 `video-player` 窗口按 **`Ctrl+R`**（或点击右侧「重载插件」）即可立即热加载，无需修改播放器源码或重启程序。

## 编写一个新插件只需 3 步

1. 复制 `example_custom_plugin.py.template` 为 `my_detector.py`；
2. 实现 `DetectorPlugin`（定义 `manifest`、`can_handle`、`load`）与 `LoadedModelSession`（`predict` 返回 `FramePrediction`）；
3. 在文件顶层暴露 `def create_plugin() -> DetectorPlugin:`（或返回插件列表 `list[DetectorPlugin]`）。

单个插件若出现语法错误或缺少依赖，会在「插件管理」弹窗中独立标红展示错误栈，绝不影响其他正常插件与播放器核心功能。
