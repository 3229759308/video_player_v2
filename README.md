# RoboMaster Video Player v2

高内聚、低耦合的 **热插拔模型验证、录像播放与批量抽帧工作台**，采用 **Creeper-Qt (`creeper5820/creeper-qt`) Material Design 3** 设计语言，并完全采用 **Docker 统一开发与运行环境**。

## 核心特性

- **统一媒体源**：无缝支持 RMCS Bayer `record.csv + record.raw` 录像与常见视频格式（`.mp4/.avi/.mkv/.mov/.webm/.m4v`），并完整融合原 `frame_extractor` 的多视频并行批量抽帧（GUI 对话框 + `video-extract` CLI）。
- **真正的热插拔模型插件系统**：
  - 3 条发现渠道：内置插件 + `plugins/` 目录外挂 `.py` / `<pkg>/plugin.py` + Python `entry_points("video_player.plugins")`。
  - **无需重启**：放入或修改插件文件后按 `Ctrl+R` 立即热重载；单个插件语法/导入/运行异常会被安全隔离并在「插件管理」展示完整报错堆栈。
  - **文件变更检测 & 秒级 A/B 对比**：基于 `(path, size_bytes, mtime_ns)` 的 `ModelSignature` 自动检测模型文件覆盖更新；按 `[` / `]` 可在多个已缓存模型结果间瞬间切换对比；支持直接将模型拖入画布加载。
  - **4 个内置插件**：`builtin.armor_v2_11col`（任意分辨率 `[1, N, 11]`）、`builtin.shenzhen_0526`（`[1, N, 22]`）、`builtin.v8n_0726`（`[1, 21, N]` / `[1, N, 21]`）、`builtin.yolo_bbox`（通用 `[1, N, 6]` / `[1, 4+C, N]`）。
- **Creeper-Qt Material Design 3 界面**：
  - 支持 **Light / Dark** 实时切换与 3 套主题配色包（`Blue Miku 初音青`、`Forest Sage 翠绿`、`Golden Harvest 琥珀金`）。
  - 自研 MD3 组件：`Md3Card`、`Md3Button`（平滑悬停状态层动画）、`Md3Slider`（胶囊轨道 + 竖条手柄）、`Md3Switch`（平滑滑块开关）、`Md3Badge`。
- **生态联动**：一键导出当前帧 + `label_tool_v2` 兼容的 `schema_version=2` JSON 标注样本，直接送入标注工具修正困难样本。

## 快速开始（Docker 统一环境）

```bash
# 1. 构建统一镜像（CPU + OpenVINO 默认）
make build
# 如需 NVIDIA GPU CUDA 加速版本：
# make build-gpu

# 2. 启动 GUI 工作台（默认读写挂载同级 ../data -> /data）
#    - 录像源：/data/raw_videos
#    - 单帧/批量抽帧输出：/data/workspace/inbox/{manual,batch}
#    - 标注样本导出：/data/workspace/corpus（同目录 Sidecar）
#    - 模型库自动扫描：/data/models/{releases,baselines,teachers}
xhost +local:docker
make run

# 3. 命令行批量抽帧（替代原 frame_extractor）
docker compose run --rm video-player video-extract -i /data/raw_videos -o /data/workspace/inbox/batch -s 10 -f png

# 4. 运行全部代码风格检查与自动化测试
make check
```

## 快捷键

| 快捷键 | 功能 |
| :--- | :--- |
| `Ctrl+O` | 打开录像/视频根目录 |
| `Space` | 按真实时间戳播放 / 暂停 |
| `A` / `D` | 暂停并上一帧 / 下一帧 |
| `W` / `S` | 跨目录切换上一条 / 下一条录像 |
| `Shift+W` / `Shift+S` | 切换上一组 / 下一组文件夹 |
| `J` | 暂停并保存当前原始帧 PNG（不受曝光/识别框影响；跳过已存在非空文件） |
| `K` | 开始 / 停止当前录像间隔批量抽帧 |
| `F` | 开始 / 停止 / 断点续跑 / 重新运行整段模型识别 |
| `E` | 切换显示 / 隐藏识别叠加框 |
| `[` / `]` | 上一个 / 下一个模型 A/B 对比 |
| `Ctrl+R` | 热重载外挂插件 |
| `F1` | 查看快捷键与插件开发帮助 |

## 编写自己的热插拔插件

参考 [plugins/README.md](plugins/README.md) 与 [plugins/example_custom_plugin.py.template](plugins/example_custom_plugin.py.template)，将新 `.py` 文件放入 `plugins/` 后在界面按 `Ctrl+R` 即可生效。
