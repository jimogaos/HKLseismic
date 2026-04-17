# Layered Architecture

`sesmic/main.py` 现在开始按五层边界收敛：

1. UI / 交互层
   - 负责窗口、控件、轻量状态切换、用户反馈。
   - 进度弹窗和界面态切换桥接在 `ui_interaction_layer.py`。

2. 任务调度层
   - 负责把 worker 放到 `QThread`，连接 progress / finished / failed / cancelled。
   - 统一入口在 `task_scheduler_layer.py`。

3. 数据访问层
   - 负责地震体索引、分块存储、金字塔元数据。
   - 当前新增的分块与金字塔存储在 `data_access_layer.py`。

4. 计算引擎层
   - 负责下采样、重采样、合成记录、切片等纯计算逻辑。
   - 当前金字塔降采样核心在 `compute_engine_layer.py`。

5. 渲染层
   - 负责交互与最终出图后端选择，以及 GPU 优先策略。
   - 当前渲染策略入口在 `rendering_layer.py`。

当前原则：

- GUI 线程只处理界面和轻量状态切换。
- 计算、I/O、属性准备、合成记录、切片提取继续放在 worker 线程。
- 交互渲染优先使用 PyQtGraph，并尝试启用 OpenGL。
- 最终出图使用 Matplotlib。
- 地震体缓存开始写入 chunk + pyramid 元数据，便于后续 viewport 按层按块读取。
