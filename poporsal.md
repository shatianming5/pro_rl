# PCT + 开源模型 + 评分与RL 闭环集成实施计划（结合当前仓库）

本文档给出在现有项目基础上，逐步接入“出版度评分”与“最小 patch 审改循环”，并为后续 DPO→PPO/GRPO 强化学习准备数据与接口的完整落地计划。坚持小步快跑、可回滚、每步可验证。

---

## 0. 背景与目标

- 现状（本仓库）：
  - 全流程管道（caption→selection→plot）已可运行，入口 `pipeline.py`；三类 Agent 位于 `agents/`；
  - PCT 审稿（L0→L4）通过 `pct_review/pct_tree_manager.py` + `review_loop.py` 实现“生成→应用→重跑”；
  - 产物与日志落盘于 `logs/review_runs/<run_id>/`，有 `caption_output.json`、`rule_outputs/`、`plot_outputs/`、`process_log.json` 等。
- 目标（结合 tmp.md）：
  - 用 OpenAI 兼容接口对接开源模型（vLLM/TGI），替换/补强四个 Agent；
  - 引入“出版度评分”（视觉VLM子分 + 客观图像指标 → 闸门 + 几何平均 + 级别红利），并将评分接入审稿循环；
  - 鼓励“最小 patch”（caption_change + 统一diff）推进至 L3/L4；
  - 导出轨迹与样本，支持 DPO 偏好对齐与 PPO/GRPO 在线强化（外部脚手架对接）。

---

## 1. 路线图（Roadmap）

1) 基线验证与目录核对（不改代码）
2) 依赖与配置整理（requirements、.env 核查）
3) 接入“出版度评分”与落盘（scores/，process_log 扩展）
4) 加强 PCT 提示模板与（可选）patch JSON→PCT 响应转换器
5) 模型切换到开源服务（vLLM/TGI），保持 OpenAI 兼容
6) 轨迹/报告导出与复现对齐
7) RL 数据导出与接口（DPO 配对、PPO 环境占位）
8) CLI 参数扩展与文档完善
9) 测试与验收（单元+端到端）
10) 监控与安全（资源、超时、回滚）

---

## 2. 逐步实施计划（每步可交付）

### Step 1 基线跑通与目录核对（1 天）
- 任务：
  - 使用现有 `.env`，运行一条完整流水线（建议 `fig_b/` 或 `fig_d/`），确认 `logs/review_runs/<run_id>/` 产物齐全；
  - 可选跑一次 `--review-loop --review-rounds 2` 验证 PCT 工作流（无评分）。
- 验收：
  - `process_log.json` 中包含 caption/selection/plot 三步成功记录；
  - 生成至少一个 `.png` 图像；
  - PCT 可拉起并保存 `pct_prompts/`、`pct_responses/`。

### Step 2 依赖与配置整理（0.5 天）
- 任务：
  - 收敛最小依赖清单（建议新增 `requirements.txt`，后续PR中添加）：
    - 必需：`requests pandas matplotlib seaborn pillow`
    - （评分指标）建议：`scipy scikit-image`（如需统计/视觉度量）
  - 核查 `.env`：`BASE_URL`/`API_KEY`/`MODEL_NAME`/`VISION_MODEL`/`LLM_TIMEOUT`/`LLM_MAX_OUTPUT_TOKENS`；演示可用占位。
- 验收：
  - 全流程在“离线/占位”模式通过（若无可用模型，可仅跑不调用LLM路径或使用小模型服务）。

### Step 3 接入“出版度评分”（2–3 天）
- 设计：渲染 `.png` 后调用评分钩子，输出 `scores/vN.json` 并扩展 `process_log.json`。
- 建议新增文件（独立目录，便于解耦）：
  - `reviewer/metrics.py`：客观指标（对比度、色盲安全、杂乱度、色彩丰富度、饱和度、tick 重叠率等）
  - `reviewer/score_vlm.py`：视觉 VLM 打分（结构化 JSON 子分，调用 OpenAI 兼容视觉模型）
  - `reviewer/reward.py`：汇总 `compute_publishability_reward(rubric, metrics, vlm) -> {S, B, level, subscores}`
  - `reviewer/rubric.json`：可配置阈值与权重（闸门、几何平均、级别红利、动作代价）
- 修改点（只改调用，不破坏现有逻辑）：
  - `review_loop.py`：在渲染 helper `.png` 后：
    1) 读取或生成 `meta`（若无则最小字段）
    2) `metrics = pack_metrics(img, meta)`
    3) `vlm = VisionReviewer.score(img)`（若模型不支持 image_url，自动降级为文本）
    4) `score = compute_publishability_reward(rubric, metrics, vlm)`
    5) 落盘 `run_dir/scores/v{round}.json`，并 `process_log.json` 追加一步
- 落盘示例（scores/v1.json）：
  ```json
  {
    "round": 1,
    "S": 0.71,
    "B": 0.68,
    "level": 2,
    "metrics": {"contrast": 0.83, "tick_overlap": 0.05, ...},
    "vlm": {"aesthetics": 0.66, "readability": 0.70, ...}
  }
  ```
- 验收：
  - 跑一轮审稿后生成 `scores/v1.json`，并且 `process_log.json` 有对应记录。

### Step 4 强化 PCT 模板与（可选）patch 转换器（1–2 天）
- 任务 A（首选）：
  - 优化 `pct_review/pct_L*.txt` 的“输出格式示例”，强调：
    - caption 仅做必要字段值更新（`caption_change`）；
    - 代码修改一律统一 diff（`plot_diffs`）；
    - 禁止“凭空新增结构/字段名”。
- 任务 B（可选）：
  - 新增 `pct_review/patch_translate.py`：
    - 输入：面向 Reviewer 的“最小 patch JSON”（如 `{font_pt:+2, colormap:cividis}`）
    - 输出：映射为 PCT 响应 `{caption_change:[...], plot_diffs:[...]}`
  - 在 `review_loop.py` 中支持两种输入：
    - 若返回是 patch JSON → translate → 再调用 `submit_response`
- 验收：
  - 新模板能引导 LLM 稳定输出 PCT 响应；
  - （可选）转换器把示例 patch JSON 转为统一 diff 成功应用。

### Step 5 替换为开源模型服务（1 天）
- 任务：
  - 使用 vLLM/TGI 拉起文本与视觉服务（Qwen/Llama 系列等）；
  - `.env`：`BASE_URL=http://localhost:8000/v1`，`API_KEY=dummy`，`MODEL_NAME=...`，`VISION_MODEL=...`；
  - 复测 caption/selection/plot 与 PCT 跑通；
- 兼容点：
  - `pct_review/llm_api.py` 已对常见差异做了兼容（温度字段、代码块、换行修复、图像）；
  - 若视觉端不支持 image_url，`review_loop.py` 有降级重试。

### Step 6 轨迹/报告导出（1 天）
- 任务：
  - 汇总 `pct_prompts/`、`pct_responses/`、`scores/`、`plot_outputs/`、`process_log.json`，生成 `report.json`（或 `report.md`）：
    - 每步 ΔS/ΔB、级别跃迁、重跑原因、失败/回滚说明、关键 patch 摘要；
  - 方便复现与论文复盘；
- 修改点：
  - `review_loop.py` 结束时汇总生成（不影响主逻辑）。
- 验收：
  - `report.json` 存在且字段完备。

### Step 7 RL 数据导出与接口（2 天）
- 任务：
  - 新增 `tools/export_rl_dataset.py`：
    - 从 `logs/review_runs/**/*` 抽取（图像、patch、scores），构造 DPO 偏好对 `{chosen, rejected}`；
    - 导出到 `outputs/rl_dataset/`；
  - 新增 `tools/export_ppo_episodes.py`：
    - 导出（观测、动作、奖励、终止）序列供 PPO/GRPO；
  - 文档说明与外部脚手架对接方式（不在本仓库实现训练）。
- 验收：
  - 形成最小可用 RL 数据集样本（数量可少，结构要正确）。

### Step 8 CLI 参数扩展与文档（0.5–1 天）
- 任务：
  - `pipeline.py` 增加开关：`--enable-scoring`（默认开）、`--score-rubric reviewer/rubric.json`、`--gate-level`；
  - `review_loop.py` 支持 `max_rounds`、`gate_level` 终止条件（当评分达到设定 Level 即停止）；
  - 在根目录新增 `README`（快速开始/命令示例/产物说明）。
- 验收：
  - 参数生效，帮助信息完善；基本使用文档齐全。

### Step 9 测试与验收（1–2 天）
- 单元测试（优先级）：
  - `pct_review/pct_tree_manager.py` 的 `_apply_unified_diff`、JSON 路径更新；
  - 评分聚合函数（rubric 门限/几何平均/红利计算）；
- 端到端冒烟：
  - 使用 `tests/stat_data.csv` + `tests/stat_spec.json` 作为轻量输入，复现：caption→selection→plot→PCT 1–2 轮→scores 落盘；
- 验收：
  - 所有关键单测通过；端到端产物齐全且无异常中断。

### Step 10 监控与安全（并行/持续）
- 资源控制：
  - LLM 请求超时（`.env: LLM_TIMEOUT`）与重试；
  - 评分计算与渲染的失败回退（记录并不中断整批流程）。
- 代码执行安全：
  - 生成 helper 的 `exec` 仍在受控作用域；失败信息采集与回滚流程明确；
- 合规：
  - `.env` 不入库；日志与图片可按需脱敏或清理脚本。

---

## 3. 文件改动清单（规划）

- 新增（建议）：
  - `reviewer/metrics.py`、`reviewer/score_vlm.py`、`reviewer/reward.py`、`reviewer/rubric.json`
  - `tools/export_rl_dataset.py`、`tools/export_ppo_episodes.py`
  - `requirements.txt`（后续PR）
- 修改：
  - `review_loop.py:1` 插入评分钩子与 `scores/` 落盘、`report.json` 汇总；
  - `pct_review/pct_L*.txt:1`（模板文案增强，强调最小修改与统一 diff）；
  - （可选）`pct_review/patch_translate.py` + `review_loop.py` 对接；
  - `pipeline.py:1` CLI 扩展（开关评分与 gate level）。

> 注：以上改动均为“向后兼容/可禁用”。未改变现有产物结构，仅增加新的落盘目录与日志记录。

---

## 4. 关键设计要点

- 统一 diff 仍是代码修改的“唯一事实来源”，确保可审计与可回滚；
- caption 变更仅允许“值替换”，禁止结构漂移；
- 评分为“提示/停止条件”的外设，不绑死在 PCT 节点逻辑上，避免循环依赖；
- RL 数据导出与训练解耦，保证本仓库始终可单独运行、可复现。

---

## 5. 里程碑与时间预估

- M1（第 1 周）：Step 1–4 完成，评分接入、模板强化，可产出 `scores/v*.json`；
- M2（第 2 周）：Step 5–7 完成，支持开源模型、轨迹/报告、RL 数据导出；
- M3（第 3 周）：Step 8–10 完成，CLI/文档/测试/稳定性加固。

---

## 6. 风险与对策

- 模型不支持图片：自动降级为文本评分；或切换到本地视觉模型；
- LLM 生成代码不稳定：已内置多次重试与报错上下文回馈；
- 评分耗时：指标/视觉评分可配置开关，支持异步或延迟执行（后续可优化）。

---

## 7. 验收标准（Done 定义）

- 在本地用开源推理服务跑通：生成图像、记录评分、完成 1–2 轮审改；
- 目录含：`scores/`、`pct_prompts/`、`pct_responses/`、`report.json`；
- 导出至少一个 DPO 偏好对与一个 PPO episode 样例；
- Readme 指南清晰，团队成员可独立复现。

---

## 8. 附录：与现有代码的映射

- 审稿循环：`review_loop.py:1`（接评分与报告）
- 审稿管理器：`pct_review/pct_tree_manager.py:1`（应用 caption_change/统一diff）
- LLM 封装（支持图片/容错）：`pct_review/llm_api.py:1`、`call_llm.py:1`
- 三个 Agent：`agents/*.py`（模板 `agents/templates/*.txt`）
- 数据与示例：`fig_b/`、`fig_d/`、`tests/`

> 执行顺序强依赖于上述文件；本计划保证只在必要位置插入，避免破坏现有主干路径。

