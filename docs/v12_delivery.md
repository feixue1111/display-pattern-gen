# V1.2 交付说明 — 逐像素 RGB 独立可调

**日期**：2026-11-11
**版本**：1.5.0

---

## 0. 与需求描述的三处偏差（先说明）

动手前读代码发现需求 §0 的现状描述与仓库实际不完全一致：

| 需求描述 | 实际 |
|---|---|
| 「RGB 模式下三个通道耦合」 | 核心层 **早已支持** `solid` 的 r/g/b 独立填充；缺的是 UI |
| 「纯色只能给一个统一值」 | 同上，缺的是三通道面板 |
| 「migrate 时用原有 gray_value」 | `ProjectConfig` 从未有过 `gray_value` 字段 |

已就最后一条与你确认：迁移数据源改用 `solid` 图层的 `value`。实际实现中发现连迁移都不需要——灰度工程的既有参数完全不变，`pixel_edit` 的新参数默认关闭，加载即等价。

---

## 1. 数据形态

画布在 rgb 模式下是 `H×W×3` 的 `uint16` 数组，三通道始终并存（`composite.py` 早已如此）。
不存在「三张灰度图临时合并」的过渡形态。

---

## 2. overrides 的应用位置（本次核心设计）

```
图层栈 → composite() → H×W×3 逻辑图 → apply_overrides() → ArrangementRenderer → 导出
                                          ↑
                              逐像素 RGB 覆盖表（唯一入口）
```

**为什么是函数而不是图层**：作为图层它会参与混合模式（`add`/`max` 会把 overrides 和其它层混起来），
而需求要求的是「最顶层覆盖」。做成 `render_logical()` 的最后一步才精确表达这个语义。

对应地在 `composite.py` 里加了 `_is_override_only()`：只贡献 override 的 `pixel_edit` 图层
**跳过合成**，否则它的背景填充会盖住下方图层。

---

## 3. 实现清单

### 纯色三通道（标准 B）

- `app/ui/rgb_forms.py::SolidRgbForm`
- 每通道三件套：滑块 + 数值框 + 十六进制输入（`0xFF`）
- R/G/B 同步开关（默认开）
- 快捷色：红/绿/蓝/白/黑，按位深换算
- 灰度模式显示单值行并标注「三通道取同一值」

### 逐像素 RGB 编辑（标准 A）

- `app/core/pixel_overrides.py`：`OverrideMap`（解析/编解码/应用/统计）
- `app/ui/rgb_editor.py`：`RgbOverrideDialog` + `OverrideCanvas`
- 工具：画笔（方形 1–64 px）、填充、直线（Bresenham）、取色、橡皮/还原
- 实时显示：光标坐标、像素值、brush 值、已编辑像素数
- 多图层时自下而上合并，上层覆盖下层

### 通道隔离预览

视图 → 通道隔离预览 → 全部 / R / G / B。
隔离时以灰度显示单通道，状态栏提示「隔离预览，导出不受影响」。
导出路径完全不经过隔离逻辑。

### manifest 扩展

新增 `pixel_edit_enabled`、`pixel_edit_count` 两列。

---

## 4. 本次修复的缺陷

| # | 缺陷 | 根因 |
|---|---|---|
| 1 | **`OverrideMap.decode` 坐标错乱** | 对 `(N, stride)` 字节矩阵做行切片得到非连续视图，`view("<i4")` 跨行重解释。改为两半各自解码 |
| 2 | **`select_row` 不加载图层表单** | 应用预设 / 移动图层 / 从排布生成 Patch / 重置规律层后，面板仍显示上一个图层的参数 |
| 3 | **`enabled=False` 的 pixel_edit 图层仍覆盖下方** | 它输出 background 填充；改为无 overrides 且无 paint 时跳过合成 |
| 4 | **`parse_key("1,2,3")` 返回 None** | 只按单个逗号 partition；改为 split 后取前两段 |
| 5 | RGB 面板控件重叠 | 面板宽度不足 + 表单无最小高度 |

第 2 条是本次最有价值的发现——它同时修复了 V1.1 和 M5 遗留的四处隐性 bug。

---

## 5. 验收结果

```
pytest        573 passed
ruff          All checks passed
mypy          Success: no issues found in 63 source files
coverage      89%（pixel_overrides.py 85%）
AC-A1~A13     13/13 passed（docs/ac_results_v1.2.md）
AC-03/11~20   11/11 仍通过（无回归）
```

GUI 实测（`tests/gui_v12_check.py`）：

```
solid form type: SolidRgbForm
solid values: r=255 g=0 b=0
solid render: shape=(48, 64, 3) pixel00=[255, 0, 0]
pixel form type: RgbBrushForm
pixel form enabled=True count=17
(5,5)=[200, 100, 50] expect [200, 100, 50]
(6,5)=[255, 0, 0]    expect [255, 0, 0]
(10,10)=[0, 255, 0]  expect [0, 255, 0]
(13,13)=[0, 255, 0]  expect [0, 255, 0]
(14,14)=[255, 0, 0]  expect [255, 0, 0]
isolation R/G/B: 状态栏显示「隔离预览，导出不受影响」
```

---

## 6. 与 FR-E 的冲突（已按你的决策执行）

FR-E 原文要求 overrides 以可读 JSON 存储、不要 base64。
你选择了继续 base64+zlib，理由是体积（10 万像素 190 KB vs 2–3 MB）。

**后果**：工程文件中的 override 表不可手工编辑，只能通过编辑器修改。
已写入 README 已知限制第 7 条。

AC-A10 只要求「数量与抽样内容一致 + 导出哈希一致」，base64 方案满足。

---

## 7. 未做（Non-goals 已遵守）

gain / gamma / 色彩矩阵 / 白平衡 / ICC、W 模式、CMY/HSV、子像素级编辑、
混合模式扩展、规律平铺层改动、水印 —— 均未触碰。
