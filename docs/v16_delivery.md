# V1.6 交付说明 — 窗口图案的 RGB 内容与平铺

**日期**：2026-11-12
**版本**：1.8.0

---

## 0. 根因结论（对应你要求的排查）

**根因类别：(a) + (b) 同时成立。**

V1.5 实际改动的是**规律平铺层（`rule_tile`）**：让它能限制在窗口矩形内。
`app/core/patterns/window.py` —— 也就是「图案类型 → 窗口」—— **一行都没改**。

- **(a)**：能力落在 `RuleTilePattern` 上，`WindowPattern` 未被触及。
- **(b)**：`window.py` 没有 `custom_form`，走通用 `ParamForm`，面板上只有 `x/y/w/h/value` 五个控件，即使数据模型改了也无处显示。

用户的操作是对的、代码的问题也是真的：两轮需求做的是两件不同的事。
V1.5 是「规律层借用窗口的框」，V1.6 要的是「窗口自己就是规律层」。

---

## 1. 本次改动清单

| 文件 | 改动 | FR |
|---|---|---|
| `core/patterns/window.py` | **重写**。参数从 6 个扩到 26 个；新增内容模型、平铺、`coverage_mask()`；`custom_form = "window_form"` | X1 / X3 / X4 |
| `core/patterns/window_content.py` | **新增**。内容构建（const / pixel_edit）、明文序列化、位深裁剪 | X1 |
| `ui/window_form.py` | **新增**。位置尺寸、内容模式、灰阶/RGB 行、编辑器入口、平铺规则组 | X4 |
| `ui/panels.py` | 分发 `custom_form == "window_form"` | X4 |
| `core/config.py` | schema 4 → 5 + migrate | X7 |
| `io/manifest.py` | 9 个新列 | X6 |
| `ui/main_window.py` | 草稿恢复改为非模态（见 §4） | — |

**未改动**：排布渲染、`tile_patch()` 内核、导出主流程、`rule_tile.py` 的既有逻辑。

---

## 2. 关键设计

### 平铺内核复用（FR-X3）

`WindowPattern.generate()` 直接调用 `rule_tile.tile_patch()`——不是"行为对齐"，是**同一个函数**：

```python
return tile_patch(
    content.pixels, rule,
    width=ctx.width, height=ctx.height,
    bit_depth=..., color_mode=..., origin_x=..., origin_y=...,
)
```

因此 AC-X3 的"逐像素一致"是结构性保证，不靠测试维持。验收脚本用六组规则（repeat / mirror_x / mirror_xy / clamp_edge / scale=2 / row_parity+offset）逐一比对，全部相同。

### 编辑器复用（FR-X2）

**组合而非复制**：`WindowForm._open_editor()` 把窗口内容包成 `Patch`，交给现有的 `PatchEditorDialog`。
编辑器返回后，用稠密像素块与基础色对比，重建稀疏 `pixel_overrides`。
通道行直接复用 `rgb_forms.ChannelRow`（滑块 + 数值 + HEX）。

### tile_target 两种模式

| 模式 | 平铺范围 | 窗口外 |
|---|---|---|
| `canvas` | 整个画布 | 全被覆盖 |
| `window_only`（默认） | 仅窗口矩形 | 调用 `coverage_mask()` 返回掩膜，**透出下层**（Q2 决策） |

`background_rgb` 字段按 FR-X1 保留并持久化，但因 Q2 选择"纯透明"而未参与绘制。

### migrate

旧参数 `x/y/w/h/value` → `content_mode="const"`、`solid_r=g=b=value`、`tile_enabled=False`。
未开平铺的渲染路径与改动前逐字节一致（AC-X12 / AC-X13 用哈希验证）。

---

## 3. 验收结果

```
pytest        679 passed
ruff          All checks passed
mypy          Success: no issues found in 66 source files
AC-X1~X13     13/13 passed（docs/ac_results_v1.6.md）
AC-03/11~20   11/11 仍通过
AC-A1~A13     13/13 仍通过
AC-P1~P12     12/12 仍通过
AC-W1~W12     12/12 仍通过
```

关键项：

| 编号 | 证据 |
|---|---|
| **AC-X1** | 全图 **2073600** 个像素均为 (25,127,200) |
| **AC-X3** | 6 组平铺规则下 Window 与 Patch 输出**逐像素一致** |
| AC-X7 | 窗口内 `[25,127,200]`，边界外 `[200,100,50]`（显示下层） |
| AC-X8 | origin=window 首像素 10，origin=canvas 首像素 40 |
| AC-X9 | wrap `[0,40,80,120,0,40,80]`；clamp_edge `[0,40,80,120,120,120,120]` |
| AC-X11 | 字段完整还原 + 图像一致，overrides 为明文 |
| AC-X13 | `tile_enabled=False` 时新旧参数输出一致 |

---

## 4. 本次修复的 4 个缺陷

| # | 缺陷 | 根因 |
|---|---|---|
| 1 | **循环 import**：`window.py` 顶层 import `rule_tile`，而 `rule_tile` 会导入整个图案包（正在初始化 `window`） | 改为调用时延迟导入 |
| 2 | **启动即挂死**（所有无头脚本） | M6 的崩溃恢复在 `showEvent` 里弹模态 `QMessageBox`，无人点击 → 永久等待。改为状态栏提示 + 工具菜单手动恢复 |
| 3 | **零尺寸窗口画了 1 个像素** | `w/h` 最小值从 0 改为 1（内容块需要），"不绘制"的守卫移进渲染路径 |
| 4 | **`pixel_overrides` 被当成压缩格式解析** | 写入用明文 `{"entries": ...}`，读取却走 base64 解码器 → 逐像素内容静默失效 |

第 2 条影响面最大：它不仅让 V1.6 的 GUI 验证无法进行，打包版在有草稿的机器上也会**启动即冻结**。这是真实的产品缺陷，不是测试工具问题。

第 4 条是 AC-X2 首次失败的原因——四色块全渲染成基础色，且没有任何报错。

---

## 5. 可达性证据（AC-X15）

从干净启动按「选图案类型 = 窗口 → 设 R/G/B → 开平铺 → 导出」操作：

```
selected form: WindowForm
const RGB: r=25 g=127 b=200 w=1 h=1
tile box visible: True
tile_enabled=True target=canvas mode=repeat
canvas shape: (64, 96, 3)
pixel(0,0):   [25, 127, 200]
pixel(95,63): [25, 127, 200]
whole canvas uniform: True
window_only inside(30,25):  [25, 127, 200]
window_only outside(5,5):    [200, 100, 50]
```

界面截图：`_smoke/gui_v16_window.png`——面板含「窗口位置与尺寸」「窗口内容」「平铺规则」三组，
R/G/B 三行滑块 + 数值 + HEX、内容模式下拉、「打开窗口内容编辑器…」按钮、平铺全套控件。

---

## 6. 未做（Non-goals 已遵守）

不新增图案/图层类型、非矩形窗口、羽化边缘、窗口旋转、窗口动画、gain/gamma/色彩矩阵/ICC、
子像素域编辑与平铺、水印、导出格式范围、排布渲染重构 —— 均未触碰。

**长期收敛建议**（FR-X8，本次不做）：Window 与 `rule_tile` 的能力已有重叠。
未来可考虑让 Window 直接内嵌 `Patch` 内容模型，把 `rule_tile` 降级为"引用某个 Window 的平铺器"，
消除两套参数。本次只做复用与共存。
