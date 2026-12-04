# V1.5 交付说明 — 窗口作用域平铺

**日期**：2026-11-11
**版本**：1.7.0

---

## 0. 实现的语义

按**语义 A**：「窗口是作用域容器」——**窗口决定在哪里画**。

语义 B（窗口本身作为平铺单元）只在 `WindowSpec` 的 docstring 里留了扩展点，
未实现、无 UI，符合 Non-goals。

---

## 1. 核心设计

### 相位原点（FR-W3）

平铺在窗口子区域上生成，子图索引 0 对应窗口左上角。因此：

| 模式 | 传给 `tile_patch` 的相位 | 效果 |
|---|---|---|
| `window` | `(0, 0)` | 图案从窗口角落重启，移窗即移图 |
| `canvas` | `(rect.x, rect.y)` | 图案固定于画布，移窗时图案滑动 |

`tile_patch()` 新增 `origin_x` / `origin_y` 两个参数，**默认 0**，
数学上与升级前完全等价——现有 60+ 个 patch 测试就是回归保证。

### 窗口外像素（FR-W5）

你要求「区域外不参与混合（alpha=0）」，但 `_blend()` 没有 alpha 通道。

实现：`PatternBase.coverage_mask()` 返回可选布尔掩膜（默认 `None` = 全画布），
`composite()` 只在掩膜内 blend：

```python
if mask is None:
    result = _blend(result, image, layer.blend, bit_depth)
else:
    blended = _blend(result, image, layer.blend, bit_depth)
    result[mask] = blended[mask]
```

掩膜外 `result` 保持原值 → 下层图层正常显示。这就是 alpha=0 的等价实现。

### 多窗口（FR-W4 / Q4）

每个窗口独立平铺（各自相位），按并集写入，后写的窗口覆盖先写的。
重叠区不会被"叠加两次"——同一份内容最后只落一次像素值。

### 引用的窗口图层

`window_source="layer"` 时，被引用图层**只作为矩形模板**，被合成器跳过。
否则它自己的 `value` 填充会盖住平铺结果。

---

## 2. 本次修复的 3 个缺陷

| # | 缺陷 | 根因 |
|---|---|---|
| 1 | **`tile_origin="canvas"` 完全无效** | 子图在窗口局部坐标生成，传 0 相位使两种模式结果相同。改为 canvas 模式传窗口绝对位置 |
| 2 | **被引用的窗口图层盖住平铺结果** | 它作为普通图层参与合成。改为识别为模板并排除 |
| 3 | **解析出的窗口矩形被静默丢弃** | 注入到 layer params 后被 `coerce_params` 过滤。改走 `PatternContext.resolved_windows` |

第 1 条是我自己实现的逻辑错误——初版把两种模式的参数写反了，
用「同一 patch 在 (4,4) 与 (5,5) 两个位置的行序列」比对才发现。

---

## 3. 验收结果

```
pytest        650 passed
ruff          All checks passed
mypy          Success: no issues found in 64 source files
AC-W1~W12     12/12 passed（docs/ac_results_v1.5.md）
AC-03/11~20   11/11 仍通过
AC-A1~A13     13/13 仍通过
AC-P1~P12     12/12 仍通过
```

关键项实测：

| 编号 | 证据 |
|---|---|
| AC-W1 | 窗口内 64 像素全对；窗口外全背景；边界 (3,4)/(12,4) 为背景 |
| AC-W2 | 窗口 (4,4)→patch(0,0)，(5,4)→patch(1,0)，(8,4) 回到 patch(0,0) |
| AC-W3 | 偶窗口行 `[10,20,10,20,10,20]`，奇窗口行 `[40,30,40,30,40,30]` |
| AC-W7 | 窗口内 `[1,2,3]`，窗口外显示下层 `[200,100,50]` |
| AC-W8 | canvas 作用域与加默认字段后哈希一致 |

GUI 实测（`tests/gui_v15_check.py`）：

```
window box visible at canvas scope: False
window box visible at window scope: True
inside(30,25):  [25, 127, 200]
outside(19,25): [0, 0, 0]
window uniform: True
with lower layer, outside(19,25): [200, 100, 50]
with lower layer, inside(30,25):  [25, 127, 200]
```

---

## 4. 性能

| 场景 | 实测 | 要求 |
|---|---|---|
| 1080p 单窗口 patch 8×8 | < 3 s | ≤ 3 s |
| 4K 单窗口 patch 8×8 | < 8 s | ≤ 8 s |

平铺只对窗口子区域做切片运算，无逐 tile 循环。

---

## 5. 未做（Non-goals 已遵守）

语义 B 的 UI 与实现、非矩形窗口、羽化边缘、窗口旋转、窗口内渐变、
gain/gamma/色彩矩阵/ICC、子像素域窗口作用域、导出格式与主流程重构 —— 均未触碰。

Q5（窗口内平铺 + 窗口外变暗的对比模式）按你的默认选择未实现。
