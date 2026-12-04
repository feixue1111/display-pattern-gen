# V1.4 交付说明 — Patch 逐像素 RGB 编辑

**日期**：2026-11-11
**版本**：1.6.0

---

## 0. 缺陷根因（与需求描述不一致）

需求 §0 说「patch 内容在实现上是单通道灰度（HxW 数组 + 单值输入）」。
**逐层核查后，这个描述只对了一部分。**

| 层 | 实际状态 | 是否限制 RGB |
|---|---|---|
| `Patch` 数据模型 | 已支持 `(h,w,3)`，`channels`/编解码/校验都有三通道分支 | 否 |
| `Patch.blank()` | V1.2 起已有 `red/green/blue` 参数 | 否 |
| `tile_patch()` / `_match_channels()` | RGB patch 在 rgb 画布下原样平铺 | 否 |
| `export/` | 三通道导出早就有 | 否 |
| **`PatchEditorDialog`** | **`_paint` 写 `(v,v,v)`；`_pick` 只读 `pixel[0]`** | **是** |
| `RuleTileForm` 手工编辑入口 | 只有一个 `value_edit` | 是 |

**真实根因**：数据与渲染链路本来就是 RGB 的，唯一断点在 **Patch 编辑器只能刷灰度**。
用户画不出 `(25,127,200)`，所以「1×1 patch + 三通道」只能靠改 json 实现。

---

## 1. 本次改动

### 编辑器 RGB 化（FR-P2）

`PatchCanvas` 增加 `_rgb` 三通道 brush：

- `set_rgb()` / `rgb()` 读写 brush
- `_brush_cell()` 按当前模式返回 `(r,g,b)` 或单值
- `_paint` / `_flood_fill` / `_draw_line` 写三通道
- `_pick` 读回三通道（原来是 `pixel[0]`）
- 通道隔离 `set_channel_isolation()`，仅影响显示

`PatchEditorDialog` 在 rgb 模式下显示：
- 三个 `ChannelRow`（滑块 + 数值 + HEX）
- 八个快捷色（黑白红绿蓝黄青品红）
- 通道隔离下拉

灰度模式分行原样保留。

### 1×1 快捷入口（FR-P7）

规律平铺面板新增「用当前颜色生成 1×1」按钮。
配合 `repeat` 即得到整幅纯色——这是本次的核心使用场景。

### 单色排布降级（FR-P4，Q2）

`ArrangementConfig.mono_channel`：`r` / `g` / `b` / `luma`，默认 `r`。
`render_arrangement()` 在 `spec.is_monochrome` 时先把逻辑图压成选中通道再展开。

改动前：`W` 子像素三通道权重都是 1.0，RGB patch 会**原样透传**（等于没有排布效果）。
改动后：按所选通道取值。`luma` 用 BT.601 整数权重（77/150/29/256），与合成器的灰度公式一致。

### 存储（FR-P7，Q4）

`PLAIN_ENCODING_LIMIT = 4096`（64×64）：
- ≤ 4096 格 → `"encoding": "plain"`，嵌套数组，可读可手改
- 更多 → 保持 `zlib+base64`

1×1 RGB patch 在工程文件里就是 `"pixels": [[[25,127,200]]]`。

### 灰度升级（Q3）

`Patch.promoted_to_rgb()`：加载时把 `(h,w)` 扩为 `(h,w,3)`，三通道复制。
编辑器与渲染器只面对一种数组形状。

---

## 2. Q1 × Q3 的冲突与解法

你选了：
- **Q1**：rgb patch + gray 画布 → 提示并自动升级为 rgb
- **Q3**：旧 gray patch 升级为 rgb

两者叠加会让**所有旧工程**加载后画布升成 rgb，导出从 8-bit 灰度 PNG 变成
24-bit RGB PNG，**AC-P11 的哈希一致性必然失败**。

**解法**：自动升级的触发条件改为「patch 含**非灰**像素」
（`patch_is_colour()`：任一像素 `r≠g` 或 `g≠b`）。

- 全 `r=g=b` 的 patch 视为灰度等价 → 不升级 → 旧工程输出逐字节不变 ✅
- 真正彩色的 patch → 升级画布 → 输出彩色 ✅

`_match_channels` 对 `r=g=b` 的 BT.601 加权结果精确等于 `v`，所以即使走灰度路径也不丢值。

---

## 3. 本次修复的缺陷

| # | 缺陷 | 根因 |
|---|---|---|
| 1 | **所有小 patch 的规律层无法渲染** | `_coerce_patch` 仍要求 `data` 字段，而小 patch 已改存 `pixels` |
| 2 | **明文路径跳过通道数校验** | `_from_plain` 未验证 `channels ∈ (1,3)`，坏工程能构造出 7 通道 patch |

第 1 条如果漏掉，会让 V1.4 把整个规律平铺功能弄挂——所有默认 8×8 patch 都走明文。

---

## 4. 验收结果

```
pytest        622 passed
ruff          All checks passed
mypy          Success: no issues found in 63 source files
AC-P1~P12     12/12 passed（docs/ac_results_v1.4.md）
AC-03/11~20   11/11 仍通过
AC-A1~A13     13/13 仍通过
```

核心场景（AC-P1）实测：

```
全图 2073600 个像素均为 (25,127,200) = True
```

GUI 实测（`tests/gui_v14_check.py`）：

```
grey patch: image ndim=2 value=128
1x1 button present: True
1x1 patch: (1, 1, 3)   1x1 pixel: [25, 127, 200]
canvas shape: (64, 96, 3)
pixel(0,0):   [25, 127, 200]
pixel(95,63): [25, 127, 200]
whole canvas uniform: True
has colour patch: True
```

---

## 5. 关于 AC-P8 的一处说明

AC-P8 第一次跑失败，读回 `[3, 1, 3]`。排查后确认**渲染正确**（`[1000,500,1023]`），
失败原因是 **Pillow 把 16-bit RGB PNG 当 8-bit 读**（`1000 = 0x03E8`，取高字节得 3）。

改为直接解析 PNG 的 IDAT 块验证 16-bit 采样值后通过。
这是测试工具的局限，不是程序缺陷——已在验收脚本中注明。

---

## 6. 未做（Non-goals 已遵守）

gain/gamma/色彩矩阵/白平衡/ICC、子像素域 patch 编辑、patch 相邻块渐变、
非矩形 patch、水印、导出格式范围、排布渲染与导出主流程重构 —— 均未触碰。
