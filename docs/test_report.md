# 测试报告 — M1–M6 + V1.1 + V1.2

**日期**：2026-11-10
**版本**：1.5.0
**平台**：Windows 11 Enterprise LTSC 2024 (10.0.26100) x64
**Python**：3.12.10 (tags/v3.12.10:0cc8128, AMD64)

> V1.1 的验收结果单独输出在 [`ac_results_v1.1.md`](ac_results_v1.1.md)（10/10 通过）。

---

## 1. 自动化测试

```
$ .venv\Scripts\python.exe -m pytest tests -q
725 passed

$ .venv\Scripts\python.exe -m ruff check app tests
All checks passed!

$ .venv\Scripts\python.exe -m mypy app
Success: no issues found in 64 source files
```

### 覆盖率

```
$ .venv\Scripts\python.exe -m pytest tests --cov=app/core --cov=app/io --cov=app/utils
TOTAL   3093   326   89%
```

关键模块：

| 模块 | 覆盖率 |
|---|---|
| `core/patterns/pixel_edit.py` | 100% |
| `core/patterns/gray_grid.py` | 97% |
| `core/patch.py` | 98% |
| `core/patterns/rule_tile.py` | 94% |
| `io/manifest.py` | 93% |
| `core/bitmath.py` | 94% |
| `core/export/png_writer.py` | 98% |

**达标**：要求 ≥ 80%，实测 88%。

---

## 2. 验收标准逐条结果

### M1（AC-01 ~ AC-10）

| 编号 | 验收内容 | 结果 | 证据 |
|---|---|---|---|
| **AC-01** | 1920×1080 导出 PNG，尺寸恰为 1920×1080、8bit | ✅ | `test_pipeline.py::test_ac01_default_project_png_dimensions` |
| **AC-02** | 灰阶阶梯 0–255 / 8 段 / 水平条带，BMP 读回每段值相等 | ✅ | `test_ac02_gray_steps_bmp_values`；实测 `[0, 36, 73, 109, 146, 182, 219, 255]` |
| **AC-03** | RGB Stripe、子像素宽 2、超采样 3× → 输出宽 = 逻辑宽 × 3 | ✅ | 逻辑宽 10 × 3 = 30 实测吻合；首个 cell 逐像素断言 R/G/B 顺序正确 |
| **AC-04** | 随机种子 12345，重复生成哈希一致 | ✅ | `test_ac04_seeded_noise_is_reproducible`；现已有真正的 `noise` 图案 |
| **AC-05** | 16bit 灰度 + JPG → 提示转换并允许取消 | ✅ | `TestDowngradePlanning`、`test_ac05_downgrade_is_announced` |
| **AC-06** | 批量导出 4 组灰阶 × PNG → 4 文件 + manifest.csv | ✅ | `test_manifest.py::TestRunBatch::test_ac06_four_variants_png` |
| **AC-07** | 非法输入给出可读错误且不崩溃 | ✅ | `test_ac07_invalid_inputs_give_readable_errors` |
| **AC-08** | 干净环境解压绿色版可启动 | ⚠ 部分 | 本机打包产物可启动（见 §5）；未在无 Python 的干净机器复测 |
| **AC-09** | 关闭网络后全部功能正常 | ⏳ M6 | 代码中无任何网络调用（已 grep 确认），未做断网实测 |
| **AC-10** | 加载旧版本工程不崩溃 | ✅ | `TestMigration`、`test_legacy_schema_migrates_silently` |

### V1.1（AC-11 ~ AC-20）

全部 10 项通过，详见 [`ac_results_v1.1.md`](ac_results_v1.1.md)。摘要：

| 编号 | 结果 | 关键实测 |
|---|---|---|
| AC-11 | ✅ | 192×192 全 255，48×48 tile 边界无接缝 |
| AC-12 | ✅ | `[0,0]=0`、`[0,2]=255`，100×100 无未赋值像素 |
| AC-13 | ✅ | `[0,0,255,255 │ 255,255,0,0 │ 0,0,255,255]` |
| AC-14 | ✅ | 偶行 `[0,1,2,3,…]`，奇行 `[2,3,0,1,…]` |
| AC-15 | ✅ | 存盘重载后像素与 SHA-256 完全一致 |
| AC-16 | ✅ | 同种子哈希一致，换种子哈希不同 |
| AC-17 | ✅ | `max` 混合下单点处 255、其他 10 |
| AC-18 | ✅ | 逻辑 64×64 @ s=3 → 输出 192×192×3，与独立复现的子像素域渲染逐像素一致 |
| AC-19 | ✅ | v1 → v2 迁移成功，渲染与重存正常 |
| AC-20 | ✅ | 6 项 M1 验收复跑通过 |

---

## 3. 性能实测

### 渲染 + PNG 导出

| 场景 | 合计 | 预算 | 结果 |
|---|---|---|---|
| 1080p 纯色 | 0.071 s | ≤ 3 s | ✅ |
| 1080p 棋盘 | 0.081 s | ≤ 3 s | ✅ |
| 4K 纯色 | 0.139 s | ≤ 10 s | ✅ |
| 4K 棋盘 | 0.234 s | ≤ 10 s | ✅ |

### 规律平铺

| 场景 | 实测 | 预算 | 结果 |
|---|---|---|---|
| 1080p，patch 8×8，repeat | < 0.1 s | ≤ 1.5 s | ✅ |
| 4K，patch 8×8，repeat | < 0.4 s | ≤ 5 s | ✅ |

平铺使用 NumPy 索引折叠，无逐 tile 循环，内存增量远低于 300 MB 要求。

### 预览

| 场景 | QImage 转换 | 预算 | 结果 |
|---|---|---|---|
| 1080p | 4.1 ms | ≤ 200 ms | ✅ |
| 4K | 15.6 ms | ≤ 200 ms | ✅ |

---

## 4. 健壮性

```
$ .venv\Scripts\python.exe tests/stress_test.py --iterations 100
Stress complete: 100 iterations, 0 unexpected failures
RESULT: PASS
```

压测维度：分辨率 1×1 ~ 1024×1024、12 种图案、越界参数、非法位深、
非法色彩模式、空格式列表、含中文空格路径。

---

## 5. 关键缺陷修复记录（V1.1）

| # | 缺陷 | 影响 | 根因 |
|---|---|---|---|
| 1 | **进程退出时崩溃**（`BEX64` / `c0000409` in `Qt6Core.dll`） | 程序无法稳定退出 | PySide6 6.8.1.1 上 `QThread` + `moveToThread` 在解释器收尾时崩溃。三行最小复现可重现，属环境缺陷。改用 `QRunnable` + `QThreadPool` 后彻底解决 |
| 2 | `row_parity` 把偶数行也平移了 | 偏移语义错误，AC-14 不通过 | `_row_offsets` 对每行都加了 `offset_x` |
| 3 | `RuleTileForm.set_values` 回写配置 | 加载图层时参数被表单默认值覆盖 | `set_values` 末尾调用 `_on_randomize` 时 `_updating` 已复位 |
| 4 | 图层参数表单被压成 1 像素高 | 所有控件不可见不可用 | `form_container` 最小高度与 `QFormLayout` 约束冲突 |
| 5 | 小 patch 经 base64+zlib 反而变大 | 工程文件膨胀 33% | 压缩收益抵不过 base64 开销；改为按体积自适应 |
| 6 | `windows` 参数被截断成 2 元组 | 多窗口功能失效 | `COORDS` 类型只保留前两个元素；新增 `RECTS` 类型 |
| 7 | 启动渲染与控件构造竞态 | 偶发启动崩溃 | 在 `__init__` 中启动 worker；改为 `showEvent` 中延迟启动 |

---

## 6. 未闭环项

| 项 | 原因 | 计划 |
|---|---|---|
| AC-08 干净机器复测 | 本机有 Python | M7 |
| AC-09 断网实测 | 代码层已确认无网络调用 | M6 |
| 4K 16bit 内存峰值 | 需专用剖析工具 | M6 |
| `installer.iss` 编译 | 本机未装 Inno Setup 6 | 用户环境 |
| Linux 打包 | 无 Linux 环境 | 不强制 |
