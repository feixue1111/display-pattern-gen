# M5 收尾 + M6 交付说明

**日期**：2026-11-11
**版本**：1.4.0

---

## 1. 预设库（M5 收尾）

### 数据层 `app/io/presets_io.py`

| 能力 | 实现 |
|---|---|
| 发现 | 扫描内置目录 + 用户目录，同名时用户预设覆盖内置 |
| 保存 | 写入 `%LOCALAPPDATA%\DisplayPatternGen\presets\<kind>\` |
| 删除 | 仅限用户预设；内置预设拒绝并给出说明 |
| 导入 | 校验后复制进用户库 |
| 导出 | 复制到用户指定路径 |
| 校验 | 未知图案类型、未知参数都会被报告，不静默忽略 |

内置预设：**图案 20 个**、**排布 8 个**（随包分发，只读）。

### 界面 `app/ui/preset_dialog.py`

工具菜单 →「预设库…」：

- 图案 / 排布两类分页
- 列表显示名称 + 「内置」标记
- 详情区显示类型与参数摘要
- **应用** — 套到当前选中图层（保留混合模式与显隐）
- **保存当前图层…** — 存为自定义预设
- **导入… / 导出…** — JSON 文件交换
- **删除** — 仅用户预设可用

---

## 2. 中英双语（M6）

### 实现方式

代码内双词典（`i18n.py` 的 `ZH_CN` + `i18n_en.py` 的 `EN`），而非 Qt `.qm`。

**理由**：项目全部文本已集中在 `tr()`，双词典可被单元测试直接比对键集；
接入 `.qm` 需增加构建期 `lrelease` 步骤，对本项目收益不大。
如后续需要 `.ts/.qm`，`tr()` 是唯一改动入口。

### 覆盖度

| 项 | 数值 |
|---|---|
| 中文键 | 267 |
| 英文键 | 267 |
| 键集差异 | **0**（测试强制） |

测试还检查：
- 英文词典中不得残留中文字符（`lang.zh` 豁免——语言菜单惯例用母语显示）
- 任何键不得映射到空字符串
- 未知语言回退中文
- 未知键返回键名本身

### 切换

视图 → 语言 → 中文 / English，即时生效。

**回退顺序**：当前语言 → 中文 → 英文 → 键名。
翻译缺失时降级为可读文本，绝不出现空白控件。

---

## 3. 崩溃自动恢复（M6）

`app/utils/autosave.py`：

| 项 | 值 |
|---|---|
| 自动保存间隔 | **60 秒**（需求指定） |
| 草稿路径 | `%LOCALAPPDATA%\DisplayPatternGen\Cache\recovery_draft.json` |
| 元数据 | 工程名、保存时间、图层数、分辨率 |
| 过期阈值 | 7 天 |
| 触发清理 | 正常保存工程后删除草稿 |

启动时若发现草稿，弹窗显示：

```
未命名工程 · 1920×1080 · 1 个图层 · 2026-11-11 09:54:12
```

用户可选恢复或丢弃。

**设计取舍**：草稿与工程文件分离，永不覆盖用户工作。

---

## 4. 本阶段修复的缺陷

| # | 缺陷 | 根因 |
|---|---|---|
| 1 | **切换语言后所有面板塌陷为标题栏** | 重建用 `takeCentralWidget()` + `deleteLater()`，旧 splitter 延迟析构干扰新布局几何。改为同步销毁 + 冲刷删除队列 + 重建前丢弃旧面板引用 + 停止并重启定时器 |
| 2 | `presets_io` 在主窗口中被引用但未导入 | 缺失 import，运行期 `NameError` |
| 3 | `recovery.found` 字符串里的 `\n` 被写成真换行导致语法错误 | 生成脚本的转义层级问题 |

第 1 条是本次最重要的修复——它会让语言切换功能完全不可用（界面空白），
单靠内存状态检查发现不了（配置、图层都还在，只是布局塌了）。

---

## 5. 验证结果

```
pytest        529 passed
ruff          All checks passed
mypy          Success: no issues found in 60 source files
coverage      90%
AC-03/11~20   11/11 passed
```

GUI 实测（`tests/gui_m5_m6_check.py`）：

```
pattern presets: 20 (builtin=20)
arrangement presets: 8
layer before preset: type=solid
layer after preset 'checker_1px': type=checkerboard cell_w=1
after en: pattern.solid='Solid' edit.undo='Undo'
menu bar rebuilt, menus=5
after zh: pattern.solid='纯色'
window title: 显示测试图案生成器
draft written: True
draft detail: 未命名工程 · 1920×1080 · 1 个图层 · 2026-11-11 09:54:12
draft after discard: False
```

英文界面截图：`_smoke/gui_m6_english.png`（所有面板、参数、状态栏均为英文，
中文输入框内容正常显示）。

---

## 6. 未完成项

| 项 | 说明 |
|---|---|
| 灰阶阶梯专用面板 | 参数完备，界面仍是通用表单（M4 遗留） |
| Qt `.qm` 翻译文件 | 使用双词典替代 |
| 语言切换后图层选中项重置 | 重建控件树的副作用，见 README 已知限制 |
| Inno Setup 编译验证 | 本机未安装 Inno Setup 6（M7） |
| 干净机器验收 | 本机有 Python（M7） |
