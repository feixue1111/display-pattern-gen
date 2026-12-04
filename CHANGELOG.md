# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/).

## [1.9.1] — 2026-11-12

Gradient joins the per-channel colour family.

### Added

- `gradient` start/stop are now colours: `start_link` + `start_r/g/b`,
  `stop_link` + `stop_r/g/b`, ramped independently per channel for horizontal,
  vertical and radial gradients.  A ramp from (0,0,0) to (255,128,64) sweeps
  all three channels between those endpoints.
- `GradientForm` reuses the shared `RampPair`, so the panel matches the grey
  step wedge.

### Compatibility
- `*_link` defaults to true, so existing gradient projects render identically
  on both grey and RGB canvases (covered by tests).

## [1.9.0] — 2026-11-12

Per-channel colour for the two-tone patterns: bars, checkerboard and the grey
step wedge.

### Added

- Every grey value in these three patterns is now a colour:
  * `bars` / `checkerboard` — `a_link` + `a_r/a_g/a_b`, `b_link` + `b_r/b_g/b_b`;
  * `gray_steps` — `start_link` + `start_r/g/b`, `stop_link` + `stop_r/g/b`,
    with each channel ramped independently across the steps.
- `colour_params.py` resolves a colour from its channels plus grey shortcut
  and collapses to BT.601 grey for grey canvases, using the same weights as
  the compositor.
- `ui/colour_form.py` provides the shared `ColourPair` widget (grey shortcut,
  link toggle, three channel rows) and `ui/tone_forms.py` the three bespoke
  pattern forms, replacing the generic parameter form for these types.
- Labels distinguish channel A from channel B (值 A 的 R / 值 B 的 R).

### Changed
- A coloured pattern rendered on a grey canvas now collapses with the
  pipeline's own weights instead of dropping two channels.

### Compatibility
- Every new parameter defaults to its pre-V1.7 value (`*_link = True`), so an
  existing project renders byte-identically.  A test asserts this for all
  three patterns on both grey and RGB canvases.

## [1.8.3] — 2026-11-12

Window content: independent edit size, and the editor now opens for large blocks.

### Added

- **编辑尺寸 (edit size)** in the Window content group: the block you paint is
  no longer forced to match the window.  Set 2×2, enable tiling, and that rule
  fills the whole window — which is the "few pixels define the pattern" use
  case the feature is for.  `0` keeps the old behaviour (block = window).
- A hint line states what the block will fill: "编辑块 2×2 将按平铺规则铺满
  窗口 64×48".
- The editor reports when magnification was reduced: "画布较大，实际放大倍数已
  限制为 8×（仅影响显示）".

### Fixed

- **The content editor could not open for large windows.**  `refresh()` scaled
  the whole block by the zoom factor, so a 256×256 window produced a 4096×4096
  pixmap (~64 MB) on top of an undo snapshot of the same size.  The pixmap is
  now capped at 2048 px per side via an effective-zoom calculation, applied
  consistently to drawing, hit-testing and the grid.  A 256×256 block opens in
  ~13 ms at zoom 8.
- `_refresh_zoom_notice()` ran before the widget it updates existed, raising
  `AttributeError` on every editor open.

## [1.8.2] — 2026-11-12

Fixes the Window content editor being unreachable from the default mode.

### Fixed

- **"打开窗口内容编辑器" was hidden until the content mode was already
  `pixel_edit`.**  A user in the default `const` mode — the common starting
  point — saw no button at all, so per-pixel editing was undiscoverable.  The
  button is now always visible; opening the editor switches the mode to
  `pixel_edit` once any override exists, so the painted data cannot be stored
  and then silently ignored at render time.
- **Changing the content mode did nothing on screen.**  `mode_combo` was
  wired only to the generic change emitter; nothing re-evaluated which
  controls apply.  It now has its own handler that refreshes the panel.

### Changed
- The constant fill colour is computed in one place (`_fill_triple`) and used
  both to build the editor's starting block and to decide which pixels count
  as overrides, so the two can no longer disagree when R/G/B are unlinked.

### Added
- Two regression tests: the editor button is visible in both modes, and the
  fill triple honours the channel-link toggle.
- `tests/ui_editor_e2e.py` drives the real dialog: open → paint → accept →
  assert the override reaches the pipeline.

## [1.8.1] — 2026-11-12

Fixes the Window tiling entry point: the feature worked but was unreachable.

### Fixed

- **The "启用平铺" switch sat inside the panel it controlled.**  `_tile_box`
  starts hidden, and the switch lived in it, so the control needed to expand
  the group was itself hidden by the group.  Tiling could not be switched on
  from the UI at all, even though the renderer implemented it correctly.
  The switch now lives in the always-visible content group; only the rule
  controls collapse.

### Added

- An explanatory line under the switch stating what happens outside the
  window for the selected target ("tiles inside, layers below show
  outside" / "fills the whole frame").
- The tiling target combo is wider so "仅窗口内" is no longer elided.
- Four regression tests assert the switch, the rule controls and the channel
  rows are actually visible at each step, so this class of defect cannot
  return silently.

## [1.8.0] — 2026-11-12

V1.6: the Window pattern itself carries RGB content and can tile by rule.

### Root cause of the "V1.5 did not change Window" report

V1.5 delivered *window-scoped tiling on the rule layer* — a `rule_tile` could
be limited to a rectangle. It never touched `WindowPattern`, so the Window
pattern kept its pre-V1.5 shape: `x/y/w/h/value` plus a legacy rectangle list,
rendered through the generic parameter form. Both the data model and the UI
were missing, which is what the user observed.

### Added

**Window content model (FR-X1)**
- `content_mode`: `const` (one `(r,g,b)` fills the block) or `pixel_edit`
  (per-pixel overrides over that constant, window-relative coordinates).
- Independent `solid_r/g/b` with a `solid_link` shortcut kept from the old
  single-value input.
- `pixel_overrides` stored as readable `{"entries": {"x,y": [r,g,b]}}`.
- 1×1 windows are valid, which makes "fill the frame with one colour" a
  two-field operation.

**Tiling (FR-X3)**
- `tile_enabled`, `tile_target` (`canvas` / `window_only`, default the
  latter), `tile_origin`, and the full rule set. The renderer calls the very
  same `tile_patch()` the patch layer uses, so the two agree pixel for pixel
  (AC-X3, verified across six rule combinations).
- `window_only` exposes `coverage_mask()`, so outside the rectangle the layers
  below show through instead of being painted over.

**UI (FR-X4 — the piece V1.5 was missing)**
- `WindowForm`, registered through `PatternBase.custom_form`, replacing the
  generic form for the Window pattern. Contains geometry, content mode,
  grey/RGB channel rows, the editor entry point, and the tiling group.
- Reuses `rgb_forms.ChannelRow` and `patch_editor.PatchEditorDialog` by
  composition rather than duplicating them.

**Export**
- Nine manifest columns: content mode, w/h, const RGB, pixel count, tiling
  flag/target/origin/mode.

### Changed
- `schema_version` 4 → 5.  Every new Window field defaults to the pre-V1.6
  behaviour, so old Window layers render identically (AC-X12 / AC-X13).

### Fixed
- **Circular import**: `window.py` imported `rule_tile` at module level, which
  imports the pattern package that is still bootstrapping `window`.  The
  import is now deferred to call time.
- **The startup recovery prompt hung every headless run.**  `showEvent`
  scheduled a modal `QMessageBox` whenever an autosave draft existed; with
  nobody to click it the process waited forever.  The draft is now reported in
  the status bar and restored from Tools → 恢复自动保存的草稿, so automation
  and the packaged app both start cleanly.
- **A zero-sized window painted one pixel.**  The `w`/`h` minimum is now 1 so
  content blocks can exist, so the "draw nothing" guard moved into the
  rendering path to keep the old result byte-identical (AC-X13).
- `pixel_overrides` were decoded with the compressed reader while V1.6 writes
  the readable form; per-pixel content silently rendered as the base colour.

## [1.7.0] — 2026-11-11

V1.5: the rule-tile layer can be confined to window rectangles.

### Added

**Window scope (FR-W1 … FR-W4)**
- `tile_scope`: `"canvas"` (default, pre-V1.5 behaviour) or `"window"`.
- `tile_origin`: `"window"` restarts the pattern at each window's top-left
  corner; `"canvas"` keeps the global grid so the pattern slides as the window
  moves.
- Window sources: inline rectangles on the rule layer, or a reference to an
  existing Window layer (`window_source="layer"`).  A referenced Window layer
  becomes a pure template and is excluded from compositing.
- Multiple windows take the union; overlapping regions are painted once by the
  later window.
- Rectangles are clipped to the canvas; a fully-off-canvas or zero-size
  rectangle is dropped with a log message.
- Edge semantics reuse the existing index folding, so a non-divisible window
  wraps (repeat/mirror) or stretches (clamp_edge) with no unassigned pixels.

**Alpha-equivalent layering (FR-W5)**
- `PatternBase.coverage_mask()` returns an optional boolean mask; `composite()`
  blends only inside it.  Outside the mask a layer contributes nothing, so the
  layers below show through — the alpha-0 semantics the request asked for,
  without adding an alpha channel to the pipeline.

**UI and export (FR-W7)**
- Rule-layer form gained a "窗口作用域" group: scope, origin (with an
  explanatory line), source, layer id, x/y/w/h and the outside background
  colour.
- Manifest gained `tile_scope`, `window_ref`, `window_count`, `tile_origin`
  and `patch_mode`.

### Changed
- `schema_version` 3 → 4.  `tile_scope` defaults to `"canvas"`, so a v3
  project tiles exactly as before (AC-W8 / AC-W9 verified by hash).
- `tile_patch()` gained `origin_x` / `origin_y`, both defaulting to 0 — the
  canvas path is mathematically unchanged.

### Fixed
- **`tile_origin="canvas"` had no effect.**  The sub-image is generated in
  window-local coordinates, so passing zero phase made both origin modes
  identical.  The phase is now the window's absolute position for
  `"canvas"` and zero for `"window"`.
- A referenced Window layer painted its own fill over the tiled result; it is
  now treated as a template and skipped by the compositor.
- Resolved window rectangles were injected into layer params, where
  `coerce_params` silently dropped them.  They now travel through
  `PatternContext.resolved_windows`.

### Verification
- 650 tests, ruff and mypy clean across 64 files.
- AC-W1 … AC-W12: **12/12** (`docs/ac_results_v1.5.md`).
- AC-03/11–20, AC-A1–A13, AC-P1–P12 all still pass.

## [1.6.0] — 2026-11-11

V1.4: patches are RGB-editable end to end.

### Clarification on the reported defect

The request stated patch content was grey-only. Reading the code, the data
model, tiling engine and exporter were already channel-aware; the single
break was the **patch editor**, which wrote `(v, v, v)` on every stroke and
read only `pixel[0]` when picking. That is what made a `(25,127,200)` pixel
impossible to draw.

### Added

**Patch editor (FR-P2)**
- RGB brush: one `ChannelRow` per channel (slider + spin box + hex), plus
  eight quick colours. Hidden in grey mode, whose behaviour is unchanged.
- Paint, flood fill, line and picker all operate on three channels; the
  picker reads `(r, g, b)` back into the brush.
- Channel isolation view (All/R/G/B) for the magnified canvas — display only.
- Status readout shows `(r, g, b)` at the cursor.

**1×1 shortcut (FR-P7)**
- "用当前颜色生成 1×1" builds a 1×1 patch from the current colour, which with
  `repeat` is the shortest path to a uniform canvas.

**Monochrome layout rule (FR-P4)**
- `ArrangementConfig.mono_channel` (`r`/`g`/`b`/`luma`, default `r`).
  A `W`-only layout now collapses an RGB patch to the chosen plane instead of
  passing all three channels through unchanged.

**Storage (FR-P7)**
- Patches up to 4096 cells are written as readable nested arrays
  (`"encoding": "plain"`); larger ones keep the compressed form. A 1×1 RGB
  patch is now three numbers in the project file.

### Changed
- Grey patches are promoted to RGB at load (`Patch.promoted_to_rgb`), so the
  editor and renderer only ever see one array shape. Values replicate across
  channels, which leaves a grey canvas byte-identical (AC-P11).

### Notes on the two answers that interact
- Q1 (auto-upgrade to RGB) and Q3 (promote grey patches to RGB) would together
  force every legacy project into RGB mode and break AC-P11's hash
  requirement. The upgrade therefore only fires when a patch has channels
  that actually differ; an all-equal patch is treated as grey.

### Fixed
- `_coerce_patch` required a `data` field, so every small patch — now stored
  as `pixels` — would have failed to render.
- The plain encoding path skipped the channel-count validation the compressed
  path had.

## [1.5.1] — 2026-11-11

Rule-layer blank fill now supports independent R/G/B.

### Added
- `Patch.blank` accepts `red` / `green` / `blue`; any channel left out falls
  back to the grey `value`, so existing calls behave exactly as before.
- The rule-tile panel's "blank fill" row shows one value in grey mode and
  three channel inputs plus an R/G/B link toggle in RGB mode.
- The producer colour is persisted in the patch payload (`source_params`), so
  reopening a project restores the three spin boxes to what produced it.

### Fixed
- In RGB mode the rule-tile blank fill could only produce neutral grey: all
  three channels received the same value.

## [1.5.0] — 2026-11-11

V1.2: per-pixel RGB editing and independently settable solids.

### Added

**Per-pixel RGB override map (FR-C)**
- `app/core/pixel_overrides.py`: a sparse ``"x,y" -> (r,g,b)`` table applied
  **after** the layer stack is composited and **before** sub-pixel expansion.
  It is a function, not a layer, because a layer would be subject to blend
  modes and the requirement is an unconditional top-most replacement.
- `app/ui/rgb_editor.py`: canvas editor with brush (square, 1–64 px), flood
  fill, Bresenham line, three-channel colour picker and an eraser that drops
  an entry so the layers below show through again.  Live readout of cursor
  coordinate, pixel value and brush colour.
- Overrides merge bottom-up across multiple `pixel_edit` layers; an upper
  layer wins for the same coordinate.
- Out-of-bounds entries are preserved rather than discarded, so resizing the
  canvas restores them.

**Three-channel solid (FR-B)**
- `app/ui/rgb_forms.py`: `SolidRgbForm` with one slider + spin box + hex field
  per channel, an R/G/B link toggle, and red/green/blue/white/black quick
  presets scaled to the active bit depth.
- Grey mode keeps its single-value row and is labelled as such.

**Channel isolation preview (FR-D)**
- View → 通道隔离预览: All / R / G / B.  Isolated channels render as grey and
  the status bar states that export is unaffected.  Export always uses the
  full composite.

**Manifest**
- Two new columns: `pixel_edit_enabled`, `pixel_edit_count`.

### Changed
- `schema_version` 2 → 3.  Grey projects need no data rewrite: the new
  parameters default to disabled, so a v2 project renders identically.
- `solid` and `pixel_edit` gained bespoke forms via `PatternBase.custom_form`.
- `pixel_edit` layers that contribute only through the override map are
  skipped by the compositor; previously their background fill hid the layers
  underneath.

### Fixed
- **`select_row` did not load the layer form**, so applying a preset, moving
  a layer, generating a patch from an arrangement or resetting a rule layer
  all left the panel showing the previous layer's parameters.
- Malformed override keys (``"1,2,3"``) were rejected instead of taking the
  first two fields; ``parse_key`` now tolerates extra fields.
- `OverrideMap.decode` scrambled coordinates: slicing a ``(N, stride)`` byte
  matrix yields a non-contiguous view, so ``view("<i4")`` reinterpreted across
  row boundaries.  The two halves are now decoded separately.

### Note on FR-E
The request asked for a human-readable JSON override table; the user chose the
compressed base64 form instead, so a 100k-pixel map stays around 190 KB rather
than 2–3 MB.  Project files are therefore not hand-editable for overrides.
Recorded in README's known limitations.

### Verification
- 573 tests, coverage 89%, ruff and mypy clean across 63 files.
- AC-A1 … AC-A13: **13/13** (`docs/ac_results_v1.2.md`).
- AC-03 + AC-11 … AC-20 still pass.

## [1.4.0] — 2026-11-11

Preset library (M5 remainder), bilingual interface and crash-recovery
autosave (M6).

### Added

**Preset library (M5)**
- `app/io/presets_io.py`: discovery, save, delete, import and export for
  pattern and arrangement presets.  Built-ins ship inside the bundle read-only;
  user presets live under the per-user data directory and shadow built-ins by
  name.
- `PresetDialog`: browse either kind, preview the parameters, apply to the
  selected layer, save the current layer as a preset, import/export JSON, and
  delete user presets (built-ins are refused with an explanatory message).
- Presets are validated before use: unknown pattern types and unknown
  parameters are reported instead of silently ignored.
- Tools → 预设库… command.

**Bilingual interface (M6)**
- `app/ui/i18n_en.py`: a complete English catalogue mirroring all 267 Chinese
  entries.  A test asserts the two key sets are identical and that no English
  value contains stray Chinese text (`lang.zh` exempted, as language menus
  conventionally show each language in its own script).
- 视图 → 语言 submenu switches between 中文 and English.
- `tr()` now falls back Chinese → English → key, so a missing translation
  degrades to readable text rather than a blank widget.

**Crash-recovery autosave (M6)**
- `app/utils/autosave.py`: writes a draft to the user cache every 60 s, plus
  metadata describing the project.  On next start the draft is offered for
  recovery; declining discards it, and a successful real save removes it.
- Drafts older than 7 days are ignored so a long-abandoned session does not
  prompt forever.

### Fixed
- **Language switch collapsed every panel.**  The rebuild used
  `takeCentralWidget()` + `deleteLater()`, leaving the previous splitter alive
  long enough to break the new layout's geometry.  The old tree is now
  destroyed synchronously with a flushed delete queue, stale panel references
  are dropped before rebuilding, and the autosave/preview timers are stopped
  and restarted around the swap.
- `presets_io` was referenced in the main window without being imported.

### Verification
- 529 tests, coverage 90%, ruff and mypy clean across 60 files.
- GUI check confirms: 20 built-in pattern presets + 8 arrangement presets,
  preset application to a layer, full English rebuild, and autosave
  write/read/discard.

## [1.3.0] — 2026-11-11

Milestone M4: grey-level zone grids, full-canvas per-pixel editing and
project-wide undo/redo.

### Added

**Zone grid (FR-2 b)**
- New `gray_grid` pattern: divides the canvas into M×N cells, each with its
  own grey value, plus optional row/column increments so a whole dimension can
  be ramped without typing every value.
- Dedicated inline form with one input per cell (up to 16×16), a
  "fill all from first cell" button and a hint for larger grids.
- Cell edges are distributed with `linspace`, so a canvas that is not an exact
  multiple of the grid still assigns every pixel.

**Per-pixel editing (FR-2 d)**
- New `pixel_edit` pattern: a sparse paint map over a background fill.  Only
  edited coordinates are stored (zlib + base64), so a mostly untouched 4K
  canvas costs a few hundred bytes in the project file.
- `CanvasEditorDialog`: brush, flood fill, Bresenham line and colour picker on
  the full logical canvas, with exact coordinate and value readout.
- Painted points outside the canvas are preserved rather than dropped, so
  resizing the canvas restores them.

**Undo / redo (FR-7)**
- `UndoStack` with snapshot semantics, default depth **100** (requirement is
  ≥ 50), covering resolution, bit depth, colour mode, arrangement, every layer
  parameter, layer type/visibility/order and the pixel editor.
- Same-field edits within 0.8 s coalesce, so dragging a spinner does not fill
  the stack.
- 编辑 menu with `Ctrl+Z` / `Ctrl+Y`, toolbar buttons showing the action label.

### Changed
- `PatternBase.custom_form` gained `grid_form` and `pixel_form` options.
- `ParamType` gained `PIXELS` for flat integer lists.
- `LayerPanel` tracks the canvas size so the pixel editor opens at the right
  dimensions.

### Verification
- 493 tests pass, coverage 90%, ruff and mypy clean across 56 files.
- GUI check confirms 60 consecutive undo steps are reachable.

## [1.2.0] — 2026-11-10

Sub-pixel arrangement rendering (M3), which closes the last open acceptance
criteria from the original specification.

### Added

**Arrangement DSL (FR-3)**
- `ArrangementSpec` / `Subpixel` data model with `rect`, `circle` and
  `polygon` sub-pixel shapes, cell offsets and `row_parity` / `hex` stagger.
- Full validation that reports every problem at once, plus JSON import and
  export with UTF-8 and Chinese-path support.
- **8 built-in presets** (spec asks for >= 6): RGB stripe, BGR stripe, RGBW
  stripe, PenTile, Diamond, Delta/Triad, hex honeycomb, monochrome square.
  Each is also shipped as a JSON file under `assets/presets/arrangement/`.

**Renderer**
- `render_arrangement` expands a logical image onto the sub-pixel grid.  The
  supersample factor is authoritative (user decision Q3): the bitmap is
  always ``logical × s`` and the DSL cell scales uniformly onto it, which is
  what makes AC-03 exact.
- Weight-table construction maps declared sub-pixels onto output positions
  once per (spec, s) pair; rendering is a single fancy-index gather, so cost
  is O(W·H) regardless of cell complexity.
- Row offsets shift the whole cell — content and mask together — rather than
  recolouring pixels in place.
- `cell_patch` renders one cell as an RGB patch, powering FR-13.

**UI**
- New "③ 像素排列" panel: enable switch, preset picker, supersample spinner
  and a live output-size readout.
- `ArrangementDialog` with a magnified cell preview (>= 12 px per cell pixel),
  coordinate grid, per-sub-pixel labels and JSON import/export.
- Tool action "从当前排布生成 Patch" is now enabled: it seeds (or creates) a
  rule layer with a cell-sized patch matching the active arrangement.

**Pipeline**
- `render_project` applies the arrangement when enabled; `output_size` and
  the memory estimate already accounted for it.

### Changed
- `ArrangementConfig.supersample` accepts 1–8 rather than only 1/2/4.  The UI
  still offers quick picks, but AC-03 requires 3×, so the model must allow it.
- `effective_supersample` falls back to 1 for malformed values instead of
  raising inside `output_size()`.

### Fixed
- `hex_honeycomb` preset declared a sub-pixel outside its cell; corrected to
  a 4×4 cell with four non-overlapping polygons.
- Row offsets were applied to the mask index only, so a staggered layout
  recoloured pixels instead of moving them.
- A non-integer `supersample` in a hand-edited project crashed
  `output_size()` with a `TypeError`.

### Acceptance
- AC-03 and AC-18 now pass for real; the runner reports **11/11**.

## [1.1.0] — 2026-11-10

Rule-tile layers (V1.1), plus the M2 patterns and the M5 batch/manifest work
that V1.1 depends on.

### Added

**Rule tile layer (V1.1, FR-8 ~ FR-15)**
- New layer type `rule_tile` — a *patch* (small user-defined pixel block) is
  mapped across the whole canvas.  Registered as a regular pattern plugin, so
  ordering, visibility and the four blend modes come for free.
- Tiling modes: `repeat`, `mirror_x`, `mirror_y`, `mirror_xy`, `clamp_edge`.
- Offset modes: `none`, `row_parity`, `col_parity`, `hex`, `custom`.
- Per-patch scale (1–8×) and rotation (0/90/180/270°), both applied in the
  index fold so no scaled patch copy is ever materialised.
- Optional per-tile randomisation (grey jitter and positional jitter) keyed on
  the project seed plus a per-layer salt, making output independent of layer
  order.
- Patch content sources: blank fill, existing pattern generator, manual pixel
  editor, or image import with crop/scale choice.
- Dedicated patch editor: brush, flood fill, Bresenham line, colour picker,
  grid and coordinate/value readout, 100-step undo/redo.
- Seam guide overlay (view-only) and layer isolation preview.
- "Reset rule layer" toolbar action.
- `Patch` serialises pixels inline as base64, zlib-compressed when that
  actually helps; the array is authoritative so a project remains reproducible
  even if a pattern generator changes later.

**M2 patterns**
- `noise`: uniform and Gaussian, seeded, per-channel independence.
- `defects`: single-pixel and cross defects from coordinates or a seeded
  random count.
- `mura`: low-frequency non-uniformity from summed sinusoids with controllable
  spatial frequency.

**Batch export and manifest (M5)**
- `manifest.csv` with a stable 30-column schema, including the rule-layer
  columns required by FR-14 and a SHA-256 per file.
- Cartesian parameter sweeps (`expand_variants`) and `run_batch`, which
  records per-variant failures instead of aborting the whole run.

**Schema**
- `schema_version` bumped to 2 with an explicit v0→v1→v2 migration chain.
  Version 1 projects load unchanged; a version 2 project opened by a v1 build
  now fails with a readable message rather than an unknown-type crash.

### Changed
- `PatternContext` gained a `seed` field and a `derive_rng(salt)` helper.
- `PatternBase` gained a `custom_form` hook so a pattern can supply a bespoke
  UI instead of the auto-generated parameter form.
- Preview rendering no longer blocks on worker shutdown; a generation token
  discards stale results.

### Fixed
- `_row_offsets` applied `offset_x` to *every* row under `row_parity`, so both
  even and odd rows moved.  Only the odd rows should shift.
- Rule form's `set_values` re-emitted `valueChanged`, writing widget values
  back over the layer being loaded.
- Layer form container collapsed to a 1-pixel strip, making every control
  unreadable.
- **Worker threads crashed the process on shutdown.**  On PySide6 6.8.1.1
  (Windows, Python 3.12) a hand-managed `QThread` + `moveToThread` aborts in
  `Qt6Core.dll` with `c0000409` during interpreter teardown, even when joined.
  A three-line reproducer shows the same fault, so it is an environment defect
  rather than an application one; workers now use `QRunnable` with the global
  `QThreadPool`, which shuts down cleanly.
- Startup render was started inside `__init__`, racing with widget
  construction; it is now deferred to `showEvent`.
- Patch payloads smaller than the base64 overhead are stored uncompressed
  instead of growing by 33%.

### Known limitations
- FR-13 and AC-18 (sub-pixel domain tiling, "generate patch from arrangement")
  are deferred to M3: the sub-pixel arrangement renderer does not exist yet.
  The UI exposes the switch in a disabled state with an explanatory tooltip.
- Modes B (parametric) and C (statistical) of the mapping paradigms have data
  structures and dispatch points only.

## [0.1.0] — 2026-11-10

First milestone (M1). Skeleton, core pipeline, eight patterns, three export
formats and a working Windows package.

### Added

**Core**
- `ProjectConfig` data model with `schema_version`, validation that reports
  every problem at once (never crashes), and automatic migration from the
  pre-release schema.
- Bit-depth arithmetic for 8 / 10 / 12 / 16 bit: clamping, hex parsing,
  exact linear 8-bit quantisation, normalisation helpers.
- End-to-end render pipeline (`render_project`) shared by the GUI, the CLI
  and the tests, so preview and export can never drift apart.
- Memory guard rail: refuses configurations estimated above 1.5 GiB or an
  output edge above 16384 px, with a readable suggestion instead of an
  allocation failure.
- Layer compositor with `over` / `add` / `max` / `min` blending, evaluated on
  native integer values and clamped after each step.

**Patterns (plugin architecture)**
- `solid`, `gray_steps`, `checkerboard`, `bars`, `dot`, `window`,
  `color_bars`, `gradient`.
- Adding a pattern requires one new class plus one import; the parameter form,
  the serialiser and the CLI adapt automatically from `param_specs`.
- Grey-step wedge with linear / logarithmic / gamma distributions and
  horizontal / vertical / checkerboard layouts.
- Coordinate-list import from `.txt` and `.csv` (space, tab, comma and
  semicolon delimited; BOM-tolerant; reports the offending line number).

**Export**
- Hand-written deterministic PNG writer supporting **16-bit RGB**, which
  Pillow cannot produce. Emits only `IHDR`, `IDAT` and `IEND` — no `tEXt`,
  `tIME`, `pHYs` or `iCCP`.
- BMP writer for 8-bit greyscale (with palette) and 24-bit BGR, bottom-up
  rows, correct 4-byte row padding.
- JPEG writer with quality control and optional 4:4:4 subsampling.
- Filename templating with `{pattern}`, `{resolution}`, `{bitdepth}`,
  `{date}`, `{time}`, `{index}`, `{pag}`, `{seed}`; illegal characters
  sanitised and Windows reserved device names escaped.
- Downgrade planning: the UI is told in advance which conversions a format
  choice forces, so it can ask before writing.

**GUI (PySide6)**
- Main window with collapsible parameter panels, `QSplitter` layout, zoomable
  preview with pixel-accurate cursor readout and nearest-neighbour rendering.
- Rendering and export run on worker threads; the UI never blocks.
- 120 ms debounced live preview refresh.
- Gamma / EOTF preview toggle, visually marked as display-only.
- Chinese UI via an in-code catalogue; Qt's own dialogs follow the system
  locale.

**CLI**
- `python -m app --project X.json --check | --export | --dump` for batch
  processing and CI.

**Packaging**
- PyInstaller `onedir` spec with unused Qt modules excluded (142 MB bundle).
- `build_windows.bat` and `build_linux.sh`.
- Inno Setup script (`build/installer.iss`) for a start-menu / desktop
  shortcut installer with uninstall entry.

**Quality**
- 200 unit tests, 84% statement coverage on `core/` + `io/` + `utils/`.
- `ruff` clean, `mypy` clean across 40 source files.
- Rotating log at `%LOCALAPPDATA%\DisplayPatternGen\logs\app.log`
  capturing a parameter snapshot for every render and export.

### Fixed during development

- Checkerboard's top-left cell now uses `value_a` (it was inverted).
- Solid fill in RGB mode no longer ignores an explicitly set grey `value`.
- 16-bit values in BMP export are quantised to the full 8-bit range instead of
  being right-shifted, which previously left the top codes unreachable.
- `solid` parameters are now honoured in RGB mode when `value` is set but
  `r`/`g`/`b` are left at their defaults.
- `save_project` accepts a plain string path without raising `AttributeError`.
- Corrupt numeric fields in project files degrade to defaults instead of
  aborting the load.

### Known limitations

- Patterns 9–11 (noise, defect injection, Mura) land in M2.
- Sub-pixel arrangement rendering lands in M3; keep supersample at 1× for now.
- No undo/redo, no per-pixel editor (M4).
- No batch export or `manifest.csv` (M5).
- No `.qm` translation files, no crash-recovery autosave (M6).
- `installer.iss` has not been compiled — Inno Setup is not installed on the
  build machine.
