"""Pattern generator plugin framework.

Adding a pattern is exactly two steps:

1. Create a module under ``app/core/patterns/``.
2. Decorate the class with ``@register_pattern``.

No UI code, no serialiser and no registry table needs to change: the UI
builds its parameter form from ``param_specs`` and the project serialiser
stores ``params`` as an opaque dict.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt

from app.core.bitmath import max_value
from app.utils.errors import PatternError


class ParamType(str, Enum):
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    CHOICE = "choice"
    COLOR = "color"
    TEXT = "text"
    COORDS = "coords"
    #: List of 4-tuples (x, y, w, h), used by the multi-window pattern.
    RECTS = "rects"
    #: A :class:`~app.core.patch.Patch` payload, edited through its own dialog.
    PATCH = "patch"
    #: A flat list of integers (grid cell values), edited in a bespoke form.
    PIXELS = "pixels"
    #: A per-pixel RGB override map, edited through the RGB brush form.
    OVERRIDES = "overrides"


@dataclass(frozen=True)
class ParamSpec:
    """Declarative parameter description used to build the UI automatically."""

    key: str
    label: str  # i18n key
    kind: ParamType
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[tuple[str, str], ...] = ()  # (value, i18n label)
    tooltip: str = ""
    #: For INT parameters, interpret the bound as "max grey for bit depth".
    max_is_bitdepth: bool = False


@dataclass(frozen=True)
class PatternContext:
    """Everything a generator needs, including the seeded RNG.

    ``rng`` is the shared stream consumed in layer order.  Generators that
    must stay independent of layer ordering (noise, rule tiling) use
    :meth:`derive_rng`, which is keyed on ``seed`` plus a salt instead.
    """

    width: int
    height: int
    bit_depth: int
    color_mode: str
    rng: np.random.Generator
    seed: int = 0
    #: Rectangles resolved from a referenced Window layer (V1.5).  Supplied by
    #: the pipeline because a pattern cannot see the rest of the layer stack.
    resolved_windows: tuple[tuple[int, int, int, int], ...] = ()

    @property
    def top_value(self) -> int:
        return max_value(self.bit_depth)

    @property
    def is_rgb(self) -> bool:
        return self.color_mode == "rgb"

    def derive_rng(self, salt: int) -> np.random.Generator:
        """An independent generator keyed on (project seed, salt).

        Using this instead of ``rng`` means the generated values depend only
        on the project's random seed and the layer's own salt, never on where
        the layer sits in the stack.
        """
        return np.random.default_rng([int(self.seed) & 0xFFFFFFFF, int(salt)])

    def empty(self) -> npt.NDArray[np.uint16]:
        """A zero-filled image of the right shape and dtype."""
        if self.is_rgb:
            return np.zeros((self.height, self.width, 3), dtype=np.uint16)
        return np.zeros((self.height, self.width), dtype=np.uint16)


class PatternBase(ABC):
    """Base class for all pattern generators.

    Instances are created with their parameter dict already coerced:
    ``pattern = SomePattern(params)``.  The coerced params are available as
    ``self.params``.
    """

    type_id: ClassVar[str]
    display_name: ClassVar[str]  # i18n key, e.g. "pattern.solid"
    param_specs: ClassVar[tuple[ParamSpec, ...]] = ()
    #: Not offered in the layer-type dropdown (used for internal layers).
    hidden: ClassVar[bool] = False
    #: When set, the UI instantiates a bespoke form module instead of the
    #: auto-generated :class:`ParamForm`.  Used by ``rule_tile``, whose patch
    #: editor cannot be expressed as a row of widgets.
    custom_form: ClassVar[str | None] = None

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params: dict[str, Any] = self.coerce_params(params or {})

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        return {spec.key: spec.default for spec in cls.param_specs}

    @classmethod
    def coerce_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        """Merge *params* over defaults and clamp/validate every field.

        Unknown keys are dropped.  Bad values fall back to the default rather
        than raising, so a corrupt project file still opens.
        """
        merged = cls.default_params()
        merged.update({k: v for k, v in params.items() if k in merged})
        out: dict[str, Any] = {}
        for spec in cls.param_specs:
            out[spec.key] = _coerce_one(spec, merged.get(spec.key, spec.default))
        return out

    @abstractmethod
    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        """Render the pattern into a new array of shape (H,W) or (H,W,3)."""

    def coverage_mask(
        self, ctx: PatternContext
    ) -> npt.NDArray[np.bool_] | None:
        """Where this layer is allowed to affect the composite (V1.5, FR-W5).

        ``None`` means "the whole canvas", which is what every pattern did
        before window scoping existed.  Returning a boolean array restricts
        blending to the ``True`` cells and leaves the layers underneath
        untouched everywhere else — the equivalent of ``alpha = 0`` for a
        pipeline that has no alpha channel.
        """
        return None


def _coerce_one(spec: ParamSpec, value: Any) -> Any:
    try:
        if spec.kind is ParamType.INT:
            ivalue = int(value)
            lo = 0 if spec.minimum is None else int(spec.minimum)
            hi = (1 << 30) if spec.maximum is None else int(spec.maximum)
            return max(lo, min(hi, ivalue))
        if spec.kind is ParamType.FLOAT:
            fvalue = float(value)
            if math.isnan(fvalue) or math.isinf(fvalue):
                return spec.default
            flo = float(spec.minimum) if spec.minimum is not None else 0.0
            fhi = float(spec.maximum) if spec.maximum is not None else 1e9
            return max(flo, min(fhi, fvalue))
        if spec.kind is ParamType.BOOL:
            return bool(value)
        if spec.kind is ParamType.CHOICE:
            allowed = {choice[0] for choice in spec.choices}
            return value if value in allowed else spec.default
        if spec.kind is ParamType.COLOR:
            return _coerce_color(value, spec.default)
        if spec.kind is ParamType.TEXT:
            return str(value)
        if spec.kind is ParamType.COORDS:
            return _coerce_coords(value)
        if spec.kind is ParamType.RECTS:
            return _coerce_rects(value)
        if spec.kind is ParamType.PATCH:
            return _coerce_patch(value)
        if spec.kind is ParamType.PIXELS:
            return _coerce_int_list(value)
        if spec.kind is ParamType.OVERRIDES:
            return dict(value) if isinstance(value, dict) else {}
        return value
    except (TypeError, ValueError):
        return spec.default


def _coerce_color(value: Any, default: Any) -> tuple[int, int, int]:
    if isinstance(value, list | tuple) and len(value) == 3:
        try:
            return tuple(max(0, min(0xFFFF, int(c))) for c in value)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return tuple(default)  # type: ignore[return-value]
    if isinstance(default, list | tuple):
        return tuple(int(c) for c in default)  # type: ignore[return-value]
    return (0xFFFF, 0xFFFF, 0xFFFF)


def _coerce_coords(value: Any) -> list[tuple[int, int]]:
    if not isinstance(value, list | tuple):
        return []
    out: list[tuple[int, int]] = []
    for item in value:
        if isinstance(item, list | tuple) and len(item) >= 2:
            try:
                out.append((int(item[0]), int(item[1])))
            except (TypeError, ValueError):
                continue
    return out


def _coerce_rects(value: Any) -> list[tuple[int, int, int, int]]:
    """Coerce a list of ``(x, y, w, h)`` rows, dropping malformed entries."""
    if not isinstance(value, list | tuple):
        return []
    out: list[tuple[int, int, int, int]] = []
    for item in value:
        if isinstance(item, list | tuple) and len(item) >= 4:
            try:
                out.append((int(item[0]), int(item[1]), int(item[2]), int(item[3])))
            except (TypeError, ValueError):
                continue
    return out


def _coerce_int_list(value: Any) -> list[int]:
    """Coerce a flat list of numbers, dropping unparsable entries to zero."""
    if not isinstance(value, list | tuple):
        return []
    out: list[int] = []
    for item in value:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            out.append(0)
    return out


def _coerce_patch(value: Any) -> dict[str, Any]:
    """Validate a serialised patch payload without decoding its pixels.

    Only the encoding envelope is checked here; the pixel data itself is
    decoded lazily by :meth:`Patch.from_dict` so that a malformed payload
    surfaces as a readable error at render time rather than during coercion.
    """
    if not isinstance(value, dict):
        return {}
    try:
        width = int(value.get("w", 0))
        height = int(value.get("h", 0))
    except (TypeError, ValueError):
        return {}
    if not (1 <= width <= 256 and 1 <= height <= 256):
        return {}

    # Small patches are stored as readable nested arrays (V1.4 FR-P7); larger
    # ones as a base64 payload.  Either form is acceptable here.
    encoding = value.get("encoding", "zlib+base64")
    if encoding == "plain":
        if not isinstance(value.get("pixels"), list):
            return {}
    elif not isinstance(value.get("data"), str) or not value["data"]:
        return {}
    return dict(value)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

_REGISTRY: dict[str, type[PatternBase]] = {}


def register_pattern(cls: type[PatternBase]) -> type[PatternBase]:
    """Class decorator that adds *cls* to the global pattern registry."""
    if not getattr(cls, "type_id", ""):
        raise TypeError(f"{cls.__name__} must define a non-empty type_id")
    if cls.type_id in _REGISTRY and _REGISTRY[cls.type_id] is not cls:
        raise ValueError(f"duplicate pattern type_id: {cls.type_id!r}")
    _REGISTRY[cls.type_id] = cls
    return cls


def get_pattern(type_id: str) -> type[PatternBase]:
    try:
        return _REGISTRY[type_id]
    except KeyError:
        raise PatternError(
            f"未知图案类型 {type_id!r}",
            f"可用类型：{', '.join(sorted(_REGISTRY))}。",
        ) from None


def all_patterns(*, include_hidden: bool = False) -> Sequence[type[PatternBase]]:
    items = list(_REGISTRY.values())
    if not include_hidden:
        items = [p for p in items if not p.hidden]
    return sorted(items, key=lambda p: p.type_id)


def pattern_ids(*, include_hidden: bool = False) -> tuple[str, ...]:
    return tuple(p.type_id for p in all_patterns(include_hidden=include_hidden))


# Importing the modules registers their classes.  Kept at the bottom to avoid
# a circular import at module definition time.
def _load_builtin_patterns() -> None:
    from app.core.patterns import (  # noqa: F401
        bars,
        checkerboard,
        color_bars,
        defects,
        dot,
        gradient,
        gray_grid,
        gray_steps,
        mura,
        noise,
        pixel_edit,
        rule_tile,
        solid,
        window,
    )


_load_builtin_patterns()
