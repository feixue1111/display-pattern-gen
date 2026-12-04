"""Shared two-colour / two-triple parameter handling (V1.7).

`bars`, `checkerboard` and `gray_steps` all take grey values that must now be
settable per channel.  The pattern is the same in every case:

* ``value_a`` / ``value_b`` remain as grey shortcuts;
* ``a_r/a_g/a_b`` and ``b_r/b_g/b_b`` carry the real colour;
* ``a_link`` / ``b_link`` (default True) keep the shortcut authoritative, so
  projects written before V1.7 render byte-identically and the grey field is
  still the one a grey-mode user types into.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.core.bitmath import max_value

#: Channel suffixes in the fixed order the rest of the pipeline uses.
CHANNELS = ("r", "g", "b")


def triple_from_params(
    params: Mapping[str, Any],
    prefix: str,
    grey_key: str,
    *,
    bit_depth: int,
) -> tuple[int, int, int]:
    """Resolve one colour from ``<prefix>_r/g/b`` and its grey shortcut.

    *prefix* is the parameter family name — ``"a"`` for value A, ``"b"`` for
    value B, ``"start"`` / ``"stop"`` for the step wedge.  *grey_key* is the
    legacy single-value parameter that stays authoritative while
    ``<prefix>_link`` is true.
    """
    top = max_value(bit_depth)

    grey = _as_int(params.get(grey_key), 0)
    linked = bool(params.get(f"{prefix}_link", True))

    if linked:
        clamped = min(top, max(0, grey))
        return (clamped, clamped, clamped)

    channels = []
    for suffix in CHANNELS:
        value = _as_int(params.get(f"{prefix}_{suffix}"), 0)
        channels.append(min(top, max(0, value)))
    return (channels[0], channels[1], channels[2])


def _as_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_grey(triple: tuple[int, int, int]) -> int:
    """Collapse a triple for grey-mode output.

    Uses the same BT.601 weights as the compositor, so a grey canvas renders
    a coloured pattern exactly as it would if the colour had been converted
    one step later.
    """
    red, green, blue = triple
    return (red * 77 + green * 150 + blue * 29) // 256


def colour_param_specs(
    prefix: str,
    grey_key: str,
    label_key: str,
    *,
    default: int,
    grey_default: int,
) -> tuple[Any, ...]:
    """Build the four ParamSpecs (link + three channels) for one colour."""
    from app.core.patterns.base import ParamSpec, ParamType

    specs = [
        ParamSpec(
            f"{prefix}_link",
            f"param.{prefix}_link",
            ParamType.BOOL,
            True,
            tooltip="param.channel_link.tooltip",
        )
    ]
    for suffix in CHANNELS:
        specs.append(
            ParamSpec(
                f"{prefix}_{suffix}",
                f"param.{label_key}_{suffix}",
                ParamType.INT,
                default,
                0,
                max_is_bitdepth=True,
            )
        )
    return tuple(specs)


def apply_colour(
    image: Any,
    mask: Any,
    triple: tuple[int, int, int],
    *,
    bit_depth: int,
) -> None:
    """Write *triple* into *image* wherever *mask* is true."""
    import numpy as np

    top = max_value(bit_depth)
    red, green, blue = (min(top, max(0, c)) for c in triple)

    if image.ndim == 3:
        for index, value in enumerate((red, green, blue)):
            image[:, :, index] = np.where(mask, value, image[:, :, index])
    else:
        # Grey canvas: collapse with the pipeline's own weights.
        image[mask] = as_grey((red, green, blue))
