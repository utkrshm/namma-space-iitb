"""Named sets of setting overrides, selected with ``--preset NAME`` (CLI and
``scripts/experiment.py``).

A preset is a mapping ``{section: {key: value}}`` in the form `PipelineConfig.replace`
takes. Presets never change the defaults of `spacegen.config`; they are applied on top of
them. Precedence, lowest to highest: the defaults, the ``--config`` TOML file, the preset,
then every ``--set section.key=value`` (an explicit override always wins over a preset).
"""

from __future__ import annotations

from collections.abc import Iterable

from .config import PipelineConfig, parse_overrides

PRESETS: dict[str, dict[str, dict]] = {
    # The validated Round 2 geometry settings: depth fusion with MVSAnywhere stereo where it
    # is available, world-space wall planes, flat Gaussians and depth-normal consistency.
    # Against the previous default these cut world-level wall error by 23-64%, depth error
    # by about 22% and wall-normal noise by about 29% on two captures, at -0.0 to -0.24 dB
    # held-out PSNR (docs/PLANS.md, 13-11-26).
    "round2": {
        "depth": {"stereo": "auto"},
        "splat": {
            "depth_fusion": True,
            "stereo_source": "auto",
            "planar_prior": True,
            "flatten_weight": 0.1,
            "depth_normal_weight": 0.05,
        },
    },
}


def preset_overrides(name: str) -> dict[str, dict]:
    """A copy of the named preset; ``ValueError`` listing the known names otherwise."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; available: {sorted(PRESETS)}")
    return {section: dict(values) for section, values in PRESETS[name].items()}


def apply_overrides(
    config: PipelineConfig, preset: str | None = None, settings: Iterable[str] = ()
) -> PipelineConfig:
    """``config`` with the preset applied, then the ``section.key=value`` ``settings``
    (which win over the preset). Unknown sections, keys or presets raise ``ValueError``."""
    sections: dict[str, dict] = preset_overrides(preset) if preset else {}
    for section, values in parse_overrides(list(settings)).items():
        sections.setdefault(section, {}).update(values)
    return config.replace(**sections) if sections else config
