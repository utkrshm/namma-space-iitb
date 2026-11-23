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
    # Round 2 geometry settings under the frozen WP3 contract: raw MVSAnywhere depths,
    # flat Gaussians and depth-normal consistency. Planar priors replace raw MVSA and
    # are incompatible with WP3. Earlier benchmarks with planar priors do not apply
    # unchanged to this preset.
    "round2": {
        "depth": {"stereo": "auto"},
        "splat": {
            "depth_fusion": True,
            "stereo_source": "auto",
            "planar_prior": False,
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
