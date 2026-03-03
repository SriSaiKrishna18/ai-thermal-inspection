"""
thermaltools.emissivity
=======================
Material emissivity lookup table and per-pixel emissivity correction.

Emissivity (ε) is the ratio of radiation emitted by a surface to that emitted
by a perfect blackbody (ε=1). Getting this wrong is the #1 cause of inaccurate
thermal temperature readings in industrial settings.

Key insight: A polished aluminum motor casing has ε≈0.05, meaning 95% of what
the camera 'sees' is reflected ambient radiation — not the actual component temp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

import numpy as np


# ---------------------------------------------------------------------------
# Emissivity table
# ---------------------------------------------------------------------------

# Values from: FLIR Systems Application Note + ASTM E1933 standard
_EMISSIVITY_TABLE: dict[str, float] = {
    # Metals — uncoated (low emissivity, tricky to measure)
    "aluminum_polished": 0.05,
    "aluminum_oxidized": 0.20,
    "aluminum_anodized": 0.77,
    "steel_polished": 0.07,
    "steel_oxidized": 0.79,
    "steel_galvanized": 0.28,
    "copper_polished": 0.03,
    "copper_oxidized": 0.70,
    "brass_polished": 0.03,
    "brass_oxidized": 0.61,
    "iron_cast": 0.81,
    "iron_rusted": 0.69,
    "stainless_steel_polished": 0.13,
    "stainless_steel_brushed": 0.19,
    "nickel_polished": 0.04,
    "titanium_polished": 0.19,
    "zinc_galvanized": 0.23,

    # Coated / painted metals (high emissivity, much easier)
    "painted_metal_black": 0.96,
    "painted_metal_white": 0.94,
    "painted_metal_general": 0.90,
    "powder_coated_metal": 0.95,

    # Electrical / insulation materials
    "rubber": 0.95,
    "rubber_black": 0.96,
    "pvc_insulation": 0.93,
    "epoxy_resin": 0.89,
    "pcb_fr4": 0.91,
    "silicone": 0.87,

    # Building / construction materials
    "concrete": 0.91,
    "brick": 0.93,
    "asphalt": 0.96,
    "wood": 0.90,
    "glass": 0.92,
    "glass_borosilicate": 0.85,
    "fiberglass_insulation": 0.75,

    # Industrial / process
    "oil_film_thin": 0.27,
    "oil_film_thick": 0.82,
    "water": 0.96,
    "ice": 0.97,
    "carbon_graphite": 0.98,
    "ceramic": 0.95,

    # Biological
    "human_skin": 0.98,
    "animal_fur": 0.98,

    # Generic defaults
    "default": 0.95,
    "blackbody": 1.00,
}

# Shorthand aliases
_ALIASES: dict[str, str] = {
    "aluminum": "aluminum_oxidized",
    "steel": "steel_oxidized",
    "copper": "copper_oxidized",
    "brass": "brass_oxidized",
    "iron": "iron_cast",
    "paint": "painted_metal_general",
    "plastic": "rubber",
    "skin": "human_skin",
}


class EmissivityTable:
    """
    Provides emissivity lookups with fuzzy matching and uncertainty estimates.

    Usage
    -----
    >>> table = EmissivityTable()
    >>> table.get("steel_oxidized")
    0.79
    >>> table.get("aluminum")   # alias
    0.20
    >>> table.list_materials()  # all available keys
    """

    def __init__(self, custom_entries: dict[str, float] | None = None):
        self._table = dict(_EMISSIVITY_TABLE)
        self._aliases = dict(_ALIASES)
        if custom_entries:
            self._table.update(custom_entries)

    def get(self, material: str, fallback: float | None = None) -> float:
        """
        Get emissivity for a material name.

        Parameters
        ----------
        material : str
            Material key (case-insensitive). Aliases are resolved automatically.
        fallback : float, optional
            Value to return if material not found. If None, raises KeyError.

        Returns
        -------
        float
            Emissivity value in range [0.01, 1.0].
        """
        key = material.lower().strip().replace(" ", "_")
        # Resolve alias
        key = self._aliases.get(key, key)
        if key in self._table:
            return self._table[key]
        if fallback is not None:
            return fallback
        # Suggest similar keys
        suggestions = [k for k in self._table if key[:4] in k][:3]
        raise KeyError(
            f"Material '{material}' not found. "
            f"Suggestions: {suggestions}. Use list_materials() to see all."
        )

    def uncertainty(self, material: str) -> float:
        """
        Return estimated ±uncertainty for a material's emissivity.

        Polished metals have high uncertainty (surface condition varies greatly).
        Non-metals have low uncertainty.
        """
        eps = self.get(material, self._table["default"])
        if eps < 0.20:
            return 0.05   # polished metals — high uncertainty
        elif eps < 0.50:
            return 0.03
        else:
            return 0.01   # non-metals — low uncertainty

    def list_materials(self) -> list[str]:
        """Return all available material keys (including aliases)."""
        return sorted(list(self._table.keys()) + list(self._aliases.keys()))

    def add_material(self, name: str, emissivity: float) -> None:
        """Add or override a material in the table."""
        assert 0.0 < emissivity <= 1.0, "Emissivity must be in (0, 1]"
        self._table[name.lower()] = emissivity


# Module-level default table instance
_default_table = EmissivityTable()


def get_emissivity(material: str) -> float:
    """Convenience function — look up emissivity from default table."""
    return _default_table.get(material, _default_table.get("default"))


# ---------------------------------------------------------------------------
# Per-pixel emissivity correction
# ---------------------------------------------------------------------------

def correct_emissivity(
    temp_kelvin: np.ndarray,
    emissivity: Union[float, np.ndarray],
    ambient_kelvin: float,
) -> np.ndarray:
    """
    Apply emissivity correction to a temperature map.

    Corrects for the fact that non-blackbody surfaces reflect ambient radiation.
    Without this correction, polished metals will appear falsely cool.

    Parameters
    ----------
    temp_kelvin : np.ndarray (float32)
        Apparent temperature from camera sensor (K).
    emissivity : float or np.ndarray
        Material emissivity. Scalar applies uniform correction;
        pass an HxW array for per-pixel material maps.
    ambient_kelvin : float
        Ambient (reflected) temperature in Kelvin. Use a reference blackbody
        or a shielded reference plate reading.

    Returns
    -------
    np.ndarray (float32)
        Corrected object temperature in Kelvin.

    Notes
    -----
    Formula: T_object = ((T_app^4 - (1-ε)*T_amb^4) / ε)^(1/4)
    Derived from Stefan-Boltzmann radiation law.
    """
    T = np.asarray(temp_kelvin, dtype=np.float64)
    eps = np.clip(np.asarray(emissivity, dtype=np.float64), 0.01, 1.0)
    T_amb = float(ambient_kelvin)

    T4_app = T ** 4
    T4_amb = T_amb ** 4

    T4_true = (T4_app - (1.0 - eps) * T4_amb) / eps
    T4_true = np.clip(T4_true, 0.0, None)  # physical constraint: T >= 0K
    return np.power(T4_true, 0.25).astype(np.float32)


def build_emissivity_map(
    segmentation_map: np.ndarray,
    class_to_material: dict[int, str],
    default_emissivity: float = 0.95,
) -> np.ndarray:
    """
    Build a per-pixel emissivity map from a semantic segmentation mask.

    Parameters
    ----------
    segmentation_map : np.ndarray (int, shape HxW)
        Integer class label per pixel from a segmentation model.
    class_to_material : dict[int, str]
        Mapping from class id to material name (EmissivityTable key).
        Example: {0: "background", 1: "steel_oxidized", 2: "aluminum_polished"}
    default_emissivity : float
        Emissivity for unmapped classes.

    Returns
    -------
    np.ndarray (float32, shape HxW)
        Per-pixel emissivity values.
    """
    H, W = segmentation_map.shape[:2]
    eps_map = np.full((H, W), default_emissivity, dtype=np.float32)

    for class_id, material in class_to_material.items():
        mask = segmentation_map == class_id
        eps_map[mask] = get_emissivity(material)

    return eps_map
