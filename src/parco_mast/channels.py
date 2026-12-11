"""Fixed channel order for the MAST TokaMark task 2-1 state and actuator layout.

The 29 state channels and 5 conditioning channels follow the ``task_2-1``
``output_keys`` and ``actuator_keys`` order:
  * ``pf_active`` and ``summary`` signals are sampled at 4 kHz (dt = 0.25 ms)
    and decimated by a factor of 20 (indices 0, 20, 40, ...) to align with
    the native 200 Hz ``equilibrium`` clock (dt = 5.0 ms).
  * During counterfactual search, only the 4 ``pf_active-coil_voltage``
    channels are modified; ``summary-power_nbi`` is held at its factual values.
"""
from __future__ import annotations

from typing import List, Tuple

STATE_SIGNALS: List[Tuple[str, str, int]] = [
    ("pf_active", "coil_current", 10),
    ("pf_active", "solenoid_current", 1),
    ("summary", "ip", 1),
    ("equilibrium", "elongation", 1),
    ("equilibrium", "elongation_axis", 1),
    ("equilibrium", "triangularity_upper", 1),
    ("equilibrium", "triangularity_lower", 1),
    ("equilibrium", "x_point_r", 2),
    ("equilibrium", "x_point_z", 2),
    ("equilibrium", "minor_radius", 1),
    ("equilibrium", "magnetic_axis_r", 1),
    ("equilibrium", "magnetic_axis_z", 1),
    ("equilibrium", "q95", 1),
    ("equilibrium", "beta_tor", 1),
    ("equilibrium", "beta_pol", 1),
    ("equilibrium", "beta_normal", 1),
    ("equilibrium", "bvac_rmag", 1),
    ("equilibrium", "bphi_rmag", 1),
]

ACTUATOR_SIGNALS: List[Tuple[str, str, int]] = [
    ("pf_active", "coil_voltage", 4),
    ("summary", "power_nbi", 1),
]

FAST_SOURCES = {"pf_active", "summary"}

REQUIRED_SIGNAL_KEYS: List[str] = [
    f"{src}-{sig}" for src, sig, _ in (STATE_SIGNALS + ACTUATOR_SIGNALS)
]


def _expand_names(signals: List[Tuple[str, str, int]]) -> List[str]:
    names: List[str] = []
    for source, signal, n_ch in signals:
        if n_ch == 1:
            names.append(f"{source}-{signal}")
        else:
            names.extend(f"{source}-{signal}_{i}" for i in range(n_ch))
    return names


STATE_CHANNEL_NAMES: List[str] = _expand_names(STATE_SIGNALS)
ACTUATOR_CHANNEL_NAMES: List[str] = _expand_names(ACTUATOR_SIGNALS)

N_STATE_CHANNELS = len(STATE_CHANNEL_NAMES)        # 29
N_ACTUATOR_CHANNELS = len(ACTUATOR_CHANNEL_NAMES)  # 5
N_COIL_CHANNELS = 4                                # optimized active coil voltages
STATE_IP_INDEX = STATE_CHANNEL_NAMES.index("summary-ip")


def validate_order() -> None:
    assert N_STATE_CHANNELS == 29, f"Expected 29 state channels, got {N_STATE_CHANNELS}"
    assert N_ACTUATOR_CHANNELS == 5, f"Expected 5 actuator channels, got {N_ACTUATOR_CHANNELS}"
