"""The record of one element or bend."""
from dataclasses import dataclass
from dataclasses import field
from typing import Any

@dataclass
class Record:
    route_id: str
    cluster_id: str
    element_id: str
    element_type: str
    pc_station: float
    pt_station: float
    scope: str = 'element'
    pc_xy: tuple | None = None
    pt_xy: tuple | None = None
    pi_station: float | None = None
    pi_xy: tuple | None = None
    pi_abscissa: float | None = None
    turn: int | None = None
    delta: float | None = None
    radius: float | None = None
    length: float | None = None
    ls_in: float | None = None
    ls_out: float | None = None
    jog: float | None = None
    raw_moments: tuple | None = None
    area_linear: float | None = None
    area_exact: float | None = None
    measure_range: tuple | None = None
    standard_errors: dict | None = None
    intervals: dict | None = None
    certificate_rule: str | None = None
    lambda_value: float | None = None
    gate_verdict: str | None = None
    tag: str | None = None
    s_b: float | None = None
    licence: Any = None
    lineage_class: str | None = None
    noise_parameters: dict | None = None
    noise_bounds: dict | None = None
    components: tuple | None = None
    measurements: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    tangent_indices: tuple | None = None
    neighbor_delta_covariance: dict | None = None
    equivalent_length: float | None = None
    equivalent_radius: float | None = None
    m2: float | None = None
    z_delta: float | None = None
    area_scope: str | None = None
    area_observed: float | None = None
    area_bias_correction: float | None = None
    area_bias_bound: float | None = None
    refinement_diagnostics: dict = field(default_factory=dict)
    boundary_tier: int = 1
    hidden_deflection_allowance: tuple = (0.0, 0.0)
    boundary_label: str = ''
    boundary_labels: tuple = ()
    gate_evidence: list = field(default_factory=list)
    initial_values: dict = field(default_factory=dict)
    moment_estimates: dict = field(default_factory=dict)
    test_evidence: list = field(default_factory=list)
    fit_diagnostics: dict = field(default_factory=dict)
    z_radius: float | None = None
    profile_noise_points: list = field(default_factory=list)

    def __post_init__(self):
        self.boundary_label = 'certified straight (κ ≤ κ_floor)' if self.boundary_tier == 1 else 'straight within allowance H'
        if not all((self.route_id, self.cluster_id, self.element_id, self.element_type)):
            raise ValueError('ids and element type are required')
        if self.pt_station < self.pc_station:
            raise ValueError('PT must not precede PC')
