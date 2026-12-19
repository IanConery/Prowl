"""3D water column physics, terminal descent/ascent velocity, and hydrodynamic glide."""

import math
from typing import Callable, List, Literal, Optional, Tuple

from src.profiles.vessel_class import VesselProfile


def compute_terminal_descent_velocity(
    displacement_volume_m3: float,
    vessel_mass_kg: float,
    projected_area_m2: float,
    drag_coefficient: float = 1.2,
    seawater_density_kg_m3: float = 1025.0,
    gravity: float = 9.80665,
) -> float:
    """Compute terminal vertical sinking velocity w_term from hydrodynamics.

    Balancing negative buoyancy against quadratic hydrodynamic drag:
        F_net = (vessel_mass * g) - (seawater_density * displacement_volume * g)
        F_drag = 0.5 * seawater_density * drag_coefficient * projected_area * w_term^2

    Args:
        displacement_volume_m3: Submerged solid hull, ballast, and cargo displaced water volume
            in m^3 after free-flooding of open compartments (not intact external hull displacement).
        vessel_mass_kg: Total vessel mass including ballast and cargo in kg.
        projected_area_m2: Cross-sectional projected drag area in m^2.
        drag_coefficient: Dimensionless drag coefficient C_d (~1.0 - 1.4 for tumbling wreckage).
        seawater_density_kg_m3: Water density in kg/m^3 (~1025 kg/m^3).
        gravity: Gravitational acceleration in m/s^2.

    Returns:
        Terminal descent velocity in m/s (positive downwards).

    Raises:
        ValueError: If vessel is positively buoyant (will not sink) or projected_area <= 0.
    """
    if projected_area_m2 <= 0:
        raise ValueError("projected_area_m2 must be strictly positive")

    buoyant_force = seawater_density_kg_m3 * displacement_volume_m3 * gravity
    gravitational_force = vessel_mass_kg * gravity
    net_downward_force = gravitational_force - buoyant_force

    if net_downward_force <= 0:
        raise ValueError(
            "Vessel is positively buoyant (net downward force <= 0); it will not sink."
        )

    denom = 0.5 * seawater_density_kg_m3 * drag_coefficient * projected_area_m2
    return math.sqrt(net_downward_force / denom)


def _depth_modulated_descent_and_glide(
    mid_z: float,
    base_w_term: float,
    density_profile_fn: Optional[Callable[[float], float]] = None,
    pycnocline_depth_m: Optional[float] = None,
) -> Tuple[float, float]:
    """Return (effective_w_m_s, glide_depth_scale) at depth mid_z from seawater density & pycnocline."""
    w_eff = base_w_term
    if density_profile_fn is not None:
        rho_z = max(1000.0, min(1070.0, float(density_profile_fn(mid_z))))
        # Upper-column (0-110 m) residual trapped air retards descent until ~12 bar pressure vents/implodes spaces
        air_vent_ramp = 0.74 + 0.26 * min(1.0, max(0.0, mid_z / 110.0))
        rho_buoy_drag = math.sqrt(1025.0 / rho_z) * (1.0 - 0.10 * max(0.0, (rho_z - 1025.0) / 25.0))
        w_eff = max(0.18, base_w_term * air_vent_ramp * rho_buoy_drag)
    if pycnocline_depth_m is not None and pycnocline_depth_m > 0.0:
        # Internal wave-drag / buoyancy step briefly slows vertical sink speed across pycnocline core (+/- 45 m)
        dz_pyc = abs(mid_z - pycnocline_depth_m)
        if dz_pyc < 45.0:
            pyc_brake = 1.0 - 0.10 * 0.5 * (1.0 + math.cos(math.pi * (dz_pyc / 45.0)))
            w_eff = max(0.18, w_eff * pyc_brake)
    return w_eff, 1.0


def simulate_3d_descent(
    sps_x_m: float,
    sps_y_m: float,
    seafloor_depth_m: float,
    profile: VesselProfile,
    current_field_fn: Optional[Callable[[float, float, float], Tuple[float, float]]] = None,
    glide_heading_deg: Optional[float] = None,
    num_depth_steps: int = 50,
    seafloor_depth_fn: Optional[Callable[[float, float], float]] = None,
    hull_section: Literal["intact", "heavy_stern", "bow_section"] = "intact",
    density_profile_fn: Optional[Callable[[float], float]] = None,
    pycnocline_depth_m: Optional[float] = None,
) -> Tuple[float, float, float, List[Tuple[float, float, float]]]:
    """Simulate 3D underwater descent from Surface Point of Sink (SPS) to seafloor.

    Integrates multi-depth horizontal current deflection, WOA23/glider seawater density
    stratification, trapped-air venting, and horizontal hydrodynamic glide, halting early
    if the descending hull intersects upslope bathymetry via ``seafloor_depth_fn``.
    """
    if seafloor_depth_m <= 0:
        raise ValueError(f"seafloor_depth_m must be strictly positive, got {seafloor_depth_m}")

    w_term = profile.effective_terminal_descent_rate(hull_section=hull_section)
    dz = seafloor_depth_m / float(num_depth_steps)
    total_descent_time_s = 0.0

    cur_x = sps_x_m
    cur_y = sps_y_m
    cur_z = 0.0

    waypoints: List[Tuple[float, float, float]] = [(cur_x, cur_y, cur_z)]

    # Compute step glide bearing & base glide ratio (stern engine section tumbles steeper; bow planes wider)
    sec_glide_mult = 0.72 if hull_section == "heavy_stern" else (1.18 if hull_section == "bow_section" else 1.0)
    glide_ratio = profile.glide_ratio * sec_glide_mult
    heading_rad = (
        math.radians(glide_heading_deg % 360.0)
        if glide_heading_deg is not None
        else 0.0
    )

    for _ in range(num_depth_steps):
        # 1. Sample current and depth-varying density/pycnocline descent rate at midpoint of depth step
        mid_z = cur_z + 0.5 * dz
        w_local, glide_sc = _depth_modulated_descent_and_glide(
            mid_z, w_term, density_profile_fn=density_profile_fn, pycnocline_depth_m=pycnocline_depth_m
        )
        dt = dz / w_local
        glide_vx = (
            (glide_ratio * glide_sc * w_local * math.sin(heading_rad)) if glide_heading_deg is not None else 0.0
        )
        glide_vy = (
            (glide_ratio * glide_sc * w_local * math.cos(heading_rad)) if glide_heading_deg is not None else 0.0
        )

        if current_field_fn is not None:
            u_curr, v_curr = current_field_fn(cur_x, cur_y, mid_z)
        else:
            u_curr, v_curr = 0.0, 0.0

        # 2. Advance horizontal coordinates
        next_x = cur_x + (u_curr + glide_vx) * dt
        next_y = cur_y + (v_curr + glide_vy) * dt
        next_z = cur_z + dz

        # 3. Check upslope bathymetric impact along horizontal glide path
        if seafloor_depth_fn is not None:
            local_bathy = max(2.0, float(seafloor_depth_fn(next_x, next_y)))
            if next_z >= local_bathy:
                frac = max(0.0, min(1.0, (local_bathy - cur_z) / max(1e-6, dz)))
                cur_x += frac * (next_x - cur_x)
                cur_y += frac * (next_y - cur_y)
                cur_z = local_bathy
                total_descent_time_s += frac * dt
                waypoints.append((cur_x, cur_y, cur_z))
                break

        cur_x, cur_y, cur_z = next_x, next_y, next_z
        total_descent_time_s += dt
        waypoints.append((cur_x, cur_y, cur_z))

    return cur_x, cur_y, total_descent_time_s, waypoints


def simulate_3d_ascent_backtrack(
    seafloor_x_m: float,
    seafloor_y_m: float,
    seafloor_depth_m: float,
    profile: VesselProfile,
    current_field_fn: Optional[Callable[[float, float, float], Tuple[float, float]]] = None,
    glide_heading_deg: Optional[float] = None,
    num_depth_steps: int = 50,
    hull_section: Literal["intact", "heavy_stern", "bow_section"] = "intact",
    density_profile_fn: Optional[Callable[[float], float]] = None,
    pycnocline_depth_m: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Reverse 3D descent from seafloor wreck to calculate Surface Point of Sink (SPS).

    Inverts the velocity vectors (-u_current, -v_current, -glide) as particle ascends from
    bottom to surface (z: seafloor_depth -> 0), preserving exact symmetry with ``simulate_3d_descent``.
    """
    if seafloor_depth_m <= 0:
        raise ValueError(f"seafloor_depth_m must be positive, got {seafloor_depth_m}")

    w_term = profile.effective_terminal_descent_rate(hull_section=hull_section)
    dz = seafloor_depth_m / float(num_depth_steps)
    ascent_time_s = 0.0

    cur_x = seafloor_x_m
    cur_y = seafloor_y_m
    cur_z = seafloor_depth_m

    sec_glide_mult = 0.72 if hull_section == "heavy_stern" else (1.18 if hull_section == "bow_section" else 1.0)
    glide_ratio = profile.glide_ratio * sec_glide_mult
    heading_rad = (
        math.radians(glide_heading_deg % 360.0)
        if glide_heading_deg is not None
        else 0.0
    )

    for _ in range(num_depth_steps):
        mid_z = cur_z - 0.5 * dz
        w_local, glide_sc = _depth_modulated_descent_and_glide(
            mid_z, w_term, density_profile_fn=density_profile_fn, pycnocline_depth_m=pycnocline_depth_m
        )
        dt = dz / w_local
        glide_vx = (
            (glide_ratio * glide_sc * w_local * math.sin(heading_rad)) if glide_heading_deg is not None else 0.0
        )
        glide_vy = (
            (glide_ratio * glide_sc * w_local * math.cos(heading_rad)) if glide_heading_deg is not None else 0.0
        )

        if current_field_fn is not None:
            u_curr, v_curr = current_field_fn(cur_x, cur_y, mid_z)
        else:
            u_curr, v_curr = 0.0, 0.0

        # Inverse integration: subtract forward velocities
        cur_x -= (u_curr + glide_vx) * dt
        cur_y -= (v_curr + glide_vy) * dt
        cur_z -= dz
        ascent_time_s += dt

    return cur_x, cur_y, ascent_time_s
