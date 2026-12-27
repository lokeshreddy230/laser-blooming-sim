"""Physical constants and air properties for 1064 nm propagation in humid air.

Every quantity here is either a measured constant, a standard empirical formula
with a citation, or a PARAMETRISED FIT that is flagged as such. The distinction
matters: a reviewer will accept Edlen's dispersion formula without argument and
will immediately challenge the absorption coefficient, because the absorption
coefficient scales the entire thermal-blooming effect linearly.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

# ---------------------------------------------------------------------------
# Universal constants
# ---------------------------------------------------------------------------

R_UNIVERSAL = 8.314462618       # J/(mol K)
M_DRY_AIR = 0.0289647           # kg/mol
M_WATER = 0.01801528            # kg/mol
CP_DRY_AIR = 1005.0             # J/(kg K), isobaric, ~290-310 K
CP_WATER_VAPOUR = 1860.0        # J/(kg K), isobaric

P_STANDARD = 101325.0           # Pa
T_STANDARD = 288.15             # K (15 C, the reference for Edlen)


# ---------------------------------------------------------------------------
# Refractive index of air  (first-principles, standard formula)
# ---------------------------------------------------------------------------

def refractivity_dry_standard(wavelength_m: float) -> float:
    """(n - 1) for dry air at 15 C, 101325 Pa, 0% CO2 correction.

    Edlen (1966) / Birch & Downs (1994) dispersion formula. `sigma` is the
    vacuum wavenumber in inverse micrometres.

    At 1064 nm this returns 2.7397e-4, which is the textbook value.
    """
    sigma = 1.0 / (wavelength_m * 1e6)      # um^-1
    s2 = sigma * sigma
    n_minus_1_e8 = (
        8060.51
        + 2480990.0 / (132.274 - s2)
        + 17455.7 / (39.32957 - s2)
    )
    return n_minus_1_e8 * 1e-8


def saturation_vapour_pressure(temperature_k: float) -> float:
    """Saturation vapour pressure of water over liquid, in Pa.

    Magnus-Tetens / Alduchov & Eskridge (1996) coefficients. Valid roughly
    -40 C to +50 C, which covers every operating condition of interest.
    """
    t_c = temperature_k - 273.15
    return 610.94 * np.exp(17.625 * t_c / (t_c + 243.04))


def absolute_humidity(temperature_k: float, relative_humidity: float) -> float:
    """Water vapour mass density in kg/m^3 from temperature and RH (0-1)."""
    e = relative_humidity * saturation_vapour_pressure(temperature_k)
    return e * M_WATER / (R_UNIVERSAL * temperature_k)


def air_density(temperature_k: float, pressure_pa: float,
                relative_humidity: float) -> float:
    """Moist-air mass density in kg/m^3 (partial pressures, ideal gas).

    Moist air is LESS dense than dry air at the same T and P, because water
    (18 g/mol) is lighter than air (29 g/mol). This matters at the ~1% level.
    """
    e = relative_humidity * saturation_vapour_pressure(temperature_k)
    p_dry = pressure_pa - e
    return (p_dry * M_DRY_AIR + e * M_WATER) / (R_UNIVERSAL * temperature_k)


def specific_heat_moist(temperature_k: float, pressure_pa: float,
                        relative_humidity: float) -> float:
    """Isobaric specific heat of moist air, J/(kg K)."""
    e = relative_humidity * saturation_vapour_pressure(temperature_k)
    p_dry = pressure_pa - e
    m_dry = p_dry * M_DRY_AIR
    m_wet = e * M_WATER
    q = m_wet / (m_dry + m_wet)          # specific humidity (mass fraction)
    return CP_DRY_AIR * (1.0 - q) + CP_WATER_VAPOUR * q


def refractive_index(wavelength_m: float, temperature_k: float,
                     pressure_pa: float, relative_humidity: float) -> float:
    """n of moist air, scaled from the Edlen standard by density ratio.

    (n - 1) is proportional to density (Gladstone-Dale). Water vapour is
    slightly less refractive per unit mass than dry air at 1064 nm; the
    -4.1e-8 * e/P term is the standard small humidity correction.
    """
    n_minus_1_std = refractivity_dry_standard(wavelength_m)
    rho = air_density(temperature_k, pressure_pa, relative_humidity)
    rho_std = air_density(T_STANDARD, P_STANDARD, 0.0)
    n_minus_1 = n_minus_1_std * (rho / rho_std)

    e = relative_humidity * saturation_vapour_pressure(temperature_k)
    n_minus_1 -= 4.1e-8 * (e / pressure_pa)
    return 1.0 + n_minus_1


def dn_dt_isobaric(wavelength_m: float, temperature_k: float,
                   pressure_pa: float, relative_humidity: float) -> float:
    """dn/dT at constant pressure, in K^-1.  NEGATIVE.

    Heating air at constant pressure lowers its density and therefore its
    refractivity: d(n-1)/dT = -(n-1)/T. This single negative number is why
    an absorbing beam digs a diverging lens into the air ahead of itself.

    At 1064 nm, 298 K, 1 atm this is about -8.9e-7 per kelvin.
    """
    n = refractive_index(wavelength_m, temperature_k, pressure_pa,
                         relative_humidity)
    return -(n - 1.0) / temperature_k


# ---------------------------------------------------------------------------
# Absorption  (PARAMETRISED FIT -- the weakest link in the whole model)
# ---------------------------------------------------------------------------
#
# At 1064 nm, clear-air absorption is dominated by the water-vapour continuum
# and weak H2O lines. There is no simple closed form; a defensible number needs
# a line-by-line HITRAN calculation, which this project does NOT do.
#
# Instead we use a two-term linear fit in absolute humidity that reproduces the
# commonly quoted range. Published total molecular absorption at 1.06 um for
# sea-level mid-latitude conditions spans roughly 0.02 km^-1 (cold and dry) to
# ~0.2 km^-1 (hot and humid, with absorbing aerosol).
#
# ALPHA_DRY and K_HUMIDITY below are chosen so that 25 C / 70% RH -- about
# 16 g/m^3 absolute humidity -- gives 0.10 km^-1, mid-range.
#
# THIS NUMBER SETS THE BLOOMING MAGNITUDE LINEARLY. Treat every blooming result
# as carrying the same relative uncertainty as alpha_abs, which is roughly a
# factor of two either way. `sweep_absorption()` in validate.py exists to make
# that sensitivity explicit rather than hidden.

ALPHA_DRY = 2.0e-5              # m^-1, dry-air floor at 1064 nm   [FIT]
K_HUMIDITY = 5.0e-6             # m^-1 per (g/m^3) of water vapour [FIT]


def absorption_coefficient(temperature_k: float, pressure_pa: float,
                           relative_humidity: float) -> float:
    """Molecular absorption coefficient alpha_abs at 1064 nm, in m^-1.

    PARAMETRISED FIT -- see the block comment above. Only the absorbed fraction
    heats the air; scattering is handled separately because it attenuates the
    beam without depositing heat.
    """
    w_g_per_m3 = absolute_humidity(temperature_k, relative_humidity) * 1000.0
    return ALPHA_DRY + K_HUMIDITY * w_g_per_m3


# ---------------------------------------------------------------------------
# Atmosphere bundle
# ---------------------------------------------------------------------------

@dataclass
class Atmosphere:
    """Everything the propagator needs to know about the air.

    Defaults describe a humid sea-level day: 25 C, 70% RH, 5 m/s crosswind,
    moderate optical turbulence.
    """

    temperature_k: float = 298.15
    pressure_pa: float = 101325.0
    relative_humidity: float = 0.70
    wind_speed: float = 5.0             # m/s, blowing toward +x
    cn2: float = 1.0e-15                # m^(-2/3), refractive index structure const
    outer_scale: float = 10.0           # m, von Karman L0
    alpha_scatter: float = 5.0e-5       # m^-1, extinction that does NOT heat

    # -- derived -----------------------------------------------------------

    def alpha_absorb(self) -> float:
        return absorption_coefficient(self.temperature_k, self.pressure_pa,
                                      self.relative_humidity)

    def alpha_total(self) -> float:
        """Total extinction: absorption (heats) + scattering (does not)."""
        return self.alpha_absorb() + self.alpha_scatter

    def density(self) -> float:
        return air_density(self.temperature_k, self.pressure_pa,
                           self.relative_humidity)

    def cp(self) -> float:
        return specific_heat_moist(self.temperature_k, self.pressure_pa,
                                   self.relative_humidity)

    def rho_cp(self) -> float:
        """Volumetric heat capacity, J/(m^3 K). Appears in every blooming term."""
        return self.density() * self.cp()

    def dn_dt(self, wavelength_m: float) -> float:
        return dn_dt_isobaric(wavelength_m, self.temperature_k,
                              self.pressure_pa, self.relative_humidity)

    def n0(self, wavelength_m: float) -> float:
        return refractive_index(wavelength_m, self.temperature_k,
                                self.pressure_pa, self.relative_humidity)

    def fried_parameter(self, wavelength_m: float, path_length: float) -> float:
        """Fried coherence length r0 for a horizontal path with uniform Cn^2.

        r0 = (0.423 k^2 Cn^2 L)^(-3/5).  Plane-wave convention.
        """
        if self.cn2 <= 0.0:
            return np.inf
        k = 2.0 * np.pi / wavelength_m
        return (0.423 * k * k * self.cn2 * path_length) ** (-3.0 / 5.0)

    def summary(self, wavelength_m: float = 1064e-9,
                path_length: float = 2000.0) -> dict:
        """Human-readable dump, used in provenance sidecars and the brief."""
        d = asdict(self)
        d.update({
            "absolute_humidity_g_m3":
                absolute_humidity(self.temperature_k,
                                  self.relative_humidity) * 1000.0,
            "alpha_absorb_per_km": self.alpha_absorb() * 1000.0,
            "alpha_scatter_per_km": self.alpha_scatter * 1000.0,
            "transmission_absorb_only":
                float(np.exp(-self.alpha_absorb() * path_length)),
            "transmission_total":
                float(np.exp(-self.alpha_total() * path_length)),
            "density_kg_m3": self.density(),
            "cp_J_kgK": self.cp(),
            "rho_cp_J_m3K": self.rho_cp(),
            "dn_dT_per_K": self.dn_dt(wavelength_m),
            "n0": self.n0(wavelength_m),
            "r0_m": self.fried_parameter(wavelength_m, path_length),
        })
        return d
