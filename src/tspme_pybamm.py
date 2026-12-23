"""
PyBaMM's TSPMe for the LG M50 discharges of Brosa Planella, Sheikh & Widanage (2021):
0.5C, 1C and 2C at 0, 10 and 25 degC, for src/thermal_validation.jl (voltage and
temperature against the data) and src/heat_sources.jl (heat sources).

Set-up of their scripts/compare_TSPMe_data.py: SPMe with lumped thermal model and
integrated electrolyte conductivity, Chen2020 with their per-experiment anode diffusivity
and initial cathode concentration, ambient = measured cell temperature, and the fitted
h = 16 W/m2K and rho*cp_eff = 2.32e6 J/m3K. Their set_experiment_parameters and
set_ambient_temperature are imported from data/brosaplanella-TEC-reduced-model; their
set_thermal_parameters uses an API that PyBaMM 23.5 no longer has, so it is redone here.

Needs PyBaMM 23.x, numpy and pandas (written against 23.5). Run from the repository root:

    <python with pybamm> src/tspme_pybamm.py

Writes output/thermal/pybamm_T<T>_C<C>.csv (C as 0.5, 1, 2) with time, voltage, current, temperature and
the heat terms (in W/m3 and W).
"""

import os
import sys

import numpy as np
import pybamm

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "data", "brosaplanella-TEC-reduced-model"))
from tec_reduced_model.set_parameters import (  # noqa: E402
    set_ambient_temperature,
    set_experiment_parameters,
)

out = os.path.join(root, "output", "thermal")
os.makedirs(out, exist_ok=True)

# (ambient in degC, C-rate); integer C-rates, as the paper's data import formats them
cases = [(T, Crate) for T in (0, 10, 25) for Crate in (0.5, 1, 2)]

components = [
    ("Negative current collector", "Negative current collector thickness [m]"),
    ("Negative electrode", "Negative electrode thickness [m]"),
    ("Separator", "Separator thickness [m]"),
    ("Positive electrode", "Positive electrode thickness [m]"),
    ("Positive current collector", "Positive current collector thickness [m]"),
]

variables = {
    "t": "Time [s]",
    "V": "Terminal voltage [V]",
    "I": "Current [A]",
    "T": "X-averaged cell temperature [K]",
    "Q_vol": "Volume-averaged total heating [W.m-3]",
    "Q_tot_x": "X-averaged total heating [W.m-3]",
    "Q_ohm": "X-averaged Ohmic heating [W.m-3]",
    "Q_irr": "X-averaged irreversible electrochemical heating [W.m-3]",
    "Q_rev": "X-averaged reversible heating [W.m-3]",
    "W_ohm": "Ohmic heating [W]",
    "W_irr": "Irreversible electrochemical heating [W]",
    "W_rev": "Reversible heating [W]",
    "W_tot": "Total heating [W]",
}


def set_thermal_parameters(param, h, rho_cp):
    """Scale all specific heat capacities so that the stack's rho*cp_eff is rho_cp."""

    def value(key):
        v = param[key]
        return v(298.15) if callable(v) else v

    L = sum(param[thickness] for _, thickness in components)
    rho_cp_eff = (
        sum(
            value(f"{c} density [kg.m-3]")
            * value(f"{c} specific heat capacity [J.kg-1.K-1]")
            * param[thickness]
            for c, thickness in components
        )
        / L
    )
    factor = rho_cp / rho_cp_eff
    for c, _ in components:
        key = f"{c} specific heat capacity [J.kg-1.K-1]"
        v = param[key]
        param[key] = (lambda g: (lambda T: factor * g(T)))(v) if callable(v) else factor * v
    param["Total heat transfer coefficient [W.m-2.K-1]"] = h
    return param


model = pybamm.lithium_ion.SPMe(
    options={
        "thermal": "lumped",
        "dimensionality": 0,
        "cell geometry": "arbitrary",
        "electrolyte conductivity": "integrated",
    },
    name="TSPMe",
)

for T, Crate in cases:
    param = pybamm.ParameterValues("Chen2020")
    param = set_thermal_parameters(param, 16, 2.32e6)
    param = set_experiment_parameters(param, Crate, T)
    param = set_ambient_temperature(param, Crate, T)

    experiment = pybamm.Experiment(
        [f"Discharge at {Crate}C until 2.5 V (5 seconds period)", "Rest for 2 hours"],
        period="30 seconds",
    )
    solution = pybamm.Simulation(model, parameter_values=param, experiment=experiment).solve()

    columns = [solution[name].entries for name in variables.values()]
    filename = os.path.join(out, f"pybamm_T{T}_C{Crate:g}.csv")
    np.savetxt(filename, np.column_stack(columns), delimiter=",", header=",".join(variables), comments="")
    T_amb = param["Ambient temperature [K]"] - 273.15
    print(f"{T} degC, {Crate}C: ambient {T_amb:.2f} degC, end {columns[0][-1]:.0f} s -> {filename}")
