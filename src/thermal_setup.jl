# Shared set-up for src/thermal_validation.jl and src/heat_sources.jl: the data, the
# model, the experiments and the file names of the PyBaMM results of src/tspme_pybamm.py.
# Not meant to be run on its own.
#
# Cell heating of the SPMe with BatteryToolkit's CoreSurfaceThermal, compared with the
# LG M50 discharges of Brosa Planella, Sheikh & Widanage (2021), Electrochimica Acta 388,
# 138524 (data/brosaplanella-TEC-reduced-model). The experiments of their Figs. 8-10:
# discharge at 0.5C, 1C and 2C (1C = 5 A) to 2.5 V, then rest, at 0, 10 and 25 °C.
# The measured temperature is one thermocouple on the can, so it is compared with
# thermal.T_surf.
#
# Set-up as in their scripts/compare_TSPMe_data.py:
# - Chen2020 as in PyBaMM: Arrhenius exchange current densities (35 and 17.8 kJ/mol),
#   with the anode diffusivity and initial cathode concentration retuned per experiment
#   (set_experiment_parameters);
# - ambient and initial temperature = the mean measured cell temperature at the end of the
#   rest after the discharge (set_ambient_temperature);
# - cell 791 is left out of the comparison.
#
# Two sets of thermal parameters:
# - "default": the CoreSurfaceThermal defaults: temperature-dependent core heat capacity and
#   core-to-surface resistance from O'Regan et al. (2022), R_u = 13.8 K/W (this paper's h = 16
#   fit corrected for the extra heat of their 2021 model);
# - "paper fit": their lumped fit, h = 16 W/m²K and ρc_p = 2.32e6 J/m³K over the 2.42e-5 m³
#   cell (56.1 J/K), over the 5.31e-3 m² surface, with a negligible core-to-surface
#   resistance so that the two-node model behaves as their lumped one. PyBaMM 23.5 scales
#   the heat by A⋅L_x/V_cell = 0.852, but the 2021 TSPMe in their figures runs ~1.5 K
#   hotter than 23.5 with the same inputs: it probably had ~17 % more heat, which this
#   fit absorbed (see src/heat_sources.jl).

using CSV
using DataFrames
using ModelingToolkit
using ModelingToolkit: t_nounits as t
using ModelingToolkitStandardLibrary.Blocks
using ModelingToolkitStandardLibrary.Electrical
using BatteryToolkit
using OrdinaryDiffEq
using SciMLBase
using CairoMakie
using Printf

const datadir = joinpath(@__DIR__, "../data/brosaplanella-TEC-reduced-model/data")
const plotdir = joinpath(@__DIR__, "../plots/thermal")
mkpath(plotdir)
const outdir = joinpath(@__DIR__, "../output/thermal") # PyBaMM and model output (CSV)
mkpath(outdir)

const I1C = 5.0 # A
const temperatures = [0, 10, 25]
const Crates = [0.5, 1, 2]
rate_label(Crate) = isinteger(Crate) ? "$(Int(Crate))C" : "$(Crate)C"

# TSPMe results of src/tspme_pybamm.py, e.g. pybamm_T25_C0.5.csv and pybamm_T25_C1.csv
pybamm_file(T, Crate) = joinpath(outdir, "pybamm_T$(T)_C$(isinteger(Crate) ? Int(Crate) : Crate).csv")
const cells = Dict(0.5 => ["785", "786", "787", "788"], 1 => ["789", "790", "791", "792"], 2 => ["793", "794", "795", "796"])
const cells_ignore = ["791"]

# set_experiment_parameters of the paper
const cp0 = Dict(25 => 17150.0, 10 => 17750.0, 0 => 18150.0)
const Dn = Dict(
    (25, 0.5) => 0.9e-14, (25, 1) => 2e-14, (25, 2) => 6e-14,
    (10, 0.5) => 0.4e-14, (10, 1) => 1e-14, (10, 2) => 3e-14,
    (0, 0.5) => 0.22e-14, (0, 1) => 0.55e-14, (0, 2) => 1.5e-14,
)

const thermal_sets = [
    ("default", (C_c=47.5, dC_c=0.2616, C_s=2.07, R_c=0.999, dR_c=-0.001484, R_u=13.8)),
    ("paper fit", (C_c=2.32e6*2.42e-5 - 2.07, dC_c=0.0, C_s=2.07, R_c=0.01, dR_c=0.0, R_u=1/(16*5.31e-3))),
]

## Data

# The temperature columns as in process_experimental_data.clean_dataset
function cell_temperature_column(df)
    names_df = names(df)
    if "LogTemp002" in names_df || ("LogTemp001" in names_df && !("LogTempMid" in names_df))
        return "LogTemp001"
    else
        return "LogTempMid"
    end
end

function load_cell(cell, Crate, T)
    folder = "$(T)degC"
    rate = replace(string(Crate), "." => "p")
    rate = endswith(rate, "p0") ? rate[1:end-2] : rate
    file = joinpath(datadir, folder, "Cell$(cell)_$(rate)C_$(folder).csv")
    df = CSV.read(file, DataFrame; header=16, skipto=18)
    return DataFrame(
        t=Float64.(df[!, "Prog Time"]),
        v=Float64.(df[!, "Voltage"]),
        i=Float64.(df[!, "Current"]),
        temp=Float64.(df[!, cell_temperature_column(df)]),
    )
end

# get_idxs of the paper: rows before the start of a discharge at I_dch and before the start
# of a charge at I_ch (1-based, so row k is the last one before the jump)
function get_idxs(df, I_dch, I_ch)
    di = diff(df.i)
    idx_start = findall(x -> -1.05I_dch < x < -0.95I_dch, di)
    idx_end = findall(x -> 0.95I_ch < x < 1.05I_ch, di)
    return idx_start, idx_end
end

# The discharge and rest of each cell, with time from the start of the discharge
function experiment_data(Crate, T)
    segments = Dict{String,DataFrame}()
    T_end = Float64[]
    for cell in cells[Crate]
        df = load_cell(cell, Crate, T)
        idx_start, idx_end = get_idxs(df, Crate*I1C, I1C/3)
        if length(idx_end) > 1
            push!(T_end, df.temp[idx_end[2]+1])
        end
        stop = length(idx_end) > 1 ? idx_end[2] : nrow(df)
        seg = df[idx_start[1]:stop, :]
        seg.t .-= seg.t[1]
        segments[cell] = seg
    end
    return segments, sum(T_end)/length(T_end)
end

## Model

@parameters D_n = 3.3e-14 # Anode diffusivity, retuned per experiment

# Chen2020 as PyBaMM has it, with the anode diffusivity as a parameter. All transport and
# kinetic functions are set here explicitly: BatteryToolkit's Chen2020() currently returns
# the OKane2022 electrode and electrolyte objects (both files define the module globals
# n, p, e, and OKane2022.jl is included last), which carry Arrhenius factors that
# PyBaMM's Chen2020 only has on the exchange current densities.
function chen2020_pybamm()
    params = deepcopy(Chen2020())
    params.n.Dₖ = (c, T) -> D_n
    params.p.Dₖ = (c, T) -> 4.0e-15
    params.e.Dₑ = (c, T) -> 8.794e-11*(c/1000)^2 - 3.972e-10*(c/1000) + 4.862e-10
    params.e.σₑ = (c, T) -> 0.1297*(c/1000)^3 - 2.51*(c/1000)^1.5 + 3.329*(c/1000)
    params.n.j0 = (cₑ, c_surf, c_max, T) -> 6.48e-7*sqrt(cₑ*c_surf*(c_max - c_surf))*exp(35000/8.314*(1/298.15 - 1/T))
    params.p.j0 = (cₑ, c_surf, c_max, T) -> 3.42e-6*sqrt(cₑ*c_surf*(c_max - c_surf))*exp(17800/8.314*(1/298.15 - 1/T))
    return params
end

rest!(mod, obs, ctx, int) = (; Iin=0.0)

# Constant-current discharge until 2.5 V, then rest. Iin < 0 is discharge and Tin is the
# ambient temperature; both are inputs set per experiment.
function DischargeCell(; name, params, Qcell=5.0, T=298.15)
    D = Differential(t)
    ModelingToolkit.@variables begin
        Iin(t) = 0, [input=true]
        Tin(t) = T, [input=true]
    end

    @named cell = SPMe(params=params, Q=Qcell)
    @named source = Current()
    @named ground = Ground()
    @named thermal = CoreSurfaceThermal(T₀=T)

    eqs = [
        D(Iin) ~ 0
        D(Tin) ~ 0
        connect(source.n, cell.n)
        connect(source.p, cell.p)
        connect(ground.g, source.n)
        source.I.u ~ Iin
        thermal.T_amb.u ~ Tin
        connect(thermal.T, cell.T)
        thermal.Q.u ~ cell.Q_heat
    ]

    events = [[cell.v ~ 2.5] => (rest!, (; Iin))]

    return System(eqs, t; systems=[cell, source, ground, thermal], continuous_events=events, name)
end

@time @mtkcompile sys = DischargeCell(params=chen2020_pybamm())

const Nr = length(sys.cell.pe.c)

function initial_map(Crate, T, T_amb, thermal_params)
    T0 = 273.15 + T_amb
    return [
        sys.Iin => -Crate*I1C,
        sys.Tin => T0,
        sys.thermal.T_core => T0,
        sys.thermal.T_surf => T0,
        sys.cell.pe.c => fill(cp0[T], Nr),
        sys.cell.ne.D_n => Dn[(T, Crate)],
        # sys.thermal.C_c => thermal_params.C_c,
        # sys.thermal.dC_c => thermal_params.dC_c,
        # sys.thermal.C_s => thermal_params.C_s,
        # sys.thermal.R_c => thermal_params.R_c,
        # sys.thermal.dR_c => thermal_params.dR_c,
        # sys.thermal.R_u => thermal_params.R_u,
    ]
end

prob = ODEProblem(sys, initial_map(1, 25, 25.0, thermal_sets[1][2]), (0.0, 3600.0))

function simulate_experiment(Crate, T, T_amb, thermal_params, t_end)
    m = initial_map(Crate, T, T_amb, thermal_params)
    nprob = remake(prob; u0=m[1:5], p=m[6:end], tspan=(0.0, t_end))
    return solve(nprob, QNDF(); reltol=1e-6, abstol=1e-8, saveat=10.0, maxiters=1e7)
end
