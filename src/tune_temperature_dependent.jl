# =============================================================================
#  Temperature-dependent two-stage tuner: calendar → cyclic
# =============================================================================
#
#  Every tuned degradation parameter p is a polynomial in temperature, and the
#  polynomial coefficients are what the optimiser fits:
#
#      g(p(T)) = c₀ + c₁·x + c₂·x²,     x = (T − 25 °C) / 20 K
#
#  with g = log10 for rate constants (so a linear polynomial is ≈ Arrhenius) and
#  g = identity for exponents / transfer coefficients. The degree (0, 1 or 2) is
#  set per parameter (TDEP_DEGREE, TDEP_DEGREE_OVERRIDES).
#
#  Stage 1 (calendar, Kuzhiyil, 0/25/45 °C × 30/50/80 % SoC) fits the SEI
#  parameters α, k_sei, D_ec to the relative capacity fade.
#  Stage 2 (cyclic, Kirkaldy, Expt 1-3 at 10/25/40 °C) keeps the calendar
#  polynomials fixed (evaluated at each cyclic cell temperature) and fits plating,
#  cracking, stress-driven LAM and cathode dissolution to LAM_PE, LAM_NE, LLI,
#  relative capacity and the 0.1 s resistance increase ΔR.
#
#  Cathode dissolution is tuned in the cyclic stage: in the SPMe it only removes
#  cathode active material (LAMₚ) and does not enter C_cell, and the calendar
#  data contain no cathode LAM, so the calendar stage cannot identify it.
#  Ediss is fixed (model default, 4 V) because only i₀·exp(-F·Ediss/RT) is
#  identifiable; b_cr is fixed because it is degenerate with k_cr.
#
#  Loss (per candidate, smaller is better):
#    r     = (model − data) / σ_q                 (σ_q per quantity, see SIGMA)
#    ρ(r)  = r² / (1 + r²/r_cap²)                 (≈ r² for normal errors, bounded by r_cap²)
#    L_c   = Σ_q w_q · mean_k ρ(r_qk) / Σ_q w_q    (per experiment, each quantity weighted equally
#                                                  regardless of how many RPTs it has)
#    L     = mean over experiments of L_c
#  Points the simulation did not reach (solver failure, wall-clock limit, abort)
#  get ρ = 2·r_cap², and an unfinished run adds 2·r_cap² × (fraction not simulated),
#  so a crashed candidate always ranks below a completed one.
#  L ≈ 1 means the fit is within σ everywhere.
#
#  Data: the Kirkaldy "Expt N - TdegC - Processed Data.csv" files stack the replicate
#  cells one after the other (ageing set restarts at 0); every cell is fitted, with
#  capacity and resistance relative to that cell's own first RPT. Cyclic RPTs are
#  matched to the model by charge throughput by default (TDEP_ALIGN=throughput):
#  the model cycles continuously at the same currents as the ageing sets
#  (≈54 A·h/day), whereas "Days of degradation" also counts RPT and idle days.
#
#  SoC windows: the SPMe's `soc` is counted charge, d(soc)/dt = I / Q_NOM, as on the
#  cycler. The Kirkaldy ageing sets move a fixed charge per cycle over the whole life
#  (2.93 A·h for 0-30 %, 1.47 A·h for 70-85 % and 85-100 %, i.e. window × 4.89 A·h × 2),
#  so the window is not rescaled with the ageing capacity. The counter is reset to 0
#  whenever the cell reaches 2.5 V and to 1 at 4.2 V. A bound at 0 % or 100 % is the
#  voltage limit itself (discharge until 2.5 V / charge until 4.2 V), so the counted
#  bound is moved out of reach (see case_u0). A window with both bounds inside (70-85 %)
#  never meets a voltage limit, and side reactions make the counter drift against the
#  real lithiation; it is reset by a full discharge to 2.5 V every TDEP_REANCHOR_AH of
#  throughput (≈ one ageing set, 753-760 A·h in the data). Calendar cells are charged by
#  soc_max · Q_NOM from 2.5 V. Not modelled: the CV phase at 4.2 V (the model's 100 %
#  is the end of the C/3 constant-current charge) and the cycling inside the RPTs.
#
#  Cell heating (TDEP_THERMAL=true, default): the SPMe is coupled to BatteryToolkit's
#  CoreSurfaceThermal, a two-state core/surface RC model driven by the cell's heat
#  generation. Tin is then the chamber temperature (the nominal 0/25/45 or 10/25/40 °C),
#  the electrochemistry and ageing see thermal.T_core, and both thermal states start at
#  the chamber temperature. The temperature polynomials are still evaluated at the
#  experiment temperature T_C (the measured mean cell temperature of the cyclic sets
#  with TDEP_MEASURED_TEMPERATURE=true, else the chamber temperature). With
#  TDEP_THERMAL=false the cell is isothermal at T_C, as before.
#
#  Optimiser: CMA-ES (CMAEvolutionStrategy.jl) on the coefficients rescaled to
#  the unit box. Each generation evaluates popsize × n_experiments simulations in
#  parallel on Distributed workers (or threads if there are no workers).
#
# -----------------------------------------------------------------------------
#  Running
# -----------------------------------------------------------------------------
#  Once, before the first run (also on the cluster, so workers don't precompile):
#      julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
#
#  Laptop / single node (threads, one compiled model shared by all threads):
#      julia --project=. -t 8 src/tune_temperature_dependent.jl
#  Single node with separate processes (more robust scaling than threads):
#      TDEP_WORKERS=8 julia --project=. src/tune_temperature_dependent.jl
#
#  SLURM (one worker per task, launched with srun by SlurmClusterManager):
#      #!/bin/bash
#      #SBATCH --job-name=tdep
#      #SBATCH --ntasks=128              # = number of workers (simulations in parallel)
#      #SBATCH --cpus-per-task=1
#      #SBATCH --mem-per-cpu=4G          # ≈ 2.5 GB per worker; the GC heap hint is set to 60 % of this
#      #SBATCH --time=72:00:00
#      cd $SLURM_SUBMIT_DIR
#      export TDEP_MAXTIME_HOURS=70      # stop CMA-ES before the wall time runs out
#      julia --project=. src/tune_temperature_dependent.jl
#
#  Output goes to output/tdep_<timestamp>/ (TDEP_OUTPUT to override):
#      log.txt                      progress log (also echoed to stdout)
#      <stage>_history.csv          one row per generation
#      <stage>_best.json            best coefficients so far (updated every generation,
#                                   usable for TDEP_RESUME_<STAGE> / TDEP_CALENDAR_RESULT)
#      <stage>_parameters.txt       physical parameter values per temperature, ready to
#                                   paste into run.jl
#      <stage>_<case>_points.csv    data vs model at every data point of the best fit
#      <stage>_<case>_daily.csv     daily model trajectories of the best fit
#  Plots of the fit: julia --project=. -t 8 src/plot_temperature_dependent.jl <output dir>
#
#  Environment variables (defaults in brackets):
#      TDEP_STAGES               stages to run, "calendar,cyclic"            [calendar,cyclic]
#      TDEP_CALENDAR_RESULT      calendar_best.json to use when only running cyclic
#      TDEP_RESUME_CALENDAR      best.json to warm-start the calendar stage
#      TDEP_RESUME_CYCLIC        best.json to warm-start the cyclic stage
#      TDEP_DEGREE               default polynomial degree 0/1/2             [1]
#      TDEP_DEGREE_OVERRIDES     e.g. "m_cr=0,k_sei=2"
#      TDEP_TEMPERATURE_VARIABLE "celsius" (x ∝ T) or "inverse" (x ∝ 1/T)   [celsius]
#      TDEP_POPSIZE              CMA-ES population, 0 = fill all workers     [0]
#      TDEP_SIGMA0               initial CMA-ES step in the unit box         [0.25]
#      TDEP_MAXITER_CALENDAR     CMA-ES generations                         [150]
#      TDEP_MAXITER_CYCLIC       CMA-ES generations                         [250]
#      TDEP_MAXTIME_HOURS        wall-time budget per stage (0 = none)       [0]
#      TDEP_SEED                 RNG seed                                    [1234]
#      TDEP_CALENDAR_T_END_DAYS  simulated calendar days (data go to ~755)   [760]
#      TDEP_CYCLIC_T_END_DAYS    simulated cyclic days (≈ 8100 A·h)          [150]
#      TDEP_ALIGN                cyclic data matched by "throughput" or "days" [throughput]
#      TDEP_MEASURED_TEMPERATURE use measured cyclic cell temperatures       [true]
#                                (for the polynomials; with TDEP_THERMAL also the
#                                chamber temperature drives the thermal model)
#      TDEP_THERMAL              core/surface heating model (false = isothermal) [true]
#      TDEP_SLOW_FACTOR          a simulation is stopped after this many times the
#                                typical time of its experiment (previous generation) [5]
#      TDEP_MIN_SIM_MINUTES      ... but never before                        [5]
#      TDEP_MAX_SIM_MINUTES      ... and always after                        [120]
#      TDEP_WORKERS              local worker processes when not under SLURM [0]
#      TDEP_WORKER_HEAP          --heap-size-hint per worker      [60 % of SLURM_MEM_PER_CPU, else 3G]
#      TDEP_SOLVER               ODE solver: QNDF, FBDF, Rodas5P, Rodas4P    [QNDF]
#      TDEP_JACOBIAN             "sparse" (ForwardDiff with sparsity pattern, KLU),
#                                "dense" (ForwardDiff, dense LU) or "sparse_analytic"
#                                (symbolic; NaN at zero stress when m_LAM < 1)  [sparse]
#      TDEP_RELTOL / TDEP_ABSTOL solver tolerances                        [1e-5 / 1e-8]
#                                (1e-3 gives errors of >10σ in Q and LAM_PE after 150 days
#                                of the 70-85 % window; 1e-5 stays below 0.2σ)
#      TDEP_EVENT_INTERP_POINTS  extra points per step checked for SoC/voltage events [0]
#      TDEP_SAVE_EVENTS          also save the state at every cyclic event   [false]
#                                (true is the old behaviour: ~50-350 MB per solution and a
#                                ΔR biased by the points right at the current reversals)
#      TDEP_CYCLIC_SAVE_HOURS    save interval of the cyclic solution        [1]
#      TDEP_REANCHOR_AH          cyclic windows with both bounds inside (0, 1) get a full
#                                discharge to 2.5 V after every this much throughput to reset
#                                the counter, as the RPTs did (0 = never)   [757]
#      TDEP_OUTPUT               output directory                            [output/tdep_<timestamp>]
#      TDEP_SMOKE                tiny run to check the plumbing              [false]
# =============================================================================

# One BLAS/MKL thread per process: every worker runs its own simulation, and LinearSolve's
# MKL LU ignores BLAS.set_num_threads. Must be set before MKL is first used.
for v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    ENV[v] = get(ENV, v, "1")
end

using Distributed
using Dates, Printf, Statistics, LinearAlgebra
using CSV, DataFrames, MAT, JSON
using ModelingToolkit
using ModelingToolkit: t_nounits as t
using ModelingToolkitStandardLibrary.Blocks
using ModelingToolkitStandardLibrary.Electrical
using BatteryToolkit
using Setfield
using OrdinaryDiffEq
using SciMLBase
using SymbolicIndexingInterface
using CMAEvolutionStrategy
using SlurmClusterManager

const DAY = 24 * 3600.0
const DATA_DIR = joinpath(@__DIR__, "..", "data")

# Cell and protocol (same as the existing tuners)
const Q_CELL = 4.96               # A·h, model capacity used by the tuners
const I_INITIAL = -5.0            # A, initial full discharge
const I_CHARGE = 0.3 * 4.89       # A
const I_DISCHARGE = 4.89          # A
const Q_NOM = 4.89                # A·h, capacity that SoC is counted in (Kirkaldy: A·h per cycle / (2 × window))
const UNREACHABLE_AH = 1e12       # A·h, "never" for the throughput of the next counter reset

# Polynomial temperature variable
const T_REF_C = 25.0
const T_SCALE = 20.0

# Noise scale per quantity (data units): residuals are divided by these
const SIGMA = Dict(
    :Q    => 0.005,   # relative capacity C/C₀ (0.5 % of capacity)
    :LAMp => 0.01,    # fraction
    :LAMn => 0.01,    # fraction
    :LLI  => 0.01,    # fraction
    :dR   => 0.001,   # Ω, increase of the 0.1 s resistance (R₀ ≈ 27 mΩ)
)

# Weight per quantity and stage. Calendar LAMn is off: the model has no calendar
# anode-LAM mechanism (stress-driven LAM needs cycling), so it would only add a
# constant to the loss.
const WEIGHTS = Dict(
    :calendar => Dict(:Q => 1.0, :LAMn => 0.0),
    :cyclic   => Dict(:Q => 1.0, :LAMp => 1.0, :LAMn => 1.0, :LLI => 1.0, :dR => 1.0),
)

const R_CAP = 30.0                  # residual (in σ) where the loss starts to saturate
const RHO_MISSING = 2 * R_CAP^2     # loss of a data point the simulation did not reach

# =============================================================================
#  Configuration
# =============================================================================

envstr(k, d) = get(ENV, k, d)
envint(k, d) = parse(Int, get(ENV, k, string(d)))
envfloat(k, d) = parse(Float64, get(ENV, k, string(d)))
envbool(k, d) = lowercase(get(ENV, k, string(d))) in ("1", "true", "yes")

"GC heap hint per worker: 60 % of the SLURM memory per CPU (MB), else 3 GB"
function default_worker_heap()
    mb = tryparse(Int, get(ENV, "SLURM_MEM_PER_CPU", ""))
    mb === nothing && return "3G"
    return string(round(Int, 0.6 * mb)) * "M"
end

function load_config()
    smoke = envbool("TDEP_SMOKE", false)
    overrides = Dict{String,Int}()
    for kv in split(envstr("TDEP_DEGREE_OVERRIDES", ""), ',', keepempty=false)
        k, v = split(kv, '=')
        overrides[strip(k)] = parse(Int, strip(v))
    end
    return (
        smoke = smoke,
        stages = Symbol.(strip.(split(envstr("TDEP_STAGES", "calendar,cyclic"), ','))),
        calendar_result = envstr("TDEP_CALENDAR_RESULT", ""),
        resume = Dict(:calendar => envstr("TDEP_RESUME_CALENDAR", ""),
                      :cyclic => envstr("TDEP_RESUME_CYCLIC", "")),
        degree = envint("TDEP_DEGREE", 1),
        degree_overrides = overrides,
        temperature_variable = Symbol(envstr("TDEP_TEMPERATURE_VARIABLE", "celsius")),
        popsize = envint("TDEP_POPSIZE", smoke ? 3 : 0),
        sigma0 = envfloat("TDEP_SIGMA0", 0.25),
        sigma0_resume = envfloat("TDEP_SIGMA0_RESUME", 0.1),
        maxiter = Dict(:calendar => envint("TDEP_MAXITER_CALENDAR", smoke ? 1 : 150),
                       :cyclic => envint("TDEP_MAXITER_CYCLIC", smoke ? 1 : 250)),
        maxtime_hours = envfloat("TDEP_MAXTIME_HOURS", 0.0),
        seed = envint("TDEP_SEED", 1234),
        t_end_days = Dict(:calendar => envfloat("TDEP_CALENDAR_T_END_DAYS", smoke ? 30.0 : 760.0),
                          :cyclic => envfloat("TDEP_CYCLIC_T_END_DAYS", smoke ? 1.0 : 150.0)),
        align = Symbol(envstr("TDEP_ALIGN", "throughput")),
        measured_temperature = envbool("TDEP_MEASURED_TEMPERATURE", true),
        thermal = envbool("TDEP_THERMAL", true),
        max_sim_minutes = envfloat("TDEP_MAX_SIM_MINUTES", smoke ? 20.0 : 120.0),
        min_sim_minutes = envfloat("TDEP_MIN_SIM_MINUTES", smoke ? 1.0 : 5.0),
        slow_factor = envfloat("TDEP_SLOW_FACTOR", 5.0),
        workers = envint("TDEP_WORKERS", 0),
        worker_heap = envstr("TDEP_WORKER_HEAP", default_worker_heap()),
        solver = envstr("TDEP_SOLVER", "Rodas5P"),
        jacobian = Symbol(envstr("TDEP_JACOBIAN", "sparse")),
        reltol = envfloat("TDEP_RELTOL", 1e-5),
        abstol = envfloat("TDEP_ABSTOL", 1e-8),
        event_interp_points = envint("TDEP_EVENT_INTERP_POINTS", 0),
        save_events = envbool("TDEP_SAVE_EVENTS", false),
        cyclic_save_hours = envfloat("TDEP_CYCLIC_SAVE_HOURS", 1.0),
        reanchor_ah = envfloat("TDEP_REANCHOR_AH", 757.0),
        output = envstr("TDEP_OUTPUT", joinpath(@__DIR__, "..", "output",
                        "tdep_" * Dates.format(now(), "yyyymmdd-HHMMSS"))),
        # smoke runs use only a subset of the experiments
        case_subset = smoke ? [1, 9] : Int[],
    )
end

# =============================================================================
#  Model
# =============================================================================

# Imperative affects. The voltage limits always act and reset the SPMe's SoC counter
# (0 at 2.5 V, 1 at 4.2 V). The SoC-window events act only once the counter is
# "armed", i.e. after the first full discharge to 2.5 V (and again after each reset
# discharge), so they are ignored while the cell is being discharged to empty.
function tdep_at_vmin!(mod, obs, ctx, integ)
    @set! mod.Iin = I_CHARGE
    @set! mod.soc = 0.0
    @set! mod.armed = 1.0
    return mod
end

function tdep_at_vmax!(mod, obs, ctx, integ)
    @set! mod.Iin = -I_DISCHARGE
    @set! mod.soc = 1.0
    return mod
end

function tdep_charge_at_socmin!(mod, obs, ctx, integ)
    if obs.armed > 0.5
        @set! mod.Iin = I_CHARGE
    end
    return mod
end

function tdep_discharge_at_socmax!(mod, obs, ctx, integ)
    if obs.armed > 0.5
        @set! mod.Iin = -I_DISCHARGE
    end
    return mod
end

function tdep_rest!(mod, obs, ctx, integ)
    if obs.armed > 0.5 && mod.Iin > 0
        @set! mod.Iin = 0.0
    end
    return mod
end

"Counter reset (cyclic): disarm the window and discharge to 2.5 V, where tdep_at_vmin! re-arms it"
function tdep_reanchor!(mod, obs, ctx, integ)
    @set! mod.Qt_next = mod.Qt_next + obs.Qt_step
    @set! mod.armed = 0.0
    @set! mod.Iin = -I_DISCHARGE
    return mod
end

"""
SPMe + current source. `calendar=true`: discharge to 2.5 V, charge to `soc_max`, rest.
`calendar=false`: discharge to 2.5 V, then cycle between `soc_min`/`soc_max` (or the
voltage limits). Operating conditions are D(x) ~ 0 states so that each experiment
sets them through `u0` (see `case_u0`).

`thermal=true`: `Tin` is the ambient (chamber) temperature of a CoreSurfaceThermal model
heated by `cell.Q_heat`, and the cell sees its core temperature. `thermal=false`: the cell
is isothermal at `Tin`.

The window is on the SPMe's counted SoC `cell.soc` (in units of Q_NOM), which the
voltage-limit events reset to 0 and 1.
"""
function TdepCell(; name, calendar::Bool, thermal::Bool, params=OKane2022(), Qcell=Q_CELL)
    D = Differential(t)
    ModelingToolkit.@variables begin
        Iin(t) = 0, [input = true]
        Tin(t) = 298.15, [input = true]
        soc_min(t) = 0.0, [input = true]
        soc_max(t) = 0.3, [input = true]
        armed(t) = 0.0                # 1 once the counter has been reset at 2.5 V
        Qt_next(t) = UNREACHABLE_AH   # throughput of the next counter reset (cyclic)
        Qt_step(t) = UNREACHABLE_AH   # throughput between counter resets (cyclic)
        V(t)
        I(t)
    end

    @named cell = SPMe(params=params, Q=Qcell, Q_nom=Q_NOM)
    @named source = Current()
    @named ground = Ground()

    eqs = [
        V ~ cell.v
        I ~ cell.i
        D(Tin) ~ 0
        D(Iin) ~ 0
        D(soc_min) ~ 0
        D(soc_max) ~ 0
        D(armed) ~ 0
        D(Qt_next) ~ 0
        D(Qt_step) ~ 0
        connect(source.n, cell.n)
        connect(source.p, cell.p)
        connect(ground.g, source.n)
        source.I.u ~ Iin
    ]
    systems = [cell, source, ground]
    if thermal
        thermal_model = CoreSurfaceThermal(name=:thermal)
        append!(eqs, [thermal_model.T_amb.u ~ Tin,
                      connect(thermal_model.T, cell.T),
                      thermal_model.Q.u ~ cell.Q_heat])
        push!(systems, thermal_model)
    else
        push!(eqs, cell.T.u ~ Tin)
    end

    soc = cell.soc
    events = if calendar
        [
            [cell.v ~ 2.5] => (tdep_at_vmin!, (; Iin, soc, armed)),
            [soc ~ soc_max] => (tdep_rest!, (; Iin), (; armed)),
        ]
    else
        [
            [cell.v ~ 2.5] => (tdep_at_vmin!, (; Iin, soc, armed)),
            [cell.v ~ 4.2] => (tdep_at_vmax!, (; Iin, soc)),
            [soc ~ soc_min] => (tdep_charge_at_socmin!, (; Iin), (; armed)),
            [soc ~ soc_max] => (tdep_discharge_at_socmax!, (; Iin), (; armed)),
            [cell.Qt_Ah ~ Qt_next] => (tdep_reanchor!, (; Iin, armed, Qt_next), (; Qt_step)),
        ]
    end

    return System(eqs, t; systems=systems, continuous_events=events, name=name)
end

"""
Initial operating conditions of `case` for the compiled system `sys` (with the thermal
model: ambient and both thermal states at the chamber temperature). A window bound at 0 % or 100 % is the voltage limit itself, as on the cycler (discharge
until 2.5 V / charge until 4.2 V), so the counted bound is moved out of reach. Only a
window with both bounds inside (0, 1) gets the periodic counter reset.
"""
function case_u0(sys, case)
    smax = case.soc_max >= 1 ? 2.0 : case.soc_max
    if CFG.thermal
        # chamber temperature; the cell starts in equilibrium with it (remake with
        # build_initializeprob=false would otherwise keep the 298.15 K default)
        Tamb = 273.15 + case.T_amb_C
        u0 = Pair{Any,Float64}[sys.Iin => I_INITIAL, sys.Tin => Tamb, sys.soc_max => smax,
                               sys.thermal.T_core => Tamb, sys.thermal.T_surf => Tamb]
    else
        u0 = Pair{Any,Float64}[sys.Iin => I_INITIAL, sys.Tin => 273.15 + case.T_C, sys.soc_max => smax]
    end
    if case.stage == :cyclic
        smin = case.soc_min <= 0 ? -1.0 : case.soc_min
        inner = case.soc_min > 0 && case.soc_max < 1 && CFG.reanchor_ah > 0
        step = inner ? CFG.reanchor_ah : UNREACHABLE_AH
        append!(u0, [sys.soc_min => smin, sys.Qt_step => step, sys.Qt_next => step])
    end
    return u0
end

# One compiled system per stage per process, built on first use
const MODELS = Dict{Symbol,Any}()
const MODEL_LOCK = ReentrantLock()

const SOLVERS = Dict("QNDF" => QNDF, "FBDF" => FBDF, "Rodas5P" => Rodas5P, "Rodas4P" => Rodas4P,
                     "Rodas23W" => Rodas23W)
solver_alg() = SOLVERS[CFG.solver]()

"""
The MTK problem with modified event callbacks:
- `interp_points`: by default the event conditions (an observed-function evaluation each) are
  also checked at 10 interpolated points inside every step, to catch a double crossing within
  one step. The current is constant between events, so checking the step end points (0) gives
  the same events and saves ≈10 % of the run time.
- `save`: by default the state is saved just before and after every event (two points per
  SoC/voltage switch, ~45k-390k points over 150 cyclic days).
"""
function with_event_options(prob; interp_points, save)
    cb = get(prob.kwargs, :callback, nothing)
    function f(c)
        c = Setfield.@set c.interp_points = interp_points
        return Setfield.@set c.save_positions = BitVector([save, save])
    end
    newcb = if cb isa SciMLBase.AbstractContinuousCallback
        f(cb)
    elseif cb isa SciMLBase.CallbackSet
        SciMLBase.CallbackSet(map(f, cb.continuous_callbacks)..., cb.discrete_callbacks...)
    else
        return prob
    end
    kw = merge(NamedTuple(prob.kwargs), (callback=newcb,))
    return ODEProblem{SciMLBase.isinplace(prob)}(prob.f, prob.u0, prob.tspan, prob.p, prob.problem_type; kw...)
end

"Drop a compiled stage model (the compiled code stays, the system and problem are freed)"
function release_model!(stage::Symbol)
    lock(MODEL_LOCK) do
        delete!(MODELS, stage)
    end
    GC.gc()
    return nothing
end

function get_model(stage::Symbol)
    lock(MODEL_LOCK) do
        get!(MODELS, stage) do
            t0 = time()
            sys = mtkcompile(TdepCell(name=:sys, calendar=(stage == :calendar), thermal=CFG.thermal))
            u0 = [sys.Iin => I_INITIAL, sys.Tin => 298.15, sys.soc_min => 0.0, sys.soc_max => 0.3]
            # Sparse Jacobian (≈18 % non-zero, KLU) instead of a dense LU: ≈1.5× faster. The
            # symbolic Jacobian is not faster and gives NaN where the stress-driven LAM rate
            # β·σ^m is differentiated at zero stress with m < 1 (ForwardDiff gives 0 there).
            CFG.jacobian in (:sparse, :dense, :sparse_analytic) || error("unknown TDEP_JACOBIAN $(CFG.jacobian)")
            prob = ODEProblem(sys, u0, (0.0, DAY); sparse=CFG.jacobian != :dense,
                              jac=CFG.jacobian == :sparse_analytic)
            # (the calendar model has only two events: keep saving them)
            prob = with_event_options(prob; interp_points=CFG.event_interp_points,
                                      save=stage == :calendar || CFG.save_events)
            getters = (
                C = getsym(sys, sys.cell.C_cell),
                LAMp = getsym(sys, sys.cell.LAMₚ),
                LAMn = getsym(sys, sys.cell.LAMₙ),
                LLI = getsym(sys, sys.cell.LLI),
                Qt = getsym(sys, sys.cell.Qt_Ah),
                Ri = getsym(sys, sys.cell.Rᵢ),
                I = getsym(sys, sys.I),
                Iin = getsym(sys, sys.Iin),
                # capacity-loss contributions (C_cell = Q − their sum), only used for exports/plots
                Qsei = getsym(sys, sys.cell.sei.Q_loss),
                Qpl = getsym(sys, sys.cell.plating.Q_loss),
                Qcr = getsym(sys, sys.cell.cracking_n.Q_sei),
                QlamP = getsym(sys, sys.cell.lam_p.Q_loss),
                QlamN = getsym(sys, sys.cell.lam_n.Q_loss),
                # cell temperature (K): the core and can of the thermal model, else the input
                Tcore = getsym(sys, CFG.thermal ? sys.thermal.T_core : sys.Tin),
                Tsurf = getsym(sys, CFG.thermal ? sys.thermal.T_surf : sys.Tin),
            )
            @info "[$(myid())] compiled $stage model in $(round(time() - t0, digits=1)) s"
            (; sys, prob, getters)
        end
    end
end

# =============================================================================
#  Temperature-dependent parameters
# =============================================================================

struct TSpec
    name::String
    path::Vector{Symbol}   # property path from the compiled system
    logscale::Bool         # polynomial in log10(p) instead of p
    lo::Float64            # physical bounds of p (the polynomial is clamped to these)
    hi::Float64
    guess::Float64         # initial guess at 25 °C
end

# Calendar: guesses from the previous 25 °C fit, bounds widened by a decade in log space
const CALENDAR_SPECS = [
    TSpec("alpha_sei", [:cell, :α],     false, 0.05,  0.95,  0.385),
    TSpec("k_sei",     [:cell, :k_sei], true,  1e-19, 1e-13, 4.55e-16),
    TSpec("D_ec",      [:cell, :D_ec],  true,  1e-25, 1e-19, 2.93e-22),
]

# Cyclic: guesses from the previous 25 °C fit (cyclic_ageing_no_exp1.jl). Lower bounds
# of the rates are extended because the old fits sat on them.
const CYCLIC_SPECS = [
    TSpec("k_plating",     [:cell, :plating, :k_plating],    true,  1e-16, 1e-6, 1e-12),
    TSpec("alpha_plating", [:cell, :plating, :α_plating],    false, 0.3,   0.7,  0.58),
    TSpec("gamma0",        [:cell, :plating, :γ₀],           true,  1e-12, 1e-3, 1e-9),
    TSpec("k_cr",          [:cell, :cracking_n, :k_cr],      true,  1e-27, 1e-17, 1e-22),
    TSpec("m_cr",          [:cell, :cracking_n, :m_cr],      false, 1.5,   4.0,  2.2),
    TSpec("beta_LAM_n",    [:cell, :lam_n, :β_LAM],          true,  1e-13, 1e-4, 2.4e-7),
    TSpec("m_LAM_n",       [:cell, :lam_n, :m_LAM],          false, 0.5,   3.0,  1.0),
    TSpec("beta_LAM_p",    [:cell, :lam_p, :β_LAM],          true,  1e-13, 1e-4, 1.7e-7),
    TSpec("m_LAM_p",       [:cell, :lam_p, :m_LAM],          false, 0.5,   3.0,  1.05),
    TSpec("i0_diss",       [:cell, :cathode_diss, :i₀],      true,  1e-18, 1e-8, 1e-13),
]

const STAGE_SPECS = Dict(:calendar => CALENDAR_SPECS, :cyclic => CYCLIC_SPECS)

# Per-process state, set by setup!()
CFG = nothing
const CASES = Dict{Symbol,Vector{Any}}()
const DEGREES = Dict{Symbol,Vector{Int}}()
const FIXED_CALENDAR_COEFFS = Ref{Vector{Float64}}(Float64[])

gfun(s::TSpec, p) = s.logscale ? log10(p) : p
ginv(s::TSpec, z) = s.logscale ? 10.0^z : z
slope_span(s::TSpec) = s.logscale ? 2.0 : (s.hi - s.lo) / 2   # max |c₁| per unit x (decades for log)

function tvar(T_C)
    if CFG.temperature_variable == :inverse
        Tk, Tr = T_C + 273.15, T_REF_C + 273.15
        return (1 / Tr - 1 / Tk) / (1 / Tr - 1 / (Tr + T_SCALE))
    end
    return (T_C - T_REF_C) / T_SCALE
end

"Lower/upper bounds of the coefficient vector of a stage"
function coefficient_bounds(stage)
    lo, hi = Float64[], Float64[]
    for (s, deg) in zip(STAGE_SPECS[stage], DEGREES[stage])
        push!(lo, gfun(s, s.lo)); push!(hi, gfun(s, s.hi))
        for k in 1:deg
            span = slope_span(s) / k
            push!(lo, -span); push!(hi, span)
        end
    end
    return lo, hi
end

function initial_coefficients(stage)
    c = Float64[]
    for (s, deg) in zip(STAGE_SPECS[stage], DEGREES[stage])
        push!(c, gfun(s, s.guess))
        append!(c, zeros(deg))
    end
    return c
end

"Physical parameter values of a stage at temperature T_C for coefficient vector θ"
function physical_values(stage, θ, T_C)
    x = tvar(T_C)
    vals = Float64[]
    i = 1
    for (s, deg) in zip(STAGE_SPECS[stage], DEGREES[stage])
        z = sum(θ[i+k] * x^k for k in 0:deg)
        push!(vals, ginv(s, clamp(z, gfun(s, s.lo), gfun(s, s.hi))))
        i += deg + 1
    end
    return vals
end

resolve(sys, path) = foldl(getproperty, path; init=sys)

"Parameter map for one experiment: fixed calendar polynomials (cyclic stage) + candidate θ"
function parameter_pairs(sys, stage, θ, T_C)
    pairs = Pair{Any,Float64}[]
    if stage == :cyclic
        cal = FIXED_CALENDAR_COEFFS[]
        isempty(cal) && error("cyclic stage needs the calendar coefficients (set_calendar_coeffs!)")
        for (s, v) in zip(CALENDAR_SPECS, physical_values(:calendar, cal, T_C))
            push!(pairs, resolve(sys, s.path) => v)
        end
    end
    for (s, v) in zip(STAGE_SPECS[stage], physical_values(stage, θ, T_C))
        push!(pairs, resolve(sys, s.path) => v)
    end
    return pairs
end

set_calendar_coeffs!(c) = (FIXED_CALENDAR_COEFFS[] = collect(Float64, c); nothing)

# =============================================================================
#  Data
# =============================================================================

struct Target
    qty::Symbol
    t_days::Float64
    ah::Float64        # charge throughput (cyclic only, NaN otherwise)
    value::Float64
    cell::Int          # replicate cell within the dataset
end

struct Case
    stage::Symbol
    name::String
    T_C::Float64       # temperature of the polynomials (and of the isothermal model)
    T_amb_C::Float64   # chamber temperature (ambient of the thermal model)
    soc_min::Float64
    soc_max::Float64
    t_end_days::Float64
    targets::Vector{Target}
end

valid(x) = !ismissing(x) && !(x isa AbstractFloat && isnan(x))

function load_calendar_cases(t_end_days)
    cap = matread(joinpath(DATA_DIR, "Kuzhiyil", "RPT_analysis_data.mat"))
    lam = matread(joinpath(DATA_DIR, "Kuzhiyil", "RPTx_analysis_data.mat"))
    cases = Case[]
    for T in (0, 25, 45), soc in (30, 50, 80)
        d = cap["Temperature_$T"]["SOC_$soc"]
        days = vec(d["Days"]); q = vec(d["Capacity_Mean"])
        targets = [Target(:Q, days[k], NaN, q[k] / q[1], 1) for k in eachindex(days) if days[k] <= t_end_days]
        l = get(get(lam, "Temperature_$T", Dict()), "SOC_$soc", nothing)
        if l !== nothing
            ld = Float64.(vec(l["LAM_days"])); lm = vec(l["LAM_mean"]) ./ 100   # percent → fraction
            append!(targets, [Target(:LAMn, ld[k], NaN, lm[k], 1) for k in eachindex(ld) if ld[k] <= t_end_days])
        end
        push!(cases, Case(:calendar, "cal_T$(T)_SOC$(soc)", T, T, 0.0, soc / 100, t_end_days, targets))
    end
    return cases
end

throughput_per_day() = 24 * 2 / (1 / I_CHARGE + 1 / I_DISCHARGE)   # A·h/day of the model protocol

function load_cyclic_cases(t_end_days, align, measured_temperature)
    windows = ((0.0, 0.3), (0.7, 0.85), (0.85, 1.0))
    ah_reach = 0.98 * throughput_per_day() * t_end_days
    cases = Case[]
    for T in (10, 25, 40), (e, (smin, smax)) in enumerate(windows)
        df = CSV.read(joinpath(DATA_DIR, "Kirkaldy", "Expt $e - $(T)degC - Processed Data.csv"), DataFrame)
        days = df[!, "Days of degradation"]
        ah = df[!, "Charge Throughput [A h]"]
        cap = df[!, "Cell Capacity [mA h]"]
        R = df[!, "0.1s Resistance [Ohms]"]
        Tcell = collect(skipmissing(df[!, "Age set av. temperature [°C]"]))
        T_C = measured_temperature && !isempty(Tcell) ? mean(Tcell) : Float64(T)

        # The file holds several replicate cells one after the other; each block starts
        # at ageing set 0. Capacity and resistance are taken relative to each cell's own
        # first RPT (LAM and LLI already start at 0 per cell).
        sets = df[!, "Ageing Sets"]
        starts = sort(unique([1; findall(k -> valid(sets[k]) && sets[k] == 0, eachindex(sets))]))
        blocks = [starts[b]:(b < length(starts) ? starts[b+1] - 1 : nrow(df)) for b in eachindex(starts)]

        targets = Target[]
        for (cell, rows) in enumerate(blocks)
            iq0 = findfirst(k -> valid(cap[k]), rows)
            iR0 = findfirst(k -> valid(R[k]), rows)
            for k in rows
                valid(days[k]) || continue
                reached = align == :throughput ? (valid(ah[k]) && ah[k] <= ah_reach) : days[k] <= t_end_days
                reached || continue
                a = valid(ah[k]) ? Float64(ah[k]) : NaN
                iq0 !== nothing && valid(cap[k]) && push!(targets, Target(:Q, days[k], a, cap[k] / cap[rows[iq0]], cell))
                for (qty, col) in ((:LAMp, "LAM PE"), (:LAMn, "LAM NE_tot"), (:LLI, "LLI"))
                    v = df[k, col]
                    valid(v) && push!(targets, Target(qty, days[k], a, v, cell))
                end
                iR0 !== nothing && valid(R[k]) && push!(targets, Target(:dR, days[k], a, R[k] - R[rows[iR0]], cell))
            end
        end
        push!(cases, Case(:cyclic, "cyc_T$(T)_Expt$(e)", T_C, T, smin, smax, t_end_days, targets))
    end
    return cases
end

"Called on every process (master included) with the master's configuration"
function setup!(cfg)
    global CFG = cfg
    BLAS.set_num_threads(1)
    for stage in (:calendar, :cyclic)
        DEGREES[stage] = [get(cfg.degree_overrides, s.name, cfg.degree) for s in STAGE_SPECS[stage]]
        all(d -> 0 <= d <= 2, DEGREES[stage]) || error("polynomial degrees must be 0, 1 or 2")
    end
    cal = load_calendar_cases(cfg.t_end_days[:calendar])
    cyc = load_cyclic_cases(cfg.t_end_days[:cyclic], cfg.align, cfg.measured_temperature)
    if !isempty(cfg.case_subset)
        cal = cal[filter(<=(length(cal)), cfg.case_subset)]
        cyc = cyc[filter(<=(length(cyc)), cfg.case_subset)]
    end
    CASES[:calendar] = cal
    CASES[:cyclic] = cyc
    return nothing
end

# =============================================================================
#  Simulation and loss of one experiment
# =============================================================================

function interp1(xs, ys, x)
    i = searchsortedfirst(xs, x)
    i <= 1 && return ys[1]
    i > length(xs) && return ys[end]
    x0, x1 = xs[i-1], xs[i]
    x1 == x0 && return ys[i]
    return ys[i-1] + (x - x0) / (x1 - x0) * (ys[i] - ys[i-1])
end

"Ohmic resistance −Rᵢ/I averaged over the saved points within ±6 h of ts that carry current"
function window_resistance(ts, tvec, Ri, I; halfwidth=0.25DAY)
    acc, n = 0.0, 0
    lo = searchsortedfirst(tvec, ts - halfwidth)
    hi = searchsortedlast(tvec, ts + halfwidth)
    for k in lo:hi
        if abs(I[k]) > 0.05
            acc += -Ri[k] / I[k]; n += 1
        end
    end
    if n == 0   # fall back to the nearest point with current
        ks = findall(x -> abs(x) > 0.05, I)
        isempty(ks) && return NaN
        k = ks[argmin(abs.(tvec[ks] .- ts))]
        return -Ri[k] / I[k]
    end
    return acc / n
end

ρ(r) = r^2 / (1 + r^2 / R_CAP^2)

failed_result(msg; wall=0.0) = (loss=2 * RHO_MISSING, complete=false, t_reached=0.0,
    retcode=msg, wall=wall, rmse=Dict{Symbol,Float64}(), n_missing=-1, T_core_mean=NaN, T_core_max=NaN)

"""
Simulate experiment `c` of `stage` for coefficient vector θ and return its loss.
With `export_tables=true` also return daily trajectories and data-vs-model points.
"""
function run_case(stage::Symbol, c::Int, θ::Vector{Float64}, limit_s::Float64=60 * CFG.max_sim_minutes;
                  export_tables=false)
    case = CASES[stage][c]
    wall0 = time()
    local sol
    M = get_model(stage)
    sys = M.sys
    try
        u0 = case_u0(sys, case)
        prob = remake(M.prob; u0=u0, p=parameter_pairs(sys, stage, θ, case.T_C),
                      tspan=(0.0, case.t_end_days * DAY), build_initializeprob=false)
        deadline = wall0 + limit_s
        watchdog = DiscreteCallback((u, tt, integ) -> time() > deadline, terminate!;
                                    save_positions=(false, false))
        saveat = stage == :cyclic ? 3600 * CFG.cyclic_save_hours : DAY
        sol = solve(prob, solver_alg(); saveat=saveat, maxiters=10^8, callback=watchdog,
                    reltol=CFG.reltol, abstol=CFG.abstol)
    catch err
        msg = sprint(showerror, err)
        @warn "[$(myid())] $(case.name): simulation threw" exception = msg
        res = failed_result("exception: " * first(msg, 200); wall=time() - wall0)
        return export_tables ? (res, DataFrame(), DataFrame()) : res
    end

    G = M.getters
    tvec = sol.t
    if length(tvec) < 2
        res = failed_result(string(sol.retcode); wall=time() - wall0)
        return export_tables ? (res, DataFrame(), DataFrame()) : res
    end
    C = G.C(sol); LAMp = G.LAMp(sol); LAMn = G.LAMn(sol); LLI = G.LLI(sol); Qt = G.Qt(sol)
    has_dR = any(tg -> tg.qty == :dR, case.targets)
    Ri = has_dR ? G.Ri(sol) : Float64[]
    I = has_dR ? G.I(sol) : Float64[]

    t_reached = tvec[end]
    complete = t_reached >= case.t_end_days * DAY * (1 - 1e-9)
    # Baseline during regular cycling (day 1), not during the initial full discharge
    R0 = has_dR ? window_resistance(min(DAY, t_reached), tvec, Ri, I) : NaN

    weights = WEIGHTS[stage]
    acc = Dict{Symbol,Vector{Float64}}()     # ρ per point, per quantity
    sq = Dict{Symbol,Vector{Float64}}()      # squared physical error of reached points
    rows = NamedTuple[]
    n_missing = 0
    for tg in case.targets
        # model time corresponding to the data point
        ts = if stage == :cyclic && CFG.align == :throughput
            isnan(tg.ah) ? NaN : (tg.ah <= Qt[end] ? interp1(Qt, tvec, tg.ah) : Inf)
        else
            tg.t_days * DAY
        end
        isnan(ts) && continue   # no throughput recorded for this RPT
        model = NaN
        if ts <= t_reached
            model = if tg.qty == :Q
                interp1(tvec, C, ts) / C[1]
            elseif tg.qty == :LAMp
                interp1(tvec, LAMp, ts)
            elseif tg.qty == :LAMn
                interp1(tvec, LAMn, ts)
            elseif tg.qty == :LLI
                interp1(tvec, LLI, ts)
            else # :dR
                window_resistance(ts, tvec, Ri, I) - R0
            end
        end
        r = (model - tg.value) / SIGMA[tg.qty]
        if isfinite(r)
            push!(get!(acc, tg.qty, Float64[]), ρ(r))
            push!(get!(sq, tg.qty, Float64[]), (model - tg.value)^2)
        else
            push!(get!(acc, tg.qty, Float64[]), RHO_MISSING)
            n_missing += 1
        end
        export_tables && push!(rows, (qty=String(tg.qty), cell=tg.cell, t_days=tg.t_days, ah=tg.ah,
            model_t_days=ts / DAY, data=tg.value, model=model, residual_sigma=r))
    end

    num, den = 0.0, 0.0
    for (qty, v) in acc
        w = get(weights, qty, 0.0)
        w > 0 || continue
        num += w * mean(v); den += w
    end
    loss = den > 0 ? num / den : 0.0
    # An unfinished simulation is always worse than a finished one, and worse the earlier it stopped
    complete || (loss += RHO_MISSING * (1 - t_reached / (case.t_end_days * DAY)))
    rmse = Dict(q => sqrt(mean(v)) for (q, v) in sq if !isempty(v))
    Tcore = G.Tcore(sol)
    res = (loss=loss, complete=complete, t_reached=t_reached / DAY, retcode=string(sol.retcode),
           wall=time() - wall0, rmse=rmse, n_missing=n_missing,
           T_core_mean=mean(Tcore) - 273.15, T_core_max=maximum(Tcore) - 273.15)
    export_tables || return res

    days = collect(0.0:1.0:floor(t_reached / DAY))
    daily = DataFrame(
        t_days=days,
        Q_rel=[interp1(tvec, C, d * DAY) / C[1] for d in days],
        LAMp=[interp1(tvec, LAMp, d * DAY) for d in days],
        LAMn=[interp1(tvec, LAMn, d * DAY) for d in days],
        LLI=[interp1(tvec, LLI, d * DAY) for d in days],
        throughput_Ah=[interp1(tvec, Qt, d * DAY) for d in days],
    )
    if has_dR
        daily.dR = [window_resistance(d * DAY, tvec, Ri, I) - R0 for d in days]
    end
    daily.C_Ah = [interp1(tvec, C, d * DAY) for d in days]
    # mean cell temperature (°C) over the saved points of each day (the calendar runs save
    # once a day, so there it is the value at that time)
    Tsurf = G.Tsurf(sol)
    function daymean(v, d)
        ks = searchsortedfirst(tvec, (d - 0.5) * DAY):searchsortedlast(tvec, (d + 0.5) * DAY)
        return (isempty(ks) ? interp1(tvec, v, d * DAY) : mean(@view v[ks])) - 273.15
    end
    daily.T_core_C = [daymean(Tcore, d) for d in days]
    daily.T_surf_C = [daymean(Tsurf, d) for d in days]
    for (col, g) in (("Qloss_SEI_Ah", G.Qsei), ("Qloss_plating_Ah", G.Qpl), ("Qloss_cracking_Ah", G.Qcr),
                     ("Qloss_LAMp_Ah", G.QlamP), ("Qloss_LAMn_Ah", G.QlamN))
        v = g(sol)
        daily[!, col] = [interp1(tvec, v, d * DAY) for d in days]
    end
    return res, daily, DataFrame(rows)
end

"Resident memory of this process (GB)"
rss_gb() = Sys.islinux() ? parse(Int, split(read("/proc/self/statm", String))[2]) * 4096 / 2^30 :
                            Sys.maxrss() / 2^30

"Full GC and return freed malloc memory to the OS (keeps the worker RSS flat between simulations)"
function free_memory!()
    GC.gc()
    Sys.islinux() && ccall(:malloc_trim, Cint, (Csize_t,), 0)
    return nothing
end

function run_task(args)
    r = run_case(args...)
    # on worker processes only: in threads mode a full GC would stop all threads
    args[1] == :cyclic && myid() != 1 && free_memory!()
    return merge(r, (rss_gb=rss_gb(),))
end
export_task(args) = run_case(args...; export_tables=true)

"Compile the stage model and its solver code with a short simulation"
function warmup!(stage::Symbol)
    t0 = time()
    get_model(stage)
    case = CASES[stage][1]
    M = get_model(stage); sys = M.sys
    θ = initial_coefficients(stage)
    u0 = case_u0(sys, case)
    prob = remake(M.prob; u0=u0, p=parameter_pairs(sys, stage, θ, case.T_C),
                  tspan=(0.0, 0.05DAY), build_initializeprob=false)
    solve(prob, solver_alg(); saveat=DAY, maxiters=10^7, reltol=CFG.reltol, abstol=CFG.abstol)
    return time() - t0
end

# =============================================================================
#  Driver (master process only)
# =============================================================================

function logmsg(io, msg)
    line = "[" * Dates.format(now(), "yyyy-mm-dd HH:MM:SS") * "] " * msg
    println(line); flush(stdout)
    println(io, line); flush(io)
end

function parallel_map(f, items)
    if nprocs() > 1
        return pmap(f, default_worker_pool(), items;
                    on_error=e -> failed_result("worker error: " * first(sprint(showerror, e), 200)))
    end
    tasks = [Threads.@spawn f(x) for x in items]
    return fetch.(tasks)
end

function start_workers!(cfg, io)
    proj = Base.active_project()
    flags = `--project=$proj -t 1 --heap-size-hint=$(cfg.worker_heap)`
    if haskey(ENV, "SLURM_JOB_ID") && parse(Int, get(ENV, "SLURM_NTASKS", "1")) > 1
        logmsg(io, "Starting $(ENV["SLURM_NTASKS"]) SLURM workers")
        addprocs(SlurmManager(launch_timeout=600.0); exeflags=flags)
    elseif cfg.workers > 0
        logmsg(io, "Starting $(cfg.workers) local workers")
        addprocs(cfg.workers; exeflags=flags)
    else
        logmsg(io, "No workers: using $(Threads.nthreads()) threads")
    end
end

mutable struct Tracker
    stage::Symbol
    lo::Vector{Float64}
    hi::Vector{Float64}
    best_loss::Float64
    best_θ::Vector{Float64}
    best_cases::Vector{Any}
    gen::Int
    case_wall::Vector{Float64}   # running estimate of the cost of each experiment
    t_start::Float64
end

to_θ(T::Tracker, u) = T.lo .+ clamp.(u, 0, 1) .* (T.hi .- T.lo)
to_u(T::Tracker, θ) = clamp.((θ .- T.lo) ./ (T.hi .- T.lo), 0, 1)

function coefficient_names(stage)
    names = String[]
    for (s, deg) in zip(STAGE_SPECS[stage], DEGREES[stage])
        for k in 0:deg
            push!(names, s.name * "_c$k")
        end
    end
    return names
end

function parameter_table(stage, θ)
    temps = sort(unique(vcat([0.0, 10.0, 25.0, 40.0, 45.0], [c.T_C for c in CASES[:calendar]],
                             [c.T_C for c in CASES[:cyclic]])))
    return [(T_C=T, values=Dict(s.name => v for (s, v) in
             zip(STAGE_SPECS[stage], physical_values(stage, θ, T)))) for T in temps]
end

finite(x) = isfinite(x) ? x : nothing

function write_best(T::Tracker, outdir)
    stage = T.stage
    cases = CASES[stage]
    d = Dict(
        "stage" => String(stage),
        "loss" => finite(T.best_loss),
        "generation" => T.gen,
        "temperature_variable" => String(CFG.temperature_variable),
        "T_ref_C" => T_REF_C, "T_scale" => T_SCALE,
        "specs" => [Dict("name" => s.name, "path" => String.(s.path), "log10" => s.logscale,
                         "degree" => deg, "lo" => s.lo, "hi" => s.hi)
                    for (s, deg) in zip(STAGE_SPECS[stage], DEGREES[stage])],
        "coefficient_names" => coefficient_names(stage),
        "coefficients" => T.best_θ,
        # the fixed calendar polynomials this cyclic fit was made with (for re-simulating/plotting)
        "calendar_coefficient_names" => stage == :cyclic ? coefficient_names(:calendar) : nothing,
        "calendar_coefficients" => stage == :cyclic ? FIXED_CALENDAR_COEFFS[] : nothing,
        "cases" => [Dict("name" => cases[i].name, "T_C" => cases[i].T_C,
                         "loss" => finite(r.loss), "complete" => r.complete,
                         "T_core_mean_C" => finite(r.T_core_mean), "T_core_max_C" => finite(r.T_core_max),
                         "rmse" => Dict(String(k) => v for (k, v) in r.rmse))
                    for (i, r) in enumerate(T.best_cases)],
        "parameters_by_temperature" => [Dict("T_C" => row.T_C, "values" => row.values)
                                        for row in parameter_table(stage, T.best_θ)],
    )
    open(joinpath(outdir, "$(stage)_best.json"), "w") do f
        JSON.json(f, d; pretty=true)
    end

    # Paste-ready parameter lists for run.jl
    open(joinpath(outdir, "$(stage)_parameters.txt"), "w") do f
        println(f, "# $(stage) stage, loss = $(T.best_loss), generation $(T.gen)")
        println(f, "# coefficients ($(join(coefficient_names(stage), ", "))):")
        println(f, "# ", repr(T.best_θ))
        for row in parameter_table(stage, T.best_θ)
            println(f, "\n# T = $(round(row.T_C, digits=2)) °C")
            println(f, "[")
            for s in STAGE_SPECS[stage]
                println(f, "    sys.", join(String.(s.path), "."), " => ", row.values[s.name], ",")
            end
            println(f, "],")
        end
    end
end

function evaluate_population!(T::Tracker, U::AbstractMatrix, outdir, io)
    stage = T.stage
    λ = size(U, 2)
    ncases = length(CASES[stage])
    Θ = [to_θ(T, U[:, k]) for k in 1:λ]
    # Longest experiments first so that the slow ones do not end up last
    order = sortperm(T.case_wall, rev=true)
    tasks = [(k, c) for c in order for k in 1:λ]
    # Wall-clock limit per simulation: a few times the typical time of that experiment,
    # so that one very stiff candidate cannot stall the whole generation
    limits = if T.gen == 0
        fill(60 * CFG.max_sim_minutes, ncases)
    else
        clamp.(CFG.slow_factor .* T.case_wall, 60 * CFG.min_sim_minutes, 60 * CFG.max_sim_minutes)
    end
    g0 = time()
    out = parallel_map(run_task, [(stage, c, Θ[k], limits[c]) for (k, c) in tasks])

    res = Matrix{Any}(undef, λ, ncases)
    for ((k, c), r) in zip(tasks, out)
        res[k, c] = r
    end
    losses = [mean(res[k, c].loss for c in 1:ncases) for k in 1:λ]
    for c in 1:ncases
        w = median(res[k, c].wall for k in 1:λ)
        T.case_wall[c] = T.gen == 0 ? w : 0.5 * (T.case_wall[c] + w)
    end
    T.gen += 1

    kbest = argmin(losses)
    improved = losses[kbest] < T.best_loss
    if improved
        T.best_loss = losses[kbest]
        T.best_θ = Θ[kbest]
        T.best_cases = [res[kbest, c] for c in 1:ncases]
        write_best(T, outdir)
    end

    n_incomplete = count(r -> !r.complete, res)
    gen_wall = time() - g0
    max_rss = maximum(r -> hasproperty(r, :rss_gb) ? r.rss_gb : 0.0, res)
    reasons = Dict{String,Int}()
    for r in res
        r.complete || (reasons[r.retcode] = get(reasons, r.retcode, 0) + 1)
    end
    open(joinpath(outdir, "$(stage)_history.csv"), "a") do f
        T.gen == 1 && println(f, "generation,elapsed_h,gen_wall_s,best_loss,gen_min,gen_median,incomplete_sims,max_sim_wall_s,max_worker_rss_gb")
        @printf(f, "%d,%.3f,%.1f,%.6g,%.6g,%.6g,%d,%.1f,%.2f\n", T.gen, (time() - T.t_start) / 3600, gen_wall,
                T.best_loss, losses[kbest], median(losses), n_incomplete, maximum(r.wall for r in res), max_rss)
    end
    logmsg(io, @sprintf("%s gen %d: best %.4g | gen min %.4g median %.4g | %d/%d sims incomplete | %.0f s | max worker RSS %.2f GB%s",
                        stage, T.gen, T.best_loss, losses[kbest], median(losses), n_incomplete, length(res),
                        gen_wall, max_rss, improved ? "  (new best)" : ""))
    isempty(reasons) || logmsg(io, "    incomplete: " * join(["$k ×$v" for (k, v) in reasons], ", "))
    if improved
        for (c, r) in enumerate(T.best_cases)
            errs = join(["rmse_$k=$(@sprintf("%.3g", v))" for (k, v) in sort(collect(r.rmse))], " ")
            logmsg(io, @sprintf("    %-22s T=%5.1f°C (core mean %.1f, max %.1f) loss %.3g  %s%s", CASES[stage][c].name,
                                CASES[stage][c].T_C, r.T_core_mean, r.T_core_max, r.loss, errs, r.complete ? "" : "  [incomplete: $(r.retcode) at day $(round(r.t_reached, digits=1))]"))
        end
    end
    # CMA-ES needs finite values
    return [isfinite(l) ? l : RHO_MISSING for l in losses]
end

function load_coefficients(path, stage)
    d = JSON.parsefile(path)
    names = String.(d["coefficient_names"])
    names == coefficient_names(stage) ||
        error("$path has coefficients $names, expected $(coefficient_names(stage)) (check the degrees)")
    return Float64.(d["coefficients"])
end

function export_best(stage, θ, outdir, io)
    cases = CASES[stage]
    out = parallel_map(export_task, [(stage, c, θ) for c in eachindex(cases)])
    for (case, o) in zip(cases, out)
        o isa Tuple || (logmsg(io, "Export of $(case.name) failed: $(o.retcode)"); continue)
        _, daily, points = o
        isempty(daily) || CSV.write(joinpath(outdir, "$(stage)_$(case.name)_daily.csv"), daily)
        isempty(points) || CSV.write(joinpath(outdir, "$(stage)_$(case.name)_points.csv"), points)
    end
    logmsg(io, "Exported best $(stage) trajectories to $outdir")
end

function run_stage(stage, cfg, outdir, io)
    cases = CASES[stage]
    lo, hi = coefficient_bounds(stage)
    n = length(lo)
    logmsg(io, "=== Stage $stage: $(length(cases)) experiments, $n coefficients ===")
    for c in cases
        nq = Dict(q => count(tg -> tg.qty == q, c.targets) for q in unique(tg.qty for tg in c.targets))
        logmsg(io, @sprintf("  %-22s T=%5.1f°C chamber %4.1f°C soc %.2f-%.2f  data points %s", c.name, c.T_C,
                            c.T_amb_C, c.soc_min, c.soc_max, nq))
    end
    for (s, deg) in zip(STAGE_SPECS[stage], DEGREES[stage])
        logmsg(io, "  $(rpad(s.name, 14)) degree $deg  $(s.logscale ? "log10" : "linear")  [$(s.lo), $(s.hi)]")
    end

    logmsg(io, "Compiling the $stage model (minutes)...")
    wt = nprocs() > 1 ? fetch.([remotecall(warmup!, p, stage) for p in workers()]) : [warmup!(stage)]
    logmsg(io, @sprintf("Compiled on %d process(es), %.0f-%.0f s", length(wt), minimum(wt), maximum(wt)))

    T = Tracker(stage, lo, hi, Inf, Float64[], Any[], 0, ones(length(cases)), time())
    θ0 = initial_coefficients(stage)
    σ0 = cfg.sigma0
    if !isempty(cfg.resume[stage])
        θ0 = load_coefficients(cfg.resume[stage], stage)
        σ0 = cfg.sigma0_resume
        logmsg(io, "Resuming from $(cfg.resume[stage]) with σ0 = $σ0")
    end
    u0 = to_u(T, θ0)

    slots = nprocs() > 1 ? nworkers() : Threads.nthreads()
    # Default CMA-ES population, enlarged so that the last wave of simulations fills all
    # slots (a generation waits for its slowest wave anyway)
    λ0 = 4 + floor(Int, 3 * log(n))
    waves = cld(λ0 * length(cases), slots)
    λ = cfg.popsize > 0 ? cfg.popsize : max(λ0, fld(waves * slots, length(cases)))
    logmsg(io, "CMA-ES: popsize $λ, σ0 $σ0, maxiter $(cfg.maxiter[stage]), $(λ * length(cases)) simulations per generation on $slots slots")

    # Baseline: the initial point
    evaluate_population!(T, reshape(u0, :, 1), outdir, io)
    logmsg(io, @sprintf("Initial loss %.4g", T.best_loss))

    f = U -> evaluate_population!(T, U, outdir, io)
    kwargs = (lower=zeros(n), upper=ones(n), popsize=λ, parallel_evaluation=true,
              maxiter=cfg.maxiter[stage], verbosity=0, seed=cfg.seed)
    if cfg.maxtime_hours > 0
        kwargs = merge(kwargs, (maxtime=3600 * cfg.maxtime_hours,))
    end
    result = minimize(f, u0, σ0; kwargs...)
    logmsg(io, "Stage $stage finished: $(result.stop.reason) — best loss $(T.best_loss)")
    logmsg(io, "Best coefficients: $(T.best_θ)")
    export_best(stage, T.best_θ, outdir, io)
    return T.best_θ
end

function main()
    cfg = load_config()
    mkpath(cfg.output)
    io = open(joinpath(cfg.output, "log.txt"), "a")
    logmsg(io, "Temperature-dependent tuner, output in $(abspath(cfg.output))")
    logmsg(io, "Config: $cfg")

    start_workers!(cfg, io)
    if nprocs() > 1
        file = abspath(@__FILE__)
        logmsg(io, "Loading the script on $(nworkers()) workers...")
        @everywhere workers() include($file)
    end
    @everywhere setup!($cfg)

    if :calendar in cfg.stages
        cal = run_stage(:calendar, cfg, cfg.output, io)
    elseif :cyclic in cfg.stages
        isempty(cfg.calendar_result) && error("set TDEP_CALENDAR_RESULT to a calendar_best.json to run only the cyclic stage")
        cal = load_coefficients(cfg.calendar_result, :calendar)
        logmsg(io, "Calendar coefficients from $(cfg.calendar_result): $cal")
    end

    if :cyclic in cfg.stages
        @everywhere set_calendar_coeffs!($cal)
        @everywhere release_model!(:calendar)
        run_stage(:cyclic, cfg, cfg.output, io)
    end

    logmsg(io, "Done")
    close(io)
    nprocs() > 1 && rmprocs(workers())
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
