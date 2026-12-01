# =============================================================================
#  Plots of the temperature-dependent fit: simulation vs. data for every experiment
# =============================================================================
#
#  For a run of src/tune_temperature_dependent.jl this makes, in <run>/plots/:
#      fit_T10_combined.pdf/.png   calendar 0 °C  next to cyclic 10 °C (Expt 1-3)
#      fit_T25_combined.pdf/.png   calendar 25 °C next to cyclic 25 °C
#      fit_T40_combined.pdf/.png   calendar 45 °C next to cyclic 40 °C
#      fit_calendar.pdf/.png       calendar only: 0/25/45 °C, incl. SEI vs. other loss
#      parameters_vs_temperature.pdf   the fitted polynomials p(T)
#  laid out like plots/cyclic/results_temp_$T_combined.pdf:
#      column 1      calendar: capacity loss per SoC, anode LAM (not fitted), parameter values
#      columns 2-4   cyclic Expt 1-3: capacity loss split by mechanism, LAMₚ/LAMₙ/LLI, ΔR
#  Lines are the model, markers the data (one marker shape per replicate cell).
#  Cyclic data are plotted against charge throughput, the quantity the tuner matches
#  them on (TDEP_ALIGN=throughput); with TDEP_ALIGN=days against days.
#
#  Usage
#      julia --project=. -t 8 src/plot_temperature_dependent.jl output/tdep_<timestamp>
#      julia --project=. src/plot_temperature_dependent.jl output/tdep_<timestamp> --reuse
#      julia --project=. -t 8 src/plot_temperature_dependent.jl output/tdep_<timestamp> --calendar
#  --calendar simulates and plots only the calendar experiments (≈ 3 min instead of
#  ≈ 20+ min, the cyclic simulations dominate).
#
#  By default the best fit is re-simulated (18 simulations, in parallel over the threads;
#  ≈ 2 min compile + ≈ 2 min per cyclic experiment), so it also works while a run is
#  still going. The simulations are cached in <run>/plots/sim/; --reuse replots from
#  that cache (or from the <stage>_<case>_daily.csv the tuner exports at the end of a
#  stage) without simulating.
#
#  Coefficients:
#      cyclic    <run>/cyclic_best.json (initial guess if missing)
#      calendar  TDEP_CALENDAR_RESULT, else the calendar coefficients stored in
#                cyclic_best.json, else <run>/calendar_best.json, else the file named
#                in <run>/log.txt (cyclic-only runs), else the initial guess
#  Polynomial degrees and the temperature variable are taken from the JSON files.
#  Set TDEP_ALIGN, TDEP_MEASURED_TEMPERATURE, TDEP_CALENDAR_T_END_DAYS and
#  TDEP_CYCLIC_T_END_DAYS as in the run if it did not use the defaults.
# =============================================================================

include(joinpath(@__DIR__, "tune_temperature_dependent.jl"))   # its guard does not start a run

using CairoMakie
using ColorSchemes

const CAL_TEMPS = (0, 25, 45)
const CYC_TEMPS = (10, 25, 40)
const CAL_SOCS = (30, 50, 80)
const LINE_COLORS = get(ColorSchemes.managua, range(0, 1, length=3))
const BAND_COLORS = Makie.wong_colors()
const DATA_COLOR = Makie.wong_colors()[1]
const CELL_MARKERS = [:circle, :rect, :utriangle, :diamond, :dtriangle]
const BANDS = [("SEI", "Qloss_SEI_Ah"), ("Plating", "Qloss_plating_Ah"), ("Cracking", "Qloss_cracking_Ah"),
               ("LAMₚ", "Qloss_LAMp_Ah"), ("LAMₙ", "Qloss_LAMn_Ah")]

# =============================================================================
#  Coefficients and configuration
# =============================================================================

"Polynomial degree per parameter from names like k_sei_c0, k_sei_c1"
function degrees_from_names(names)
    d = Dict{String,Int}()
    for n in names
        m = match(r"^(.*)_c(\d+)$", n)
        m === nothing && error("unexpected coefficient name $n")
        d[m[1]] = max(get(d, m[1], 0), parse(Int, m[2]))
    end
    return d
end

coeff_source(d, path) = (θ=Float64.(d["coefficients"]), names=String.(d["coefficient_names"]),
                         tvar=Symbol(d["temperature_variable"]), from=path)

function find_calendar(rundir, cyc)
    p = get(ENV, "TDEP_CALENDAR_RESULT", "")
    isempty(p) || return coeff_source(JSON.parsefile(p), p)
    if cyc !== nothing && get(cyc.json, "calendar_coefficients", nothing) !== nothing
        return (θ=Float64.(cyc.json["calendar_coefficients"]), names=String.(cyc.json["calendar_coefficient_names"]),
                tvar=cyc.tvar, from=cyc.from)
    end
    f = joinpath(rundir, "calendar_best.json")
    isfile(f) && return coeff_source(JSON.parsefile(f), f)
    log = joinpath(rundir, "log.txt")
    if isfile(log)
        for line in eachline(log)
            m = match(r"Calendar coefficients from (.+?): \[", line)
            m === nothing && continue
            for cand in (m[1], joinpath(@__DIR__, "..", m[1]))
                isfile(cand) && return coeff_source(JSON.parsefile(cand), cand)
            end
            error("$log names calendar coefficients in $(m[1]), which does not exist; set TDEP_CALENDAR_RESULT")
        end
    end
    return nothing
end

function find_cyclic(rundir)
    f = joinpath(rundir, "cyclic_best.json")
    isfile(f) || return nothing
    d = JSON.parsefile(f)
    return merge(coeff_source(d, f), (json=d,))
end

"Set up the tuner (degrees, temperature variable, data) and return the coefficients per stage"
function setup_plot!(rundir)
    cyc = find_cyclic(rundir)
    cal = find_calendar(rundir, cyc)
    cfg = load_config()
    overrides = copy(cfg.degree_overrides)
    tv = cfg.temperature_variable
    for src in (cal, cyc)
        src === nothing && continue
        merge!(overrides, degrees_from_names(src.names))
        tv = src.tvar
    end
    if cal !== nothing && cyc !== nothing && cal.tvar != cyc.tvar
        error("calendar ($(cal.tvar)) and cyclic ($(cyc.tvar)) use different temperature variables")
    end
    cfg = merge(cfg, (degree_overrides=overrides, temperature_variable=tv, case_subset=Int[]))
    setup!(cfg)

    θ = Dict{Symbol,Vector{Float64}}()
    label = Dict{Symbol,String}()
    for (stage, src) in ((:calendar, cal), (:cyclic, cyc))
        if src === nothing
            θ[stage] = initial_coefficients(stage)
            label[stage] = "initial guess"
            @warn "No $stage coefficients found in $rundir: plotting the initial guess"
        else
            src.names == coefficient_names(stage) || error("unexpected coefficients in $(src.from)")
            θ[stage] = src.θ
            label[stage] = src.from
        end
        println("$stage coefficients: $(label[stage])")
    end
    set_calendar_coeffs!(θ[:calendar])
    return θ, label
end

# =============================================================================
#  Simulations (or the cache)
# =============================================================================

const Sim = NamedTuple{(:daily, :loss), Tuple{DataFrame,Float64}}

function simulate_all(θ, simdir; stages=(:calendar, :cyclic))
    mkpath(simdir)
    for stage in stages   # compile once before the threads start
        println("Compiling the $stage model…"); flush(stdout)
        warmup!(stage)
    end
    tasks = [(stage, c, θ[stage]) for stage in (:cyclic, :calendar) if stage in stages   # slowest first
             for c in eachindex(CASES[stage])]
    println("Simulating $(length(tasks)) experiments on $(Threads.nthreads()) threads…"); flush(stdout)
    t0 = time()
    out = parallel_map(export_task, tasks)
    println(@sprintf("Simulations done in %.0f s", time() - t0))

    sims = Dict{String,Sim}()
    summary = DataFrame(stage=String[], name=String[], T_C=Float64[], loss=Float64[],
                        complete=Bool[], retcode=String[], t_reached_days=Float64[])
    for ((stage, c, _), o) in zip(tasks, out)
        case = CASES[stage][c]
        res, daily, points = o isa Tuple ? o : (o, DataFrame(), DataFrame())
        res.complete || @warn "$(case.name) did not finish: $(res.retcode) at day $(round(res.t_reached, digits=1))"
        push!(summary, (String(stage), case.name, case.T_C, res.loss, res.complete, res.retcode, res.t_reached))
        isempty(daily) || CSV.write(joinpath(simdir, "$(stage)_$(case.name)_daily.csv"), daily)
        isempty(points) || CSV.write(joinpath(simdir, "$(stage)_$(case.name)_points.csv"), points)
        sims[case.name] = (daily=daily, loss=res.loss)
    end
    sfile = joinpath(simdir, "summary.csv")
    if isfile(sfile)   # keep the other stage's rows from an earlier run
        old = CSV.read(sfile, DataFrame)
        summary = vcat(filter(r -> !(r.name in summary.name), old), summary; cols=:union)
    end
    CSV.write(sfile, summary)
    return sims
end

"Daily trajectories from the cache (plots/sim) or the tuner's own export"
function load_cached(rundir, simdir; stages=(:calendar, :cyclic))
    losses = Dict{String,Float64}()
    sfile = joinpath(simdir, "summary.csv")
    if isfile(sfile)
        for r in eachrow(CSV.read(sfile, DataFrame))
            losses[r.name] = r.loss
        end
    end
    for stage in ("calendar", "cyclic")
        f = joinpath(rundir, "$(stage)_best.json")
        isfile(f) || continue
        for c in JSON.parsefile(f)["cases"]
            c["loss"] === nothing || get!(losses, c["name"], c["loss"])
        end
    end
    sims = Dict{String,Sim}()
    for stage in stages, case in CASES[stage]
        fname = "$(stage)_$(case.name)_daily.csv"
        candidates = filter(isfile, [joinpath(simdir, fname), joinpath(rundir, fname)])
        if isempty(candidates)
            @warn "No cached simulation for $(case.name)"
            continue
        end
        f = first(candidates)
        sims[case.name] = (daily=CSV.read(f, DataFrame), loss=get(losses, case.name, NaN))
    end
    return sims
end

# =============================================================================
#  Plots
# =============================================================================

targets(case, q) = filter(tg -> tg.qty == q, case.targets)
fmt(x) = isfinite(x) ? @sprintf("%.3g", x) : "–"

throughput_axis() = CFG.align == :throughput
cyc_xlabel() = throughput_axis() ? "Charge throughput [kA·h]" : "Time [days]"
cyc_x(daily::DataFrame) = throughput_axis() ? daily.throughput_Ah ./ 1000 : daily.t_days
cyc_x(tgs::Vector{Target}) = throughput_axis() ? [tg.ah / 1000 for tg in tgs] : [tg.t_days for tg in tgs]

"Scatter data with one marker per replicate cell"
function scatter_cells!(ax, x, y, cells; color=DATA_COLOR)
    for cell in sort(unique(cells))
        k = cells .== cell
        scatter!(ax, x[k], y[k], color=color, marker=CELL_MARKERS[mod1(cell, length(CELL_MARKERS))],
                 markersize=9, strokewidth=0.5, strokecolor=:white)
    end
end

function calendar_lam_errorbars(T, soc, t_end)
    lam = matread(joinpath(DATA_DIR, "Kuzhiyil", "RPTx_analysis_data.mat"))
    l = get(get(lam, "Temperature_$T", Dict()), "SOC_$soc", nothing)
    l === nothing && return Float64[], Float64[], Float64[]
    d = Float64.(vec(l["LAM_days"])); k = d .<= t_end
    return d[k], vec(l["LAM_mean"])[k] ./ 100, vec(l["LAM_std"])[k] ./ 100
end

function parameter_text(θ, T_cal, cyc_cases)
    lines = ["Calendar, $(T_cal) °C"]
    for (s, v) in zip(CALENDAR_SPECS, physical_values(:calendar, θ[:calendar], T_cal))
        push!(lines, "    $(s.name) = $(fmt(v))")
    end
    Tc = mean(c.T_C for c in cyc_cases)
    push!(lines, @sprintf("Cyclic, %.1f °C (mean cell T)", Tc))
    for (s, v) in zip(CYCLIC_SPECS, physical_values(:cyclic, θ[:cyclic], Tc))
        push!(lines, "    $(s.name) = $(fmt(v))")
    end
    return join(lines, "\n")
end

calendar_cases(T) = [only(filter(c -> c.name == "cal_T$(T)_SOC$(soc)", CASES[:calendar])) for soc in CAL_SOCS]
hasdaily(s) = s !== nothing && nrow(s.daily) > 0

"Calendar capacity loss (axq), anode LAM (axn) and, if axm !== nothing, the model loss split
into SEI (solid) and all other mechanisms (dashed), one colour per SoC"
function calendar_panels!(axq, axn, axm, T, sims)
    cases = calendar_cases(T)
    t_end = cases[1].t_end_days
    for (i, (case, soc)) in enumerate(zip(cases, CAL_SOCS))
        s = get(sims, case.name, nothing)
        if hasdaily(s)
            d = s.daily
            lines!(axq, d.t_days, 100 .* (1 .- d.Q_rel), color=LINE_COLORS[i], label="$(soc)% SoC")
            lines!(axn, d.t_days, d.LAMn, color=LINE_COLORS[i])
            if axm !== nothing && all(b -> hasproperty(d, b[2]), BANDS)
                inc = col -> 100 .* (d[!, col] .- d[1, col]) ./ d.C_Ah[1]
                sei = inc("Qloss_SEI_Ah")
                other = sum(inc(col) for (_, col) in BANDS[2:end])
                lines!(axm, d.t_days, sei, color=LINE_COLORS[i], linewidth=2)
                lines!(axm, d.t_days, other, color=LINE_COLORS[i], linewidth=2, linestyle=:dash)
            end
        end
        q = targets(case, :Q)
        scatter!(axq, [tg.t_days for tg in q], [100 * (1 - tg.value) for tg in q], color=LINE_COLORS[i],
                 markersize=9, strokewidth=0.5, strokecolor=:white)
        dd, m, sd = calendar_lam_errorbars(T, soc, t_end)
        if !isempty(dd)
            errorbars!(axn, dd, m, sd, color=LINE_COLORS[i], whiskerwidth=8)
            scatter!(axn, dd, m, color=LINE_COLORS[i], markersize=9)
        end
    end
    for ax in (axq, axn, axm)
        ax === nothing || xlims!(ax, 0, t_end)
    end
    any(c -> hasdaily(get(sims, c.name, nothing)), cases) && axislegend(axq, position=:lt, framevisible=false)
end

"Calendar experiments only: one column per temperature"
function plot_calendar(sims, θ, label, outdir)
    fig = Figure(size=(480 * 3, 380 * 3))
    for (j, T) in enumerate(CAL_TEMPS)
        cases = calendar_cases(T)
        L = mean(get(sims, c.name, (loss=NaN,)).loss for c in cases)
        vals = join(["$(s.name) = $(fmt(v))" for (s, v) in
                     zip(CALENDAR_SPECS, physical_values(:calendar, θ[:calendar], T))], ",  ")
        axq = Axis(fig[1, j], title="$(T) °C, L = $(fmt(L))", subtitle=vals, subtitlesize=14,
                   xlabel="Time [days]", ylabel="Capacity loss [%]")
        axn = Axis(fig[2, j], title="LAMₙ (not fitted)", xlabel="Time [days]", ylabel="LAMₙ [-]")
        axm = Axis(fig[3, j], title="Model loss: SEI (solid), other mechanisms (dashed)",
                   titlesize=16, xlabel="Time [days]", ylabel="Capacity loss [%]")
        calendar_panels!(axq, axn, axm, T, sims)
    end
    Label(fig[0, :], "Calendar ageing fit", fontsize=28, font=:bold)
    Label(fig[4, :], "calendar: $(label[:calendar])", fontsize=12, color=:gray40)
    base = joinpath(outdir, "fit_calendar")
    save(base * ".pdf", fig)
    save(base * ".png", fig, px_per_unit=1)
    println("Saved $base.pdf")
end

function plot_temperature(j, sims, θ, label, outdir)
    T_cal, T_cyc = CAL_TEMPS[j], CYC_TEMPS[j]
    cal_cases = [only(filter(c -> c.name == "cal_T$(T_cal)_SOC$(soc)", CASES[:calendar])) for soc in CAL_SOCS]
    cyc_cases = [only(filter(c -> c.name == "cyc_T$(T_cyc)_Expt$(e)", CASES[:cyclic])) for e in 1:3]

    fig = Figure(size=(430 * 4, 400 * 3))
    sim(case) = get(sims, case.name, nothing)

    # ---- Column 1: calendar --------------------------------------------------------
    cal_loss = mean(s === nothing ? NaN : s.loss for s in sim.(cal_cases))
    ax1 = Axis(fig[1, 1], title="Calendar ($(T_cal) °C), L = $(fmt(cal_loss))",
               xlabel="Time [days]", ylabel="Capacity loss [%]")
    ax2 = Axis(fig[2, 1], title="Calendar LAMₙ (not fitted)", xlabel="Time [days]", ylabel="LAMₙ [-]")
    calendar_panels!(ax1, ax2, nothing, T_cal, sims)
    Label(fig[3, 1], parameter_text(θ, T_cal, cyc_cases),
          fontsize=15, justification=:left, halign=:left, valign=:top, tellwidth=false, tellheight=false)

    # ---- Columns 2-4: cyclic experiments ------------------------------------------------
    ncells = maximum(tg.cell for c in cyc_cases for tg in c.targets)
    for (e, case) in enumerate(cyc_cases)
        col = e + 1
        s = sim(case)
        title = @sprintf("Expt %d: %d-%d %% SoC, %.1f °C, L = %s", e, round(Int, 100case.soc_min),
                         round(Int, 100case.soc_max), case.T_C, s === nothing ? "–" : fmt(s.loss))
        axq = Axis(fig[1, col], title=title, titlesize=17, xlabel=cyc_xlabel(), ylabel="Capacity loss [%]")
        axl = Axis(fig[2, col], xlabel=cyc_xlabel(), ylabel="LAM, LLI [-]")
        axr = Axis(fig[3, col], xlabel=cyc_xlabel(), ylabel="ΔR [mΩ]")
        linkxaxes!(axq, axl, axr)

        if hasdaily(s)
            d = s.daily
            x = cyc_x(d)
            if all(b -> hasproperty(d, b[2]), BANDS)   # capacity loss split by mechanism
                C0 = d.C_Ah[1]
                lower = zeros(nrow(d))
                for (k, (lab, colname)) in enumerate(BANDS)
                    upper = lower .+ 100 .* (d[!, colname] .- d[1, colname]) ./ C0
                    band!(axq, x, lower, upper, color=(BAND_COLORS[k], 0.75), label=lab)
                    lower = upper
                end
            end
            lines!(axq, x, 100 .* (1 .- d.Q_rel), color=:black, linewidth=2, label="Model")
            for (i, (q, lab)) in enumerate(((:LAMp, "LAMₚ"), (:LAMn, "LAMₙ"), (:LLI, "LLI")))
                lines!(axl, x, d[!, q], color=LINE_COLORS[i], linewidth=2, label=lab)
            end
            hasproperty(d, :dR) && lines!(axr, x, 1000 .* d.dR, color=:black, linewidth=2)
        end

        q = targets(case, :Q)
        scatter_cells!(axq, cyc_x(q), [100 * (1 - tg.value) for tg in q], [tg.cell for tg in q])
        for (i, qty) in enumerate((:LAMp, :LAMn, :LLI))
            tg = targets(case, qty)
            scatter_cells!(axl, cyc_x(tg), [t.value for t in tg], [t.cell for t in tg], color=LINE_COLORS[i])
        end
        tg = targets(case, :dR)
        scatter_cells!(axr, cyc_x(tg), [1000 * t.value for t in tg], [t.cell for t in tg])

        if e == 3
            if hasdaily(s)   # no labelled plots without a simulation
                axislegend(axq, position=:lt, framevisible=false, labelsize=16)
                axislegend(axl, position=:lt, framevisible=false, labelsize=16)
            end
            elems = [[LineElement(color=:black, linewidth=2)];
                     [MarkerElement(marker=CELL_MARKERS[mod1(k, length(CELL_MARKERS))], color=:gray40, markersize=9)
                      for k in 1:ncells]]
            axislegend(axr, elems, ["Model"; ["Cell $k" for k in 1:ncells]], position=:lt,
                       framevisible=false, labelsize=16)
        end
    end

    note = "calendar: $(label[:calendar])   cyclic: $(label[:cyclic])"
    Label(fig[0, :], "Calendar $(T_cal) °C  ·  cyclic $(T_cyc) °C", fontsize=28, font=:bold)
    Label(fig[4, :], note, fontsize=12, color=:gray40)

    base = joinpath(outdir, "fit_T$(T_cyc)_combined")
    save(base * ".pdf", fig)
    save(base * ".png", fig, px_per_unit=1)
    println("Saved $base.pdf")
end

function plot_parameters(θ, outdir; stages=(:calendar, :cyclic))
    items = [(stage, i, s) for stage in stages for (i, s) in enumerate(STAGE_SPECS[stage])]
    ncol = 4
    fig = Figure(size=(380 * ncol, 300 * cld(length(items), ncol)), fontsize=18)
    Ts = range(-5, 50, length=111)
    for (k, (stage, i, s)) in enumerate(items)
        deg = DEGREES[stage][i]
        ax = Axis(fig[cld(k, ncol), mod1(k, ncol)], title="$(s.name) ($(stage), degree $deg)",
                  xlabel="T [°C]", yscale=s.logscale ? log10 : identity)
        lines!(ax, Ts, [physical_values(stage, θ[stage], T)[i] for T in Ts], color=:black, linewidth=2)
        temps = sort(unique(c.T_C for c in CASES[stage]))
        scatter!(ax, temps, [physical_values(stage, θ[stage], T)[i] for T in temps], color=DATA_COLOR, markersize=10)
    end
    Label(fig[0, :], "Fitted parameters vs. temperature (dots: experiment temperatures)", fontsize=22, font=:bold)
    f = joinpath(outdir, "parameters_vs_temperature.pdf")
    save(f, fig)
    println("Saved $f")
end

function plot_main(args=ARGS)
    reuse = "--reuse" in args
    stages = "--calendar" in args ? (:calendar,) : (:calendar, :cyclic)
    pos = filter(a -> !startswith(a, "--"), args)
    length(pos) == 1 || error("usage: julia --project=. -t 8 src/plot_temperature_dependent.jl <run dir> [--reuse] [--calendar]")
    rundir = abspath(pos[1])
    isdir(rundir) || error("$rundir is not a directory")
    outdir = joinpath(rundir, "plots")
    simdir = joinpath(outdir, "sim")
    mkpath(outdir)

    θ, label = setup_plot!(rundir)
    sims = reuse ? load_cached(rundir, simdir; stages) : simulate_all(θ, simdir; stages)

    CairoMakie.set_theme!(theme_latexfonts(), fontsize=20)
    plot_calendar(sims, θ, label, outdir)
    if :cyclic in stages
        for j in eachindex(CYC_TEMPS)
            plot_temperature(j, sims, θ, label, outdir)
        end
    end
    plot_parameters(θ, outdir; stages)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    plot_main()
end
