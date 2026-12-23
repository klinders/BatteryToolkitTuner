# Cell heating of BatteryToolkit's SPMe with CoreSurfaceThermal (default thermal parameters)
# against PyBaMM's TSPMe and the measured LG M50 discharges of Brosa Planella, Sheikh &
# Widanage (2021). The data, our model and the set-up are in src/thermal_setup.jl.
#
# - BatteryToolkit: the "default" set, i.e. the CoreSurfaceThermal defaults; compared with
#   the measured can temperature through thermal.T_surf (thermal.T_core is shown dotted).
# - TSPMe: PyBaMM with the paper's set-up and lumped thermal fit, from src/tspme_pybamm.py;
#   its single (x-averaged) cell temperature is compared with the measured can temperature,
#   as in the paper. Left out when its output is missing.
#
# Run from the repository root:
#   <python with pybamm 23.x> src/tspme_pybamm.py      (once, for the TSPMe curves)
#   julia --project=. src/thermal_validation.jl
# Writes plots/thermal/comp_exp_<T>degC.{pdf,png} and plots/thermal/errors.txt

include(joinpath(@__DIR__, "thermal_setup.jl"))

const default_thermal = Dict(thermal_sets)["default"]

## Error measures, over all cells together

# Linear interpolation of (t, y) at tq; tq must lie within t
function interp(t, y, tq)
    return [begin
        k = clamp(searchsortedlast(t, τ), 1, length(t) - 1)
        y[k] + (y[k+1] - y[k])*(τ - t[k])/(t[k+1] - t[k])
    end for τ in tq]
end

# RMSE of a model's voltage and temperature (°C) against all cells, over the model's time span
function errors(t_model, v_model, T_model, data)
    tt = Float64[]; vv = Float64[]; TT = Float64[]
    for (cell, seg) in data
        cell in cells_ignore && continue
        keep = seg.t .<= t_model[end]
        append!(tt, seg.t[keep]); append!(vv, seg.v[keep]); append!(TT, seg.temp[keep])
    end
    v = interp(t_model, v_model, tt)
    Tm = interp(t_model, T_model, tt)
    rmse(a, b) = sqrt(sum(abs2, a .- b)/length(a))
    return (RMSE_V=rmse(v, vv), RMSE_T=rmse(Tm, TT), rise_data=maximum(TT) - minimum(TT),
            rise_model=maximum(Tm) - minimum(Tm))
end

## Run and plot

CairoMakie.set_theme!(theme_latexfonts(), fontsize=14)
colors = Makie.wong_colors()
errfile = joinpath(plotdir, "errors.txt")

open(errfile, "w") do io
    @printf(io, "%-6s %-5s %-15s %8s %10s %10s %14s %15s\n", "T[°C]", "C", "model", "T_amb", "RMSE V[mV]", "RMSE T[K]", "rise data[K]", "rise model[K]")
end
function log_errors(T, Crate, label, T_amb, e)
    open(errfile, "a") do io
        @printf(io, "%-6d %-5.1f %-15s %8.2f %10.1f %10.2f %14.2f %15.2f\n", T, Crate, label, T_amb, 1e3*e.RMSE_V, e.RMSE_T, e.rise_data, e.rise_model)
    end
    @info "  $(label): RMSE V = $(round(1e3*e.RMSE_V, digits=1)) mV, RMSE T = $(round(e.RMSE_T, digits=2)) K"
end

missing_tspme = false

for T in temperatures
    f = Figure(size=(900, 900))
    for (k, Crate) in enumerate(Crates)
        data, T_amb = experiment_data(Crate, T)
        t_end = maximum(seg.t[end] for (cell, seg) in data if !(cell in cells_ignore))
        @info "T=$(T) °C, $(rate_label(Crate)): ambient $(round(T_amb, digits=2)) °C, $(round(t_end)) s"

        axV = Axis(f[k, 1], xlabel="Time (s)", ylabel="Voltage (V)", title=rate_label(Crate))
        axT = Axis(f[k, 2], xlabel="Time (s)", ylabel="Cell temperature (°C)", title=rate_label(Crate))

        # Measurements
        for (j, cell) in enumerate(sort(collect(keys(data))))
            cell in cells_ignore && continue
            seg = data[cell]
            lines!(axV, seg.t, seg.v, color=(:gray40, 0.6), linestyle=:dash, linewidth=1, label=(j == 1 ? "data" : nothing))
            lines!(axT, seg.t, seg.temp, color=(:gray40, 0.6), linestyle=:dash, linewidth=1, label=(j == 1 ? "data" : nothing))
        end

        # PyBaMM TSPMe
        file = pybamm_file(T, Crate)
        if isfile(file)
            q = CSV.read(file, DataFrame)
            log_errors(T, Crate, "TSPMe", T_amb, errors(q.t, q.V, q.T .- 273.15, data))
            lines!(axV, q.t, q.V, color=:black, linewidth=1.5, label="TSPMe (PyBaMM)")
            lines!(axT, q.t, q.T .- 273.15, color=:black, linewidth=1.5, label="TSPMe (PyBaMM)")
        else
            global missing_tspme = true
        end

        # BatteryToolkit
        sol = simulate_experiment(Crate, T, T_amb, default_thermal, t_end)
        if !SciMLBase.successful_retcode(sol)
            @warn "BatteryToolkit at $(T) °C, $(rate_label(Crate)): retcode $(sol.retcode)"
        end
        T_surf = sol[sys.thermal.T_surf] .- 273.15
        log_errors(T, Crate, "BatteryToolkit", T_amb, errors(sol.t, sol[sys.cell.v], T_surf, data))
        lines!(axV, sol.t, sol[sys.cell.v], color=colors[1], linewidth=1.5, label="BatteryToolkit")
        lines!(axT, sol.t, T_surf, color=colors[1], linewidth=1.5, label="BatteryToolkit, surface")
        lines!(axT, sol.t, sol[sys.thermal.T_core] .- 273.15, color=colors[1], linestyle=:dot, label="BatteryToolkit, core")

        k == 1 && axislegend(axV, position=:lb, framevisible=false)
        k == 1 && axislegend(axT, position=:rt, framevisible=false)
    end
    Label(f[0, :], "Ambient temperature: $(T) °C", fontsize=18)
    save(joinpath(plotdir, "comp_exp_$(T)degC.pdf"), f)
    save(joinpath(plotdir, "comp_exp_$(T)degC.png"), f, px_per_unit=1.5)
end

missing_tspme && @warn "Some TSPMe results are missing in $(outdir): run src/tspme_pybamm.py"
print(read(errfile, String))
