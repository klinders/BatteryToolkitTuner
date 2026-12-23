# Heat sources of our SPMe against PyBaMM's TSPMe, for the LG M50 discharges of Brosa
# Planella, Sheikh & Widanage (2021) at 1C and 2C, 0 and 25 °C, with their fitted lumped
# thermal parameters ("paper fit" in src/thermal_setup.jl).
#
# 1. Simulates our SPMe and writes every heat term in W to output/thermal/ours_T<T>_C<C>.csv.
# 2. Checks our total: the terms must add up to cell.Q_heat, and the irreversible heat must
#    equal i⋅(U₀ − v), the loss in the voltage equation (U₀ is the OCV at the particle
#    surfaces), plus the reversible heat.
# 3. If output/thermal/pybamm_T<T>_C<C>.csv exist (from src/tspme_pybamm.py), prints
#    the heat per source over the discharge for both models and plots them.
#
# Run from the repository root:
#   <python with pybamm 23.x> src/tspme_pybamm.py     (optional, for the comparison)
#   julia --project=. src/heat_sources.jl
# Writes plots/thermal/heat_sources_vs_tspme.{pdf,png}

include(joinpath(@__DIR__, "thermal_setup.jl"))

const cases = [(0, 1), (25, 1), (0, 2), (25, 2)]

paper_fit = Dict(thermal_sets)["paper fit"]
p = chen2020_pybamm()
A = p.Hcc*p.Wcc*p.n_el
L = p.e.Lₙ + p.e.Lₛ + p.e.Lₚ
c = sys.cell

# Heat terms of the SPMe; the volumetric ones (W/m³ of the A⋅L sandwich) are scaled to W
terms = [
    ("Q_heat", c.Q_heat, 1.0),      # total
    ("Q_e", c.el.Qtₑ, A*L),         # electrolyte: ohmic and concentration
    ("Q_s", c.Qtₛ, A*L),            # solid ohmic
    ("Q_f", c.Qtf, A*L),            # SEI film resistance
    ("Q_r", c.Qtᵢ, A*L),            # reaction (irreversible)
    ("Q_rev", c.Qt_rev, A*L),       # reversible (entropic)
    ("Q_sei", c.Qt_sei, A*L),       # side reactions
    ("Q_crk", c.Qt_cracking_sei, A*L),
    ("Q_pl", c.Qt_plating, A*L),
]

## Simulate and check

ours = Dict{Tuple{Int,Int},DataFrame}()
for (T, Crate) in cases
    _, T_amb = experiment_data(Crate, T)
    sol = simulate_experiment(Crate, T, T_amb, paper_fit, Crate == 1 ? 10700.0 : 8950.0)
    SciMLBase.successful_retcode(sol) || @warn "$(T) °C, $(Crate)C: retcode $(sol.retcode)"

    df = DataFrame(t=sol.t, V=sol[c.v], I=sol[c.i], T_surf=sol[sys.thermal.T_surf], T_core=sol[sys.thermal.T_core])
    for (name, var, scale) in terms
        df[!, name] = sol[var] .* scale
    end
    df.Q_bal = df.I .* (sol[c.U₀] .- df.V) .+ df.Q_rev
    # electrolyte heat against the electrolyte loss in the voltage equation
    df.Q_e_volt = -df.I .* (sol[c.el.ηₑ] .+ sol[c.el.Δϕₑ])
    CSV.write(joinpath(outdir, "ours_T$(T)_C$(Crate).csv"), df)
    ours[(T, Crate)] = df

    sum_terms = sum(df[!, n] for (n, _, _) in terms[2:end])
    discharge = df.I .> 1e-6
    @printf("%2d °C, %dC (ambient %.2f °C): max |Σ terms − Q_heat| = %.1e W, during discharge |Q_bal − Q_heat| ≤ %.4f W, |Q_e − electrolyte loss| ≤ %.4f W\n",
        T, Crate, T_amb, maximum(abs.(sum_terms .- df.Q_heat)), maximum(abs.(df.Q_bal[discharge] .- df.Q_heat[discharge])),
        maximum(abs.(df.Q_e[discharge] .- df.Q_e_volt[discharge])))
end

## Compare with the TSPMe

if !all(isfile(pybamm_file(T, Crate)) for (T, Crate) in cases)
    @warn "No PyBaMM results in $(outdir): run src/tspme_pybamm.py for the comparison"
else
    trapz(t, y) = sum((y[2:end] .+ y[1:end-1]) .* diff(t))/2
    energy(df, col) = (m = df.I .> 1e-6; trapz(df.t[m], df[m, col])/1e3)

    println("\nHeat over the discharge (kJ)")
    @printf("%-12s | %8s %8s %8s %8s | %8s %8s %8s\n", "case", "ours", "ohmic", "reaction", "revers.", "TSPMe", "ohmic", "reaction")
    pyb = Dict(k => CSV.read(pybamm_file(k...), DataFrame) for k in cases)
    for (T, Crate) in cases
        o = ours[(T, Crate)]; q = pyb[(T, Crate)]
        ohmic = energy(o, :Q_e) + energy(o, :Q_s) + energy(o, :Q_f)
        @printf("%2d °C, %dC   | %8.2f %8.2f %8.2f %8.2f | %8.2f %8.2f %8.2f\n", T, Crate,
            energy(o, :Q_heat), ohmic, energy(o, :Q_r), energy(o, :Q_rev),
            energy(q, :W_tot), energy(q, :W_ohm), energy(q, :W_irr))
    end

    CairoMakie.set_theme!(theme_latexfonts(), fontsize=14)
    colors = Makie.wong_colors()
    f = Figure(size=(1000, 800))
    for (k, (T, Crate)) in enumerate(cases)
        o = ours[(T, Crate)]; q = pyb[(T, Crate)]
        o = o[o.I .> 1e-6, :]; q = q[q.I .> 1e-6, :]
        ax = Axis(f[(k-1)÷2+1, (k-1)%2+1], title="$(T) °C, $(Crate)C discharge", xlabel="Time (s)", ylabel="Heat (W)")
        hlines!(ax, [0], color=:gray80)
        lines!(ax, q.t, q.W_tot, color=:black, linewidth=2, label="TSPMe total")
        lines!(ax, o.t, o.Q_heat, color=colors[1], linewidth=2, label="our total")
        lines!(ax, o.t, o.Q_heat .- o.Q_rev, color=colors[1], linestyle=:dash, label="our total without reversible")
        lines!(ax, q.t, q.W_ohm, color=:gray50, label="TSPMe ohmic")
        lines!(ax, o.t, o.Q_e .+ o.Q_s .+ o.Q_f, color=colors[2], linestyle=:dash, label="our ohmic")
        lines!(ax, q.t, q.W_irr, color=:gray50, linestyle=:dot, label="TSPMe reaction")
        lines!(ax, o.t, o.Q_r, color=colors[2], linestyle=:dot, label="our reaction")
        lines!(ax, o.t, o.Q_rev, color=colors[3], label="our reversible (TSPMe: none)")
        k == 1 && axislegend(ax, position=:lt, framevisible=false, labelsize=10)
    end
    Label(f[0, :], "Heat sources: our SPMe against PyBaMM's TSPMe (Chen2020, set-up of Brosa Planella et al. 2021)", fontsize=16)
    save(joinpath(plotdir, "heat_sources_vs_tspme.pdf"), f)
    save(joinpath(plotdir, "heat_sources_vs_tspme.png"), f, px_per_unit=1.5)
end
