# =============================================================================
#  Work-precision benchmark of ODE solvers for the cyclic SPMe ageing model
# =============================================================================
#
#  Solves the cyclic model of src/tune_temperature_dependent.jl (initial guess of
#  the cyclic parameters, calendar polynomials from a calendar fit) for the three
#  25 °C Kirkaldy protocols with several solvers, two Jacobian treatments and four
#  tolerances, and compares the daily capacity fade, LLI, LAM_PE and LAM_NE with a
#  tight-tolerance reference.
#
#      julia --project=. src/benchmark_solvers.jl [calendar_best.json] [output dir]
#      julia --project=. src/plot_solver_benchmark.jl [output dir]
#
#  Accuracy and solver statistics come from one run per configuration; wall times are
#  the fastest of WP_ROUNDS runs, made in rounds over all configurations in shuffled order
#  so that slow drifts of the machine (turbo, thermal, background load) affect all of them
#  alike. Times use the monotonic clock (a suspend is not counted). Run on an otherwise
#  idle machine: timings are single-core wall times.
# =============================================================================

const CAL_JSON = length(ARGS) >= 1 ? ARGS[1] :
    joinpath(@__DIR__, "..", "output", "tdep_20261201-140347", "calendar_best.json")
const WP_OUT = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__, "..", "output", "solver_benchmark")

const WP_DAYS = 10
const WP_CASES = [4, 5, 6]                       # cyc_T25_Expt1/2/3 (SoC 0-30, 70-85, 85-100 %)
const WP_RTOL = [1e-3, 1e-4, 1e-5, 1e-6]         # abstol = 1e-3·reltol (the first is the tuner setting)
const WP_LIMIT = 900.0                           # s, wall-clock limit per run
const WP_ROUNDS = 3                              # timing rounds (shuffled order, fastest kept)

ENV["TDEP_CYCLIC_T_END_DAYS"] = string(WP_DAYS)
include(joinpath(@__DIR__, "tune_temperature_dependent.jl"))
using SparseArrays, Random

const WP_SOLVERS = [("QNDF", QNDF), ("FBDF", FBDF), ("Rodas5P", Rodas5P), ("Rodas4P", Rodas4P), ("Rodas23W", Rodas23W)]
const WP_JAC = [(:dense, "dense AD"), (:sparse, "sparse AD"), (:sparsejac, "sparse analytic")]

function main_benchmark()
    mkpath(WP_OUT)
    cfg = load_config()
    setup!(cfg)
    set_calendar_coeffs!(load_coefficients(CAL_JSON, :calendar))

    M = get_model(:cyclic)
    sys = M.sys
    u0b = [sys.Iin => I_INITIAL, sys.Tin => 298.15, sys.soc_min => 0.0, sys.soc_max => 0.3]
    probs = Dict(:dense => ODEProblem(sys, u0b, (0.0, DAY)),          # ForwardDiff, dense LU
                 :sparse => ODEProblem(sys, u0b, (0.0, DAY); sparse=true),  # ForwardDiff with colouring, KLU
                 :sparsejac => ODEProblem(sys, u0b, (0.0, DAY); sparse=true, jac=true))
    G = M.getters

    function simulate(c, alg, which; days=WP_DAYS, kw...)
        case = CASES[:cyclic][c]
        θ = initial_coefficients(:cyclic)
        u0 = case_u0(sys, case)
        prob = remake(probs[which]; u0=u0, p=parameter_pairs(sys, :cyclic, θ, case.T_C),
                      tspan=(0.0, days * DAY), build_initializeprob=false)
        deadline = time_ns() + round(UInt64, WP_LIMIT * 1e9)
        wd = DiscreteCallback((u, tt, integ) -> time_ns() > deadline, terminate!; save_positions=(false, false))
        t0 = time_ns()
        sol = solve(prob, alg; saveat=DAY, maxiters=10^8, callback=wd, kw...)
        return sol, (time_ns() - t0) / 1e9
    end

    # daily outputs (the solution also holds the event points)
    function daily(sol)
        sol.t[end] < WP_DAYS * DAY * (1 - 1e-9) && return nothing
        # last saved point at each whole day (an event can coincide with a save time)
        idx = [findlast(t -> abs(t - d * DAY) <= 1.0, sol.t) for d in 0:WP_DAYS]
        any(isnothing, idx) && return nothing
        C = G.C(sol)
        return (fade=1 .- C[idx] ./ C[idx[1]], LLI=G.LLI(sol)[idx], LAMp=G.LAMp(sol)[idx], LAMn=G.LAMn(sol)[idx])
    end
    nerr(d, r, q) = maximum(abs.(d[q] .- r[q])) / maximum(abs.(r[q]))

    # compile every solver/Jacobian combination before timing
    for (_, S) in WP_SOLVERS, (jw, _) in WP_JAC
        simulate(5, S(), jw; days=0.05)
    end

    refs = Dict{Int,Any}()
    open(joinpath(WP_OUT, "wp_reference.csv"), "w") do io
        println(io, "case,reference,reference_wall_s,check,check_reltol,check_wall_s,max_normalised_difference")
        for c in WP_CASES
            s1, w1 = simulate(c, Rodas5P(), :sparsejac; reltol=1e-9, abstol=1e-12)
            d1 = daily(s1)
            d1 === nothing && error("reference failed for case $c: $(s1.retcode)")
            refs[c] = d1
            chk = nothing
            for (n, S, rt) in (("QNDF", QNDF, 1e-8), ("FBDF", FBDF, 1e-8), ("Rodas4P", Rodas4P, 1e-9))
                s2, w2 = simulate(c, S(), :sparsejac; reltol=rt, abstol=1e-3 * rt)
                d2 = daily(s2)
                if SciMLBase.successful_retcode(s2) && d2 !== nothing
                    chk = (n, rt, w2, d2); break
                end
            end
            n, rt, w2, d2 = chk
            agree = maximum(nerr(d2, d1, q) for q in (:fade, :LLI, :LAMp, :LAMn))
            @printf(io, "%s,Rodas5P 1e-9,%.2f,%s,%.0e,%.2f,%.4e\n", CASES[:cyclic][c].name, w1, n, rt, w2, agree)
            flush(io)
        end
    end

    # accuracy and solver statistics: one run per configuration
    configs = [(c, sn, S, jw, jn, rt) for c in WP_CASES for (sn, S) in WP_SOLVERS for (jw, jn) in WP_JAC for rt in WP_RTOL]
    rows = Dict{Int,Any}()
    for (k, (c, sn, S, jw, jn, rt)) in enumerate(configs)
        sol, w = simulate(c, S(), jw; reltol=rt, abstol=1e-3 * rt)
        d = SciMLBase.successful_retcode(sol) ? daily(sol) : nothing
        e = d === nothing ? fill(NaN, 4) : [nerr(d, refs[c], q) for q in (:fade, :LLI, :LAMp, :LAMn)]
        # the solver can return Success with NaN in the interpolated (saveat) output
        status = string(sol.retcode)
        SciMLBase.successful_retcode(sol) && !all(isfinite, e) && (status = "NaNOutput")
        rows[k] = (status=status, stats=sol.stats, err=e, fade=d === nothing ? NaN : d.fade[end], walls=[w])
        @printf("%s %-8s %-16s reltol %.0e: %s %.2f s, error %.2e\n", CASES[:cyclic][c].name, sn, jn, rt,
                status, w, maximum(e))
    end
    # timing rounds in shuffled order
    rng = MersenneTwister(1)
    for round in 2:WP_ROUNDS
        for k in shuffle(rng, collect(eachindex(configs)))
            rows[k].status in ("Success", "NaNOutput") || continue
            c, sn, S, jw, jn, rt = configs[k]
            push!(rows[k].walls, simulate(c, S(), jw; reltol=rt, abstol=1e-3 * rt)[2])
        end
        println("timing round $round done")
    end
    open(joinpath(WP_OUT, "wp_results.csv"), "w") do io
        println(io, "case,soc_window,solver,jacobian,reltol,abstol,retcode,wall_s,wall_median_s,steps,rejected,f_evals,jac_evals,factorizations,err_fade,err_LLI,err_LAMp,err_LAMn,err_max,fade_end")
        for (k, (c, sn, S, jw, jn, rt)) in enumerate(configs)
            r = rows[k]; st = r.stats; case = CASES[:cyclic][c]
            @printf(io, "%s,%.2f-%.2f,%s,%s,%.0e,%.0e,%s,%.3f,%.3f,%d,%d,%d,%d,%d,%.4e,%.4e,%.4e,%.4e,%.4e,%.6e\n",
                    case.name, case.soc_min, case.soc_max, sn, jn, rt, 1e-3 * rt, r.status, minimum(r.walls),
                    median(r.walls), st.naccept, st.nreject, st.nf, st.njacs, st.nw, r.err..., maximum(r.err), r.fade)
        end
    end
    println("Results in $WP_OUT")
end

main_benchmark()
