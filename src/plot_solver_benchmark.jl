# =============================================================================
#  Figure and table of the ODE-solver work-precision benchmark
# =============================================================================
#
#  Reads <dir>/wp_results.csv and <dir>/wp_reference.csv (written by
#  src/benchmark_solvers.jl) and writes
#      <dir>/solver_work_precision.pdf   work-precision diagram, one panel per case
#      <dir>/solver_table.tex            booktabs table (to \input in a paper)
#      <dir>/solver_table.pdf            the same table compiled stand-alone
#
#  julia --project=. src/plot_solver_benchmark.jl [dir]     (default output/solver_benchmark)
# =============================================================================

using CSV, DataFrames, Printf, Statistics
using CairoMakie

dir = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "output", "solver_benchmark")
res = CSV.read(joinpath(dir, "wp_results.csv"), DataFrame)
ref = CSV.read(joinpath(dir, "wp_reference.csv"), DataFrame)

const SOLVERS = ["QNDF", "FBDF", "Rodas5P", "Rodas4P", "Rodas23W"]
const JACS = ["dense AD", "sparse AD", "sparse analytic"]
const TABLE_RTOLS = [1e-3, 1e-5]   # old and new tuner setting
# categorical slots 1-5 of the validated default palette, in fixed order
const COLORS = Dict(zip(SOLVERS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
const MARKERS = Dict(zip(SOLVERS, [:circle, :rect, :utriangle, :diamond, :dtriangle]))
const CASE_TITLE = Dict(
    "cyc_T25_Expt1" => "SoC 0–30 %",
    "cyc_T25_Expt2" => "SoC 70–85 %",
    "cyc_T25_Expt3" => "SoC 85–100 %",
)
cases = unique(res.case)
const CPU = Sys.cpu_info()[1].model
ok(r) = r.retcode == "Success" && isfinite(r.err_max)

# -----------------------------------------------------------------------------
#  Work-precision figure
# -----------------------------------------------------------------------------
set_theme!(Theme(fontsize=8.5, Axis=(xgridcolor=(:black, 0.07), ygridcolor=(:black, 0.07),
    spinewidth=0.6, xtickwidth=0.6, ytickwidth=0.6, xticksize=3, yticksize=3,
    titlefont=:regular, titlesize=8.5, xlabelpadding=2, ylabelpadding=2)))
fig = Figure(size=(504, 120 + 125 * length(JACS)), figure_padding=(4, 8, 4, 4))   # 7 in wide (two-column width)

ok_rows = res[[ok(r) for r in eachrow(res)], :]
emin, emax = extrema(ok_rows.err_max)
tmin, tmax = extrema(ok_rows.wall_s)
xl = (10.0^floor(log10(emin)) / 1.5, 10.0^ceil(log10(emax)) * 1.5)
yl = (tmin / 1.4, tmax * 1.4)
xt = [10.0^k for k in -8:2:2 if xl[1] <= 10.0^k <= xl[2]]
xticks = (xt, [k == 0 ? "1" : rich("10", superscript(string(k))) for k in round.(Int, log10.(xt))])
yt = filter(v -> yl[1] <= v <= yl[2], [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
yticks = (yt, [v < 1 ? string(v) : string(round(Int, v)) for v in yt])
rowname = Dict("dense AD" => "dense Jacobian\n(ForwardDiff, dense LU)",
               "sparse AD" => "sparse Jacobian\n(ForwardDiff, KLU)",
               "sparse analytic" => "sparse symbolic\nJacobian (KLU)")

axes = Matrix{Axis}(undef, length(JACS), length(cases))
for (i, jac) in enumerate(JACS), (j, c) in enumerate(cases)
    ax = Axis(fig[i, j]; xscale=log10, yscale=log10, xticks=xticks, yticks=yticks,
        title=i == 1 ? get(CASE_TITLE, c, c) : "",
        xlabel=i == length(JACS) ? "max. normalised error" : "",
        ylabel=j == 1 ? "wall time (s)" : "")
    limits!(ax, xl, yl)
    refdiff = only(ref[ref.case .== c, :max_normalised_difference])
    vspan!(ax, xl[1], refdiff; color=(:black, 0.07))
    for s in SOLVERS
        d = sort(res[(res.case .== c) .& (res.solver .== s) .& (res.jacobian .== jac), :], :reltol, rev=true)
        d = d[[ok(r) for r in eachrow(d)], :]
        isempty(d) && continue
        lines!(ax, d.err_max, d.wall_s; color=COLORS[s], linewidth=1.5)
        scatter!(ax, d.err_max, d.wall_s; marker=MARKERS[s], markersize=7, color=COLORS[s],
                 strokecolor=:white, strokewidth=0.8)
    end
    j > 1 && hideydecorations!(ax; grid=false, ticks=false)
    i < length(JACS) && hidexdecorations!(ax; grid=false, ticks=false)
    axes[i, j] = ax
end
for (i, jac) in enumerate(JACS)
    Label(fig[i, length(cases)+1], rowname[jac]; rotation=-pi / 2, fontsize=8.5, tellheight=false,
          padding=(2, 0, 0, 0))
end
solver_entries = [[LineElement(color=COLORS[s], linewidth=1.5),
                   MarkerElement(marker=MARKERS[s], color=COLORS[s], strokecolor=:white, strokewidth=0.8,
                                 markersize=7)] for s in SOLVERS]
Legend(fig[length(JACS)+1, 1:length(cases)],
       [solver_entries..., PolyElement(color=(:black, 0.07))],
       [SOLVERS..., "below reference uncertainty"];
       orientation=:horizontal, framevisible=false, labelsize=8, patchsize=(16, 8), colgap=10,
       padding=(0, 0, 0, 0))
rowgap!(fig.layout, 5)
rowgap!(fig.layout, length(JACS), 4)
colgap!(fig.layout, 6)
save(joinpath(dir, "solver_work_precision.pdf"), fig; pt_per_unit=1)
save(joinpath(dir, "solver_work_precision.png"), fig; px_per_unit=4)

# -----------------------------------------------------------------------------
#  Table: tuner tolerance (reltol 1e-3) and the cheapest setting within 1 % error
# -----------------------------------------------------------------------------
sci(x) = x == 0 ? "0" : (e = floor(Int, log10(abs(x))); m = x / 10.0^e;
                         @sprintf("\\num{%.1fe%d}", m, e))

function block(rt)
    rows = String[]
    base = sum(res[(res.solver .== "QNDF") .& (res.jacobian .== "dense AD") .& (res.reltol .== rt), :wall_s])
    for s in SOLVERS, jac in JACS
        d = res[(res.solver .== s) .& (res.jacobian .== jac) .& (res.reltol .== rt), :]
        nrow(d) == length(cases) || continue
        allok = all(ok, eachrow(d))
        wall = sum(d.wall_s)
        cols = [s, Dict("dense AD" => "dense AD", "sparse AD" => "sparse AD", "sparse analytic" => "sparse symbolic")[jac],
                [@sprintf("%.2f", w) for w in d.wall_s]...,
                @sprintf("%.2f", wall), @sprintf("%.1f", base / wall),
                @sprintf("%d", sum(d.steps)), @sprintf("%.0f", 100 * sum(d.rejected) / (sum(d.steps) + sum(d.rejected))),
                @sprintf("%d", sum(d.factorizations)),
                (allok ? [sci(maximum(d[!, q])) for q in (:err_fade, :err_LLI, :err_LAMp, :err_LAMn)] : fill("--", 4))...]
        push!(rows, join(cols, " & ") * " \\\\")
    end
    return rows
end

case_cols = join([replace(get(CASE_TITLE, c, c), "%" => "\\%") for c in cases], " & ")
body = String[]
for (i, rt) in enumerate(TABLE_RTOLS)
    i > 1 && push!(body, "\\midrule")
    push!(body, "\\multicolumn{14}{l}{\\textit{reltol} $(sci(rt)), \\textit{abstol} $(sci(1e-3 * rt))} \\\\[1pt]")
    append!(body, block(rt))
end
reftxt = join([@sprintf("\\num{%.1e}", only(ref[ref.case .== c, :max_normalised_difference])) for c in cases], ", ")
checks = join(unique(ref.check), "/")

table = """
% Generated by src/plot_solver_benchmark.jl from $(basename(dir))/wp_results.csv
\\begin{tabular}{ll rrr r r r r r rrrr}
\\toprule
 & & \\multicolumn{3}{c}{wall time (s)} & & & & & & \\multicolumn{4}{c}{max. normalised error} \\\\
\\cmidrule(lr){3-5} \\cmidrule(lr){11-14}
solver & Jacobian & $case_cols & total & speed-up & steps & rej.\\ (\\%) & LU & fade & LLI & LAM\\textsubscript{PE} & LAM\\textsubscript{NE} \\\\
\\midrule
$(join(body, "\n"))
\\bottomrule
\\end{tabular}
"""
write(joinpath(dir, "solver_table.tex"), table)

caption = """Solver comparison for 10 simulated days of cycling at 25\\,\\textdegree C
(SPMe with SEI, plating, cracking, LAM and cathode dissolution; 112 states; \\textit{abstol} = \\num{1e-3}\\,\\textit{reltol}).
Speed-up relative to QNDF with a dense ForwardDiff Jacobian at the same tolerance. AD: ForwardDiff;
symbolic: Jacobian generated by ModelingToolkit. Steps, rejected-step
fraction and LU factorisations are summed over the three cases. Errors are the
maximum over the cases and the daily outputs of \\(|x-x_\\mathrm{ref}|/\\max|x_\\mathrm{ref}|\\),
with the reference computed by Rodas5P at \\textit{reltol} \\num{1e-9}; a $checks solution at \\textit{reltol} \\num{1e-8}
differs from it by $reftxt (per case). Wall times are the fastest of three runs
(single core, $(CPU)), made in three rounds over all configurations in random order.
--: the solver returned success but the interpolated daily output contained NaN (Rosenbrock
methods directly after an event)."""
standalone = """
\\documentclass[varwidth=26cm,border=6pt]{standalone}
\\usepackage{booktabs,siunitx}
\\sisetup{exponent-product=\\cdot, round-mode=none}
\\begin{document}
\\footnotesize
\\input{solver_table.tex}

\\vspace{4pt}
\\begin{minipage}{24cm}\\footnotesize $caption\\end{minipage}
\\end{document}
"""
write(joinpath(dir, "solver_table_standalone.tex"), standalone)
cd(dir) do
    run(pipeline(`pdflatex -interaction=nonstopmode -halt-on-error solver_table_standalone.tex`, devnull))
    mv("solver_table_standalone.pdf", "solver_table.pdf"; force=true)
    foreach(f -> rm(f; force=true), ["solver_table_standalone.aux", "solver_table_standalone.log"])
end
println("Wrote solver_work_precision.pdf, solver_table.tex and solver_table.pdf in $dir")
