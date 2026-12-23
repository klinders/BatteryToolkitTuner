# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research scripts that tune the degradation parameters of the SPMe battery model from [BatteryToolkit](src/BatteryToolkit) (ModelingToolkit v10 based) against published ageing datasets, and then validate the tuned parameters. It is not a Julia package: `Project.toml` has no `uuid` and there is no `src/BatteryToolkitTuner.jl` module. Everything is a top-level script that runs in `Main`.

## Setup and running

Julia 1.12.1 (see `[compat]`). `BatteryToolkit` is a git submodule that the Manifest resolves by path (`src/BatteryToolkit`), so it must be checked out before instantiating:

```bash
git submodule update --init
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Run scripts from the repository root:

```bash
julia --project=. run.jl                                # validate at 10/25/40 °C in turn, write plots/cyclic/results_temp_<T>_combined.pdf
julia --project=. -t 3 src/cyclic_ageing_no_exp1.jl     # tune cyclic parameters, one thread per temperature
julia --project=. -t 3 src/cyclic_ageing.jl             # same, including Expt 1 (0-30 % SoC)
julia --project=. src/calendar_ageing.jl                # tune calendar parameters
julia --project=. run_single.jl                         # single-trajectory debug run (uses debug_system, dtmax=1)
```

- The scripts are split into `##` cells and are also meant to be run interactively (VS Code Julia extension / REPL with Revise).
- There is no test suite, linter or CI in this repo. The submodule has its own tests under `src/BatteryToolkit/test`.
- Runs are slow: each loss evaluation simulates 150 days (cyclic) or 365 days (calendar) of ageing per trajectory with `QNDF()`, and PSO does `N=15` particles × 50 iterations. MTK compilation alone takes minutes. Don't start a tuner casually to "check" a change.
- `output/` and `plots/` are gitignored. The cyclic tuners redirect all logging to `output/log.txt` (via `FileLogger`), so the terminal stays silent; tail that file for progress and for the final `result.u`.

## Architecture

### Two-stage tuning, results carried over by hand

1. **Calendar** ([src/calendar_ageing.jl](src/calendar_ageing.jl)) fits SEI and cathode dissolution parameters (`α`, `k_sei`, `D_ec`, `cathode_diss.i₀`, `cathode_diss.Ediss`) to the Kuzhiyil capacity data at 0/25/45 °C × 30/50/80 % SoC. Loss is squared capacity error.
2. **Cyclic** ([src/cyclic_ageing.jl](src/cyclic_ageing.jl), [src/cyclic_ageing_no_exp1.jl](src/cyclic_ageing_no_exp1.jl)) holds the calendar results fixed and fits plating, cracking and LAM parameters to the Kirkaldy data at 10/25/40 °C. Loss is mean squared error on `LAMₚ`, `LAMₙ` and `LLI` (not capacity).
3. **Validation** ([run.jl](run.jl)) loops over the three temperatures one after the other (sequential on purpose: running them in threads can exhaust RAM). Per temperature it simulates three calendar cases (365 days) and three cyclic cases (150 days) with that temperature's parameter sets, logs a cyclic and a calendar (anode LAM) loss, and plots calendar ageing in the first column next to the per-mechanism capacity-loss breakdown of the cyclic experiments.

Nothing is passed between stages programmatically. Optimiser output is pasted into trailing comments of the tuner scripts and into the hardcoded `calendar_results` / `cyclic_results` arrays, which are duplicated in `run.jl`, `run_single.jl` and both cyclic tuners. When results change, update every copy. Each array has one entry per temperature; the calendar entries were fitted at 0/25/45 °C but are reused index-for-index for the cyclic 10/25/40 °C runs.

### Script duplication

`SingleCell`, `charge!`/`discharge!`/`rest!` and the dataset loading are copy-pasted into each script with small differences rather than shared. Only `run.jl` includes [src/functions.jl](src/functions.jl) (`SingleCell`, `test_all_cases`, `load_datasets`). Differences that matter:

- The calendar `SingleCell` has a single `end_soc` input and a charge → rest protocol; the cyclic one has `soc_min`/`soc_max` and a charge ↔ discharge protocol. `functions.jl` switches between the two with `calendar_ageing=true/false` (the calendar variant rests at `soc_max`). `run.jl` compiles both: `sys` for the cyclic cases and `sys_cal` for the calendar cases; the parameter lists keyed on `sys.…` symbols are applied to both.
- The tuners build the cell with `Qcell=4.96, params=OKane2022()`; `run.jl` uses the `functions.jl` defaults (`Qcell=4.89`).
- `cyclic_ageing_no_exp1.jl` is `cyclic_ageing.jl` minus Expt 1. Both use the nominal chamber temperature; `real_temps` (measured cell temperatures) in `cyclic_ageing.jl` is kept only for comparison.
- [run_gpu.jl](run_gpu.jl) is an older copy of the cyclic tuner that sits at the repo root but still uses `../data` and `../plots` paths.

`load_datasets()` returns a flat vector: indices 1–9 are calendar (temperature-major over 0/25/45 °C, then SoC 30/50/80), 10–18 are cyclic (temperature-major over 10/25/40 °C, then Expt 1/2/3). `load_calendar_lam()` returns the anode LAM of the calendar cells (as a fraction) in the same order as indices 1–9; its measurement days differ from the capacity ones.

### The model wrapper

`SingleCell` wraps `BatteryToolkit.SPMe` with a current source and ground. The operating conditions (`Iin`, `Tin`, `soc_min`, `soc_max`/`end_soc`) are declared as *state variables* with `D(x) ~ 0`, not parameters. This is deliberate:

- The cycling protocol is implemented with MTK `continuous_events` whose affects flip `Iin` (`@set! mod.Iin = ...`) when the cell hits a voltage limit (2.5 V / 4.2 V) or an SoC bound.
- Each ensemble trajectory sets its own conditions through `remake(prob, u0 = cases[i], build_initializeprob = false)`, leaving the parameter object free for the optimiser.
- `charge!` ignores events before `t = 3400 s` so that the initial full discharge completes before cycling starts.

### Cell heating

Every `SingleCell` copy takes `thermal=true/false`, and all scripts compile with `thermal=true`. The cell then gets BatteryToolkit's `CoreSurfaceThermal`, a two-state core/surface RC model driven by `cell.Q_heat` (W). `Tin` becomes the ambient (chamber) temperature; the electrochemistry and ageing see `thermal.T_core`, and `thermal.T_surf` is the can temperature. Every case must also set `thermal.T_core` and `thermal.T_surf` to the chamber temperature, because `remake(..., build_initializeprob=false)` otherwise keeps the 298.15 K start. The thermal parameters are `tunable=false`, so they don't enter the `subset_tunables` buffer. The tuned results in the scripts were fitted isothermally (with `real_temps` as the cell temperature in `cyclic_ageing.jl`).

### Optimisation plumbing

`subset_tunables(sys, [...])` restricts the system's tunable buffer to the parameters being fitted. `build_loss_objective` (DiffEqParamEstim) is given an `EnsembleProblem` plus a custom `prob_generator` (`eprob_func`) that writes the candidate vector into that buffer with `SciMLStructures.replace(SciMLStructures.Tunable(), ps, p)`. The optimiser is `PSO` from OptimizationMetaheuristics with box bounds.

The vectors `p0`, `lb`, `ub` and `result.u` are positional in the tunable buffer's order, which MTK decides — it is not the order of the list passed to `subset_tunables` (the per-entry comments on `p0` in the cyclic tuners show the order actually assumed, and it differs from that list). When adding or removing a tunable, check the order with `tunable_parameters(sys)` before editing the bounds.

A failed trajectory adds `Inf` to the loss, so a solver failure shows up as an `Inf` objective rather than an error.

### Units

Simulation time is in seconds, dataset time in days (`day = 3600*24`, `saveat = day`). Kirkaldy capacities are in mA·h, model capacity (`cell.C_cell`) in A·h. `load_datasets()` converts the Kuzhiyil capacities to mA·h, whereas `calendar_ageing.jl` reads them directly in A·h.

## Data

- `data/Kuzhiyil/*.mat` — calendar ageing RPT data, read with MAT.jl as `data["Temperature_$T"]["SOC_$soc"]["Days" | "Capacity_Mean"]`.
- `data/Kirkaldy/Expt N - TdegC - Processed Data.csv` — per-temperature averages used by the scripts; the `cell X` files are the individual cells. Expt 1/2/3 are 0–30 %, 70–85 % and 85–100 % SoC cycling; Expt 4 (WLTP) and Expt 5 (0–100 %) are present but not used yet.
