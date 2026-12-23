
using CairoMakie
using ColorSchemes
using CSV
using MAT
using JLD2
using OrdinaryDiffEq
using Revise

include("src/functions.jl")

t_end = 150

# One system per protocol: sys cycles between soc_min and soc_max, sys_cal charges to soc_max and rests
@mtkcompile sys = SingleCell(calendar_ageing=false, thermal=true)
@mtkcompile sys_cal = SingleCell(calendar_ageing=true, thermal=true)

calendar_results = [
    [
        sys.cell.α=>0.2000000000000000, 
        sys.cell.k_sei=>2.141364510787677e-15, 
        sys.cell.D_ec=>7.271349692756622e-21, 
        sys.cell.cathode_diss.i₀=>0.007631492283260097, 
        sys.cell.cathode_diss.Ediss=>4.5
    ],
    [
        sys.cell.α=>0.3847905431966652, 
        sys.cell.k_sei=>4.552377035512908e-16, 
        sys.cell.D_ec=>2.926256584834017e-22, 
        sys.cell.cathode_diss.i₀=>1.0e-6, 
        sys.cell.cathode_diss.Ediss=>3.5
    ],
    [
        sys.cell.α=>0.7645442059411685, 
        sys.cell.k_sei=>6.141416974111299e-15, 
        sys.cell.D_ec=>3.0989558838167383e-22, 
        sys.cell.cathode_diss.i₀=>1.0e-6, 
        sys.cell.cathode_diss.Ediss=>3.5
    ],
]

cyclic_results = [
    [
        sys.cell.plating.k_plating=>1e-10,
        sys.cell.plating.γ₀=>1e-7,
        sys.cell.plating.α_plating=>0.7,  
        sys.cell.cracking_n.k_cr=>1e-20,
        sys.cell.cracking_n.m_cr=>2.2,
        sys.cell.cracking_n.b_cr=>1.12,
        sys.cell.lam_n.β_LAM=>6.778e-7,
        sys.cell.lam_p.β_LAM=>2.778e-7,
        sys.cell.lam_n.m_LAM=>2.0,
        sys.cell.lam_p.m_LAM=>1.5,
        sys.cell.lam_n.σ_c=>6e7,
    ],
    [
        sys.cell.plating.k_plating=>1e-10,
        sys.cell.plating.γ₀=>1e-7,
        sys.cell.plating.α_plating=>0.7,  
        sys.cell.cracking_n.k_cr=>1.0e-20,
        sys.cell.cracking_n.m_cr=>2.2,
        sys.cell.cracking_n.b_cr=>1.12,
        sys.cell.lam_n.β_LAM=>2.778e-7,
        sys.cell.lam_p.β_LAM=>1.778e-7,
        sys.cell.lam_n.m_LAM=>1.0,
        sys.cell.lam_p.m_LAM=>1.05,
        sys.cell.lam_n.σ_c=>6e7,
    ],
    [
        sys.cell.plating.k_plating=>1e-10,
        sys.cell.plating.γ₀=>1e-7,
        sys.cell.plating.α_plating=>0.5788,  
        sys.cell.cracking_n.k_cr=>1e-23,
        sys.cell.cracking_n.m_cr=>3.0,
        sys.cell.cracking_n.b_cr=>1.305,
        sys.cell.lam_n.β_LAM=>2.4276e-7,
        sys.cell.lam_p.β_LAM=>1.68e-7,
        sys.cell.lam_n.m_LAM=>1.0,
        sys.cell.lam_p.m_LAM=>1.05
    ],
]

# OLD
# cyclic_results = [
#     [
#         sys.cell.plating.k_plating=>1e-10,
#         sys.cell.plating.γ₀=>1e-7,
#         sys.cell.plating.α_plating=>0.65,  
#         sys.cell.cracking_n.k_cr=>3.9e-20,
#         sys.cell.cracking_n.m_cr=>2.2,
#         sys.cell.cracking_n.b_cr=>1.12,
#         sys.cell.lam_n.β_LAM=>2.778e-7,
#         sys.cell.lam_p.β_LAM=>3.778e-7,
#         sys.cell.lam_n.m_LAM=>2.0,
#         sys.cell.lam_p.m_LAM=>1.5
#     ],
#     [
#         sys.cell.plating.k_plating=>1e-10,
#         sys.cell.plating.γ₀=>1e-7,
#         sys.cell.plating.α_plating=>0.65,  
#         sys.cell.cracking_n.k_cr=>3.9e-20,
#         sys.cell.cracking_n.m_cr=>2.2,
#         sys.cell.cracking_n.b_cr=>1.12,
#         sys.cell.lam_n.β_LAM=>2.778e-7,
#         sys.cell.lam_p.β_LAM=>3.778e-7,
#         sys.cell.lam_n.m_LAM=>2.0,
#         sys.cell.lam_p.m_LAM=>1.5
#     ],
#     [
#         sys.cell.plating.k_plating=>1e-10,
#         sys.cell.plating.γ₀=>1e-7,
#         sys.cell.plating.α_plating=>0.65,  
#         sys.cell.cracking_n.k_cr=>3.9e-20,
#         sys.cell.cracking_n.m_cr=>2.2,
#         sys.cell.cracking_n.b_cr=>1.12,
#         sys.cell.lam_n.β_LAM=>2.778e-7,
#         sys.cell.lam_p.β_LAM=>3.778e-7,
#         sys.cell.lam_n.m_LAM=>2.0,
#         sys.cell.lam_p.m_LAM=>1.5
#     ]
# ]

# Cyclic ageing (Kirkaldy) and calendar ageing (Kuzhiyil) are measured at different temperatures,
# entry j of both lists uses calendar_results[j] and cyclic_results[j]
temperatures = [10, 25, 40]
calendar_temperatures = [0, 25, 45]
calendar_socs = [0.3, 0.5, 0.8]
t_end_calendar = 365

# mkdir("output/unoptimized")
# for (i,sol) in enumerate(sols)
#     @save "output/unoptimized/Case_$(i).jld2" sol
# end

# plots = [
#     (
#         title="Calendar 0degC",
#         filename="cal_0.png",
#         datasets=[1,2,3],
#         labels=["30% SoC", "50% SoC", "80% SoC"]
#     ),
#     (
#         title="Calendar 25degC",
#         filename="cal_25.png",
#         datasets=[4,5,6],
#         labels=["30% SoC", "50% SoC", "80% SoC"]
#     ),    
#     (
#         title="Calendar 45degC",
#         filename="cal_45.png",
#         datasets=[7,8,9],
#         labels=["30% SoC", "50% SoC", "80% SoC"]
#     ),
#     (
#         title="Cyclic 0-30%",
#         filename="cyc_0-30.png",
#         datasets=[10,11,12],
#         labels=["10degC", "25degC", "40degC"]
#     ),
#     (
#         title="Cyclic 70-85%",
#         filename="cyc_70-85.png",
#         datasets=[13,14,15],
#         labels=["10degC", "25degC", "40degC"]
#     ),
#         (
#         title="Cyclic 85-100%",
#         filename="cyc_85-100.png",
#         datasets=[16,17,18],
#         labels=["10degC", "25degC", "40degC"]
#     ),
# ]

# ## Plot

# for plt in plots

#     f = Figure()

#     ax = Axis(f[1,1],
#         title=plt.title,
#         xlabel="Time [days]",
#         ylabel="Capacity [A.h]",
#     )

#     colors = get(ColorSchemes.matter, range(0,1, length=length(plt.datasets)))
    
#     for (i,p) in enumerate(plt.datasets)
#         GLMakie.lines!(ax, sols[p][sys.t]/24/3600, sols[p][sys.cell.C_cell], label=plt.labels[i], color=colors[i])
#         GLMakie.scatter!(ax, real_data[p].t, real_data[p].q/1000, color=colors[i])
#     end

#     axislegend(ax)
#     GLMakie.xlims!(0, 365)

#     save(joinpath(@__DIR__,"plots",plt.filename), f)
# end

datasets = load_datasets()
calendar_lam = load_calendar_lam()

get_q = getsym(sys, sys.cell.C_cell)
get_lam_p = getsym(sys, sys.cell.LAMₚ)
get_lam_n = getsym(sys, sys.cell.LAMₙ)
get_lli = getsym(sys, sys.cell.LLI)
get_t = getsym(sys, sys.t)
get_lam_n_cal = getsym(sys_cal, sys_cal.cell.LAMₙ)
get_t_cal = getsym(sys_cal, sys_cal.t)

CairoMakie.set_theme!(theme_latexfonts(), fontsize=24)

# The temperatures run after each other to limit the memory usage
for (j, T) in enumerate(temperatures)
    T_cal = calendar_temperatures[j]
    @info "Solving cyclic T=$(T), calendar T=$(T_cal)"

    parameters = [calendar_results[j];cyclic_results[j]]

    calendar_cases = [
        [sys_cal.Iin=>-4.89, sys_cal.Tin=>273.15+T_cal, sys_cal.thermal.T_core=>273.15+T_cal, sys_cal.thermal.T_surf=>273.15+T_cal, sys_cal.soc_max=>soc] for soc in calendar_socs
    ]

    cyclic_cases = [
        [sys.Iin=>-5, sys.Tin=>273.15+T, sys.thermal.T_core=>273.15+T, sys.thermal.T_surf=>273.15+T, sys.soc_min=>0.0, sys.soc_max=>0.3],
        [sys.Iin=>-5, sys.Tin=>273.15+T, sys.thermal.T_core=>273.15+T, sys.thermal.T_surf=>273.15+T, sys.soc_min=>0.7, sys.soc_max=>0.85],
        [sys.Iin=>-5, sys.Tin=>273.15+T, sys.thermal.T_core=>273.15+T, sys.thermal.T_surf=>273.15+T, sys.soc_min=>0.85, sys.soc_max=>1],
    ]

    calendar_sols = test_all_cases(sys_cal, calendar_cases, QNDF(); parameters=parameters, period=(0, 24*3600*t_end_calendar), maxiters=1e8)
    sols = test_all_cases(sys, cyclic_cases, QNDF(); parameters=parameters, period=(0, 24*3600*t_end), maxiters=1e8)

    calendar_data = datasets[3*(j-1) .+ (1:3)]
    calendar_lam_data = calendar_lam[3*(j-1) .+ (1:3)]
    real_data = datasets[9 + 3*(j-1) .+ (1:3)]

    ## Loss
    err = 0.0
    N_points = 0

    for i in eachindex(sols)
        if sols[i].retcode != SciMLBase.ReturnCode.Success
            err += Inf # Penalize failed simulations
            continue
        end
        lam_p = get_lam_p(sols[i])
        lam_n = get_lam_n(sols[i])
        lli = get_lli(sols[i])
        t_now = get_t(sols[i])

        for d in eachrow(real_data[i])
            if d.t > t_end
                continue
            end
            index = findfirst(x->x>=d.t*24*3600, t_now)
            err += (
                abs2.(lam_p[index] .- d.lam_p) + 
                abs2.(lam_n[index] .- d.lam_n) + 
                abs2.(lli[index] .- d.lli)
            )
            N_points += 1
        end
    end

    # Only the anode LAM is measured for the calendar cells
    err_calendar = 0.0
    N_points_calendar = 0

    for i in eachindex(calendar_sols)
        if calendar_sols[i].retcode != SciMLBase.ReturnCode.Success
            err_calendar += Inf # Penalize failed simulations
            continue
        end
        lam_n = get_lam_n_cal(calendar_sols[i])
        t_now = get_t_cal(calendar_sols[i])

        for d in eachrow(calendar_lam_data[i])
            if d.t > t_end_calendar
                continue
            end
            index = findfirst(x->x>=d.t*24*3600, t_now)
            err_calendar += abs2.(lam_n[index] .- d.lam_n)
            N_points_calendar += 1
        end
    end

    @info "T=$(T) cyclic loss: $(err/N_points)"
    @info "T=$(T_cal) calendar loss (LAMₙ): $(err_calendar/N_points_calendar)"

    ## Plot los
    colors = get(ColorSchemes.managua, range(0,1, length=3))

    fig = Figure(size=(400*4,400*2), title="Temperature $(T)ᵒC")
    q_init = 4.89

    # Calendar ageing in the first column
    ax = Axis(fig[1, 1], title="Calendar ($(T_cal)ᵒC)", xlabel="Time [days]", ylabel="Capacity loss [%]")
    ax2 = Axis(fig[2, 1], xlabel="Time [days]", ylabel="LAMₙ [-]")

    for i in eachindex(calendar_sols)
        sol = calendar_sols[i]
        @info sol.retcode
        q = sol[sys_cal.cell.C_cell]
        lines!(ax, sol[sys_cal.t]/3600/24, (1 .- q./q[1])*100, label="$(round(Int, calendar_socs[i]*100))% SoC", color=colors[i])
        scatter!(ax, calendar_data[i].t, (1 .- calendar_data[i].q/calendar_data[i].q[1])*100, color=colors[i])

        lines!(ax2, sol[sys_cal.t]/3600/24, sol[sys_cal.cell.LAMₙ], color=colors[i])
        errorbars!(ax2, calendar_lam_data[i].t, calendar_lam_data[i].lam_n, calendar_lam_data[i].lam_n_std, color=colors[i], whiskerwidth=8)
        scatter!(ax2, calendar_lam_data[i].t, calendar_lam_data[i].lam_n, color=colors[i])
    end
    xlims!(ax, (0, t_end_calendar))
    ylims!(ax, (0,15))
    xlims!(ax2, (0, t_end_calendar))
    # ylims!(ax2, (0,0.2))
    axislegend(ax, position=:lt)

    for i in [1, 2, 3]
        sol = sols[i]
        @info sol.retcode
        ax = Axis(fig[1, i+1], title="Experiment $(i)", xlabel="Time [days]", ylabel="Capacity loss [%]")
        band!(ax, sol[sys.t]/3600/24, zeros(length(sol[sys.t])), sol[sys.cell.sei.Q_loss]./q_init*100, label="SEI")
        band!(ax, sol[sys.t]/3600/24, (sol[sys.cell.sei.Q_loss])./q_init*100, (sol[sys.cell.sei.Q_loss].+sol[sys.cell.plating.Q_dead])./q_init*100, label="Plating")
        band!(ax, sol[sys.t]/3600/24, (sol[sys.cell.sei.Q_loss].+sol[sys.cell.plating.Q_dead])./q_init*100, (sol[sys.cell.sei.Q_loss]+sol[sys.cell.plating.Q_dead].+sol[sys.cell.cracking_n.Q_sei])./q_init*100, label="Cracking")
        band!(ax, sol[sys.t]/3600/24, (sol[sys.cell.sei.Q_loss]+sol[sys.cell.plating.Q_dead].+sol[sys.cell.cracking_n.Q_sei])./q_init*100, (sol[sys.cell.sei.Q_loss]+sol[sys.cell.plating.Q_dead].+sol[sys.cell.cracking_n.Q_sei].+sol[sys.cell.lam_p.Q_loss])./q_init*100, label="LAM+")
        band!(ax, sol[sys.t]/3600/24, (sol[sys.cell.sei.Q_loss]+sol[sys.cell.plating.Q_dead].+sol[sys.cell.cracking_n.Q_sei].+sol[sys.cell.lam_p.Q_loss])./q_init*100, (sol[sys.cell.sei.Q_loss]+sol[sys.cell.plating.Q_dead].+sol[sys.cell.cracking_n.Q_sei].+sol[sys.cell.lam_p.Q_loss].+sol[sys.cell.lam_n.Q_loss])./q_init*100, label="LAM-")
        # lines!(ax, df.t/3600/24, (df.q_loss)/q_init*100, label="Total")
        scatter!(ax, real_data[i].t, (1 .- real_data[i].q/real_data[i].q[1])*100)
        xlims!(ax, (0, t_end))
        # ylims!(ax, (0,15))
        
        ax2 = Axis(fig[2,i+1], xlabel="Time [days]", ylabel="Capacity [A.h]")
        lines!(ax2, sol[sys.t]/3600/24, sol[sys.cell.LAMₚ], label="LAMₚ", color=colors[1])
        lines!(ax2, sol[sys.t]/3600/24, sol[sys.cell.LAMₙ], label="LAMₙ", color=colors[2])
        lines!(ax2, sol[sys.t]/3600/24, sol[sys.cell.LLI], label="LLI", color=colors[3])
        scatter!(ax2, real_data[i].t, real_data[i].lam_p, color=colors[1])
        scatter!(ax2, real_data[i].t, real_data[i].lam_n, color=colors[2])
        scatter!(ax2, real_data[i].t, real_data[i].lli, color=colors[3])
        xlims!(ax2, (0, t_end))
        # ylims!(ax2, (0,0.2) )
        if i == 3
            axislegend(ax, position=:lt)
            axislegend(ax2, position=:lt)
        end
    end

    save(joinpath(@__DIR__, "plots/cyclic/results_temp_$(T)_combined.pdf"),fig)
end
