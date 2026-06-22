# =============================================================================
# controller.jl
#
# A simple stabilising controller plus a large-amplitude multisine excitation.
#
# The paper (Section IV.A) injects a multisine (0.01–1 Hz) on top of a feedback
# control signal "to effectively explore the state space" and showcase the
# observer's global / nonlinear convergence.  We reproduce that idea:
#
#   * the feedback part keeps the quadrotor roughly upright and near hover,
#   * the multisine part stirs the attitude / velocity so the trajectory is
#     persistently exciting (and the observability Gramian stays away from 0).
#
# Control output is the virtual-actuator vector  uc = (Ft, τx, τy, τz).
# =============================================================================

using LinearAlgebra
include("utils.jl")

"""Multisine torque excitation: a sum of sinusoids at log-spaced frequencies."""
struct MultiSine
    freqs::Vector{Float64}   # [Hz]
    phases::Matrix{Float64}  # 3 x N phase offsets (one row per body axis)
    amp::Float64             # torque amplitude scale [N m]
end

"Construct a default multisine with `N` tones between 0.05 and 1.0 Hz."
function MultiSine(; N::Int = 8, amp::Float64 = 0.012, seed::Int = 1)
    freqs = exp10.(range(log10(0.05), log10(1.0); length = N))
    # deterministic but "random-looking" phases
    phases = [2π * mod(sin(1000 * (i + 3j + seed)), 1.0) for i in 1:3, j in 1:N]
    return MultiSine(freqs, phases, amp)
end

"Evaluate the multisine torque vector at time `t`."
function (ms::MultiSine)(t::Real)
    τ = zeros(3)
    for ax in 1:3, j in eachindex(ms.freqs)
        τ[ax] += sin(2π * ms.freqs[j] * t + ms.phases[ax, j])
    end
    return ms.amp .* τ
end

"""
    controller(t, x, p, ms) -> uc

Hover-stabilising PD attitude controller + multisine excitation.
    * thrust counteracts gravity (Ft ≈ m g),
    * torques regulate attitude error and body rates to zero,
    * the multisine is added to the torque channels.
"""
function controller(t, x, p::QuadParams, ms::MultiSine)
    _, R, ω, vr, w = unpack_state(x)

    # inertial velocity in NED:  q̇ = R vr + w
    v_ned = R * vr .+ w

    # collective thrust: gravity feed-forward + vertical-speed damping so the
    # vehicle holds altitude instead of drifting away (NED: down is +z).
    # A small thrust dither excites the vertical air-relative dynamics so that
    # the Down component of wind becomes observable too.
    thrust_dither   = 0.5 * p.m * sin(2π * 0.3 * t)
    Ft              = p.m * norm(p.g) + 2.0 * p.m * v_ned[3] + thrust_dither

    # PD attitude stabilisation toward identity (level) attitude
    e_att   = attitude_error(R)
    Kp      = 0.8
    Kd      = 0.2
    τ       = -Kp .* e_att .- Kd .* ω

    # add the persistently-exciting multisine
    τ       = τ .+ ms(t)

    return [Ft, τ[1], τ[2], τ[3]]
end
