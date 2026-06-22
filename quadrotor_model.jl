# =============================================================================
# quadrotor_model.jl
#
# A small multirotor aircraft model used to drive the wind observer.
#
# The paper (Hopwood & Woolsey, AIAA SciTech 2025) uses the full nonlinear
# multirotor aero model of Eq. (39).  That model has ~20 aerodynamic
# coefficients that live in a separate reference [31].  Here we use a
# physically-motivated, *control-affine* surrogate that exactly satisfies
# Assumption 2 of the paper:
#
#       F = F0 + Fv * vr + Fω * ω          (Eq. 6)
#       M = M0 + Mv * vr + Mω * ω          (Eq. 7)
#
# The structurally important pieces for the observer are:
#   * Fv  : rotor "H-force" drag, linear in air-relative velocity.  This is
#           what makes the air-relative velocity observable from the dynamics.
#   * Mv  : moment generated because the rotor disc sits a height `h` above the
#           CG, so the H-forces produce a body moment linear in vr.  This
#           coupling renders the LTV pair (A(t),C(t)) observable (Thm. 3).
#
# All matrices Fv, Fω, Mv, Mω are constant here, so the model is genuinely
# affine and the observer's assumptions hold *exactly* (the "ideal case" of
# Section IV.A).  Control only enters through F0 and M0.
# =============================================================================

using LinearAlgebra

"""Physical / aerodynamic parameters of the quadrotor."""
Base.@kwdef struct QuadParams
    m::Float64          = 1.0                                       # mass [kg]
    I::Matrix{Float64}  = Diagonal([0.011, 0.011, 0.021]) |> Matrix # inertia [kg m^2]
    g::Vector{Float64}  = [0.0, 0.0, 9.81]                          # gravity in NED inertial frame [m/s^2]

    # --- control-affine aerodynamic coefficients -----------------------------
    kx::Float64  = 0.30      # lateral rotor-drag coefficient (H-force ∝ u_r, v_r)
    kz::Float64  = 0.30      # vertical rotor-drag coefficient (∝ w_r)
    h::Float64   = 0.05      # rotor-disc height above CG [m]  -> couples vr into M
    dω::Float64  = 0.02      # aerodynamic rotational damping
end

"""
    force_moment_decomposition(p) -> (F0fun, Fv, Fω, M0fun, Mv, Mω)

Return the constant affine aero matrices and two closures `F0fun(u_ctrl)`,
`M0fun(u_ctrl)` that map the control input to the offset force / moment.

`u_ctrl = (Ft, τx, τy, τz)` :
    Ft : collective thrust magnitude [N]   (acts along -b3, i.e. up)
    τ  : body-axis control torques [N m]
This is the standard quadrotor "virtual actuator" abstraction (Eq. 40/41 of
the paper collapse the four motor speeds into thrust + 3 torques).
"""
function force_moment_decomposition(p::QuadParams)
    # Drag: H-force opposes lateral air-relative motion, plus vertical drag.
    Fv = -[ p.kx 0.0   0.0;
            0.0  p.kx  0.0;
            0.0  0.0   p.kz ]

    Fω = zeros(3, 3)                      # negligible direct force-rate coupling

    # Moment from H-force acting at height h above the CG:  M += r × F,
    # with r = [0,0,-h] (disc above CG).  r × (Fv vr) gives the coupling below.
    #   r × f = [-h*f_y? ...]  -> produces roll/pitch from v_r, u_r.
    Mv = [ 0.0        p.h*p.kx  0.0;
          -p.h*p.kx   0.0       0.0;
           0.0        0.0       0.0 ]

    Mω = -p.dω .* Matrix{Float64}(I, 3, 3)   # rotational damping

    F0fun(uc) = [0.0, 0.0, -uc[1]]           # thrust up (-b3) ; uc[1] = Ft
    M0fun(uc) = [uc[2], uc[3], uc[4]]        # control torques

    return F0fun, Fv, Fω, M0fun, Mv, Mω
end
