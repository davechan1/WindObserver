# =============================================================================
# simulation.jl
#
# Ties everything together and runs the closed-loop simulation:
#   * propagate the TRUE aircraft state with RK4 (dynamics.jl),
#   * apply the stabilising + multisine controller (controller.jl),
#   * run the symmetry-preserving reduced-order wind observer (observer.jl),
#     whose Riccati matrix P(t) is co-integrated for the LTV gain L(t).
#
# This reproduces the "ideal case" of Section IV.A: constant uniform wind,
# control-affine aerodynamics (Assumptions 1 & 2 satisfied), perfect
# measurements (Assumption 3).  The wind estimate should converge
# exponentially to the true wind.
#
# `run_simulation(...)` returns a NamedTuple of time histories ready to plot.
# =============================================================================

using LinearAlgebra
include("utils.jl")
include("quadrotor_model.jl")
include("dynamics.jl")
include("controller.jl")
include("observer.jl")

"""
    run_simulation(; kwargs...) -> results NamedTuple

Keyword arguments:
    tf        final time [s]                         (default 20.0)
    dt        integration step [s]                   (default 1e-3)
    wind      true uniform wind in NED [m/s]          (default [10,-10,0])
    p         QuadParams                              (default QuadParams())
    x̂0        initial estimate (v̂r, ŵ) 6-vector       (default zeros)
    P0        initial Riccati matrix                  (default 10*I)
    seed      multisine seed                          (default 1)

Returned fields (all `Vector`/`Matrix` over time):
    t, vr_true, w_true, vr_hat, w_hat, ω, v_body, uc
"""
function run_simulation(; tf::Float64 = 20.0,
                          dt::Float64 = 1e-3,
                          wind::Vector{Float64} = [10.0, -10.0, 0.0],
                          p::QuadParams = QuadParams(),
                          x̂0::Vector{Float64} = zeros(6),
                          P0 = nothing,
                          seed::Int = 1)

    aero = force_moment_decomposition(p)
    ms   = MultiSine(; seed = seed)
    Q, Rmat = default_QR()

    # ----- initial TRUE state ---------------------------------------------
    q0  = zeros(3)
    R0  = Matrix{Float64}(I, 3, 3)
    ω0  = zeros(3)
    vr0 = -R0' * wind            # start at rest in inertial frame -> vr = -Rᵀw
    x   = pack_state(q0, R0, ω0, vr0, wind)

    # ----- initial observer state -----------------------------------------
    x̂ = copy(x̂0)
    P = P0 === nothing ? Matrix{Float64}(10.0 * I, 6, 6) : copy(P0)

    # ----- storage --------------------------------------------------------
    nsteps = round(Int, tf / dt)
    t_hist     = zeros(nsteps + 1)
    vr_true    = zeros(3, nsteps + 1)
    w_true     = zeros(3, nsteps + 1)
    vr_hat     = zeros(3, nsteps + 1)
    w_hat      = zeros(3, nsteps + 1)
    ω_hist     = zeros(3, nsteps + 1)
    vbody_hist = zeros(3, nsteps + 1)
    uc_hist    = zeros(4, nsteps + 1)

    function record!(k, t, x, x̂, uc)
        _, R, ω, vr, w  = unpack_state(x)
        t_hist[k]        = t
        vr_true[:, k]   .= vr
        w_true[:, k]    .= w
        vr_hat[:, k]    .= x̂[1:3]
        w_hat[:, k]     .= x̂[4:6]
        ω_hist[:, k]    .= ω
        vbody_hist[:, k].= vr .+ R' * w        # body velocity v = vr + Rᵀw
        uc_hist[:, k]   .= uc
    end

    t = 0.0
    uc = controller(t, x, p, ms)
    record!(1, t, x, x̂, uc)

    for k in 1:nsteps
        uc = controller(t, x, p, ms)

        # --- measured derivative for the observer innovation (perfect meas) -
        ẋ = true_dynamics(x, uc, p, aero)
        q̇, Ṙ, ω̇, _, _ = unpack_state(ẋ)
        _, R, ω, _, _  = unpack_state(x)
        y  = (x[1:3], R, ω)
        ẏ  = (q̇, Ṙ, ω̇)

        # --- advance the observer (RK4 on the joint (x̂, P)) ----------------
        obs_rhs(_t, s) = begin
            x̂s = s[1:6]
            Ps = reshape(s[7:42], 6, 6)
            dx̂, dP = observer_rhs(x̂s, Ps, y, ẏ, uc, p, aero, Q, Rmat)
            vcat(dx̂, vec(dP))
        end
        s  = vcat(x̂, vec(P))
        s  = rk4_step(obs_rhs, t, s, dt)
        x̂  = s[1:6]
        P  = reshape(s[7:42], 6, 6)
        P  = 0.5 .* (P .+ P')          # keep P symmetric

        # --- advance the TRUE state ---------------------------------------
        x = rk4_step((tt, xx) -> true_dynamics(xx, uc, p, aero), t, x, dt)
        # re-orthonormalise the attitude block
        q, R, ω, vr, w = unpack_state(x)
        x = pack_state(q, project_SO3(R), ω, vr, w)

        t += dt
        record!(k + 1, t, x, x̂, uc)
    end

    return (t = t_hist,
            vr_true = vr_true, w_true = w_true,
            vr_hat = vr_hat,   w_hat = w_hat,
            ω = ω_hist, v_body = vbody_hist, uc = uc_hist)
end
