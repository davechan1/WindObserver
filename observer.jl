# =============================================================================
# observer.jl
#
# Symmetry-preserving, reduced-order wind observer (inertial transformation
# group, Eqs. 14.I) from Hopwood & Woolsey (2025).
#
# ---------------------------------------------------------------------------
# State estimated:   x̂ = (v̂r, ŵ)  ∈ R^6   (air-relative velocity + wind)
# Measured:          y = (q, R_IB, ω)
# ---------------------------------------------------------------------------
#
# Implementation strategy (mathematically equivalent to Def. 1 / Thm. 1):
# Instead of integrating the pre-observer state z and the L̇-laden α of
# Eq. (28), we propagate x̂ directly using the equivalent "innovation" form
# obtained by substituting Eq. (27) into ẋ̂ = α(x̂-β,y,u) + Tβ·h :
#
#       ẋ̂ = f(x̂, y, u) + Tβ(y) · ( ẏ_meas − h(x̂, y, u) )            (★)
#
# This removes any need for L̇ (the paper notes L̇ does not enter the error
# dynamics).  For the inertial group, β(y) (Eq. 26.I) depends on y only
# through q and ω, and the measurement map h is independent of x in its
# R-component, so the tangent map Tβ acts only on the (q̇, ω̇) innovations:
#
#   innovation_q = ẏ_q − (R v̂r + ŵ)
#   innovation_ω = ẏ_ω − I⁻¹(Iω×ω + M0 + Mv v̂r + Mω ω)
#
#   Tβ · innov = [ Lqvr Rᵀ ; R Lqw Rᵀ ] innov_q
#              + [ Lωvr    ; R Lωw    ] innov_ω
#
# The time-varying gain L(t) = [Lqvr Lωvr; Lqw Lωw] (Eq. 25 partition) is
# obtained from the linear-time-varying (LTV) Kalman–Bucy design of
# Eqs. (34)–(38): propagate the differential Riccati equation for P(t) using
# A(t), C(t) of Eq. (35.I) and set L(t) = P(t) C(t)ᵀ R⁻¹.
# =============================================================================

using LinearAlgebra
include("utils.jl")
include("dynamics.jl")

# ---------------------------------------------------------------------------
# LTV system matrices for the invariant error dynamics (inertial group, 35.I)
# ---------------------------------------------------------------------------
"""
    build_AC(R, ω, p, aero) -> (A, C)

Assemble the 6×6 LTV matrices `A(t)` and `C(t)` of Eq. (35.I):

    A = [ -S(ω) + Fv/m    0    ;     0   -S(ω) ]
    C = [      I          I    ;  I⁻¹ Mv   0   ]
"""
function build_AC(R, ω, p::QuadParams, aero)
    _, Fv, _, _, Mv, _ = aero
    I3 = Matrix{Float64}(I, 3, 3)
    Z3 = zeros(3, 3)

    A11 = -S(ω) .+ Fv ./ p.m
    A = [A11  Z3;
         Z3  -S(ω)]

    IinvMv = p.I \ Mv
    C = [I3      I3;
         IinvMv  Z3]
    return A, C
end

# ---------------------------------------------------------------------------
# Differential Riccati equation (Eq. 37)
# ---------------------------------------------------------------------------
"""
    riccati_rhs(P, A, C, Q, Rmat) -> Ṗ

Right-hand side of the differential Riccati equation (Eq. 37):

    Ṗ = A P + P Aᵀ − P Cᵀ R⁻¹ C P + Q
"""
function riccati_rhs(P, A, C, Q, Rmat)
    return A * P .+ P * A' .- P * C' * (Rmat \ (C * P)) .+ Q
end

"Observer (Kalman) gain L(t) = P Cᵀ R⁻¹  (Eq. 38)."
gain(P, C, Rmat) = P * C' / Rmat

# ---------------------------------------------------------------------------
# Default tuning weights
# ---------------------------------------------------------------------------
"Reasonable diagonal Q (process) and R (measurement) weights for the surrogate model."
function default_QR()
    Q = Diagonal([5.0, 5.0, 5.0, 5.0, 5.0, 5.0]) |> Matrix
    Rmat = Diagonal([1.0, 1.0, 1.0, 0.5, 0.5, 0.5]) |> Matrix
    return Q, Rmat
end

# ---------------------------------------------------------------------------
# Observer right-hand side  (Eq. ★)
# ---------------------------------------------------------------------------
"""
    observer_rhs(x̂, P, y, ẏ, uc, p, aero, Q, Rmat) -> (ẋ̂, Ṗ)

Compute the time derivatives of the estimate `x̂ = (v̂r, ŵ)` and the Riccati
matrix `P`, given the measured state `y = (q, R, ω)`, the *measured* state
derivative `ẏ = (q̇, Ṙ, ω̇)` (used to form the innovation), the control `uc`,
parameters `p`, the affine aero tuple `aero`, and tuning `Q`, `Rmat`.
"""
function observer_rhs(x̂, P, y, ẏ, uc, p::QuadParams, aero, Q, Rmat)
    F0fun, Fv, Fω, M0fun, Mv, Mω = aero
    q, R, ω      = y
    q̇_meas, _, ω̇_meas = ẏ

    v̂r = x̂[1:3]
    ŵ  = x̂[4:6]

    # --- gain from the LTV Riccati design ----------------------------------
    A, C = build_AC(R, ω, p, aero)
    L    = gain(P, C, Rmat)
    Lqvr = L[1:3, 1:3];  Lωvr = L[1:3, 4:6]
    Lqw  = L[4:6, 1:3];  Lωw  = L[4:6, 4:6]

    # --- model prediction f(x̂, y, u)  (the (vr,w) components of Eq. 9) -----
    F0 = F0fun(uc)
    M0 = M0fun(uc)
    f_vr = cross(v̂r, ω) .+ R' * p.g .+ (1/p.m) .* (F0 .+ Fv * v̂r .+ Fω * ω)
    f_w  = zeros(3)

    # --- innovations:  measured ẏ  −  predicted ẏ(x̂) ----------------------
    innov_q = q̇_meas .- (R * v̂r .+ ŵ)                                   # q̇  (9a)
    innov_ω = ω̇_meas .- (p.I \ (cross(p.I * ω, ω) .+ M0 .+ Mv * v̂r .+ Mω * ω))  # ω̇ (9c)

    # --- Tβ(y) · innovation  (inertial group, derivative of Eq. 26.I) ------
    corr_vr = Lqvr * (R' * innov_q) .+ Lωvr * innov_ω
    corr_w  = R * (Lqw * (R' * innov_q)) .+ R * (Lωw * innov_ω)

    ẋ̂ = vcat(f_vr .+ corr_vr, f_w .+ corr_w)
    Ṗ = riccati_rhs(P, A, C, Q, Rmat)
    return ẋ̂, Ṗ
end
