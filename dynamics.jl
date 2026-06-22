# =============================================================================
# dynamics.jl
#
# True aircraft equations of motion in steady, uniform wind -- Eq. (9) of
# Hopwood & Woolsey (2025):
#
#   q̇   = R_IB vr + w                                   (9a)
#   Ṙ_IB = R_IB S(ω)                                     (9b)
#   ω̇   = I⁻¹ (Iω × ω + M0 + Mv vr + Mω ω)              (9c)
#   v̇r  = vr × ω + R_IBᵀ g + (1/m)(F0 + Fv vr + Fω ω)   (9d)
#   ẇ   = 0                                              (9e)
#
# The full true state is packed as a flat vector:
#
#   [ q(3) ; vec(R_IB)(9) ; ω(3) ; vr(3) ; w(3) ]   -> length 21
#
# We provide pack/unpack helpers and the right-hand-side `true_dynamics`.
# =============================================================================

using LinearAlgebra
include("utils.jl")

"Pack the true state into a flat 21-vector."
function pack_state(q, R, ω, vr, w)
    return vcat(q, vec(R), ω, vr, w)
end

"Unpack a flat 21-vector into (q, R, ω, vr, w)."
function unpack_state(x)
    q  = x[1:3]
    R  = reshape(x[4:12], 3, 3)
    ω  = x[13:15]
    vr = x[16:18]
    w  = x[19:21]
    return q, R, ω, vr, w
end

"""
    true_dynamics(x, uc, p, aero) -> ẋ

Right-hand side of Eq. (9).  Arguments:
    x    : packed true state (21-vector)
    uc   : control input (Ft, τx, τy, τz)
    p    : QuadParams
    aero : tuple (F0fun, Fv, Fω, M0fun, Mv, Mω) from force_moment_decomposition
"""
function true_dynamics(x, uc, p::QuadParams, aero)
    F0fun, Fv, Fω, M0fun, Mv, Mω = aero
    q, R, ω, vr, w = unpack_state(x)

    F0 = F0fun(uc)
    M0 = M0fun(uc)
    F  = F0 .+ Fv * vr .+ Fω * ω
    M  = M0 .+ Mv * vr .+ Mω * ω

    q̇  = R * vr .+ w                                   # (9a)
    Ṙ  = R * S(ω)                                       # (9b)
    ω̇  = p.I \ (cross(p.I * ω, ω) .+ M)                # (9c)
    v̇r = cross(vr, ω) .+ R' * p.g .+ (1/p.m) .* F      # (9d)
    ẇ  = zeros(3)                                       # (9e)

    return pack_state(q̇, Ṙ, ω̇, v̇r, ẇ)
end
