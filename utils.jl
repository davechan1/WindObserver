# =============================================================================
# utils.jl
#
# Small math helpers used throughout the wind-observer simulation:
#   * SO(3) skew/unskew operators  S(.)  and  S^{-1}(.)
#   * matrix exponential of a skew (for re-orthonormalisation / noise)
#   * projection of a 3x3 matrix back onto SO(3)
#   * a classic fixed-step RK4 integrator
#   * extraction of a small-angle "attitude error vector" from a rotation
#
# These correspond to the notation in Hopwood & Woolsey (AIAA SciTech 2025),
# "Nonlinear Wind Estimation using a Symmetry-Preserving Reduced-Order Observer".
# =============================================================================

using LinearAlgebra

"""
    S(a) -> 3x3

Skew-symmetric cross-product-equivalent matrix such that `S(a)*b == a × b`.
This is the operator written `S(·)` in the paper (Eq. 1b).
"""
function S(a::AbstractVector)
    return [   0.0   -a[3]   a[2];
              a[3]    0.0   -a[1];
             -a[2]   a[1]    0.0 ]
end

"""
    Sinv(M) -> 3-vector

Inverse of `S`: returns the vector whose cross-product matrix is `M`
(`S^{-1}(S(a)) = a`).  Uses the skew part so it is robust to small numerical
asymmetry.
"""
function Sinv(M::AbstractMatrix)
    return 0.5 .* [ M[3,2] - M[2,3],
                    M[1,3] - M[3,1],
                    M[2,1] - M[1,2] ]
end

"""
    expSO3(phi) -> 3x3 rotation

Matrix exponential `exp(S(phi))` mapping a rotation vector `phi` to SO(3)
via Rodrigues' formula.  Used for attitude integration / noise injection.
"""
function expSO3(phi::AbstractVector)
    θ = norm(phi)
    if θ < 1e-12
        return Matrix{Float64}(I, 3, 3) + S(phi)
    end
    k = phi ./ θ
    K = S(k)
    return Matrix{Float64}(I, 3, 3) + sin(θ) .* K + (1 - cos(θ)) .* (K * K)
end

"""
    project_SO3(R) -> 3x3 rotation

Project an approximately-orthonormal matrix back onto SO(3) using the polar
decomposition (closest rotation in Frobenius norm).  Called after each RK4
step to keep the attitude matrix a valid rotation.
"""
function project_SO3(R::AbstractMatrix)
    U, _, V = svd(R)
    Rp = U * V'
    if det(Rp) < 0          # guard against reflection
        U[:, end] .*= -1
        Rp = U * V'
    end
    return Rp
end

"""
    attitude_error(R) -> 3-vector

Small-angle attitude error of `R` relative to the identity (level, b1-north)
attitude: `0.5 * S^{-1}(R - Rᵀ)`.  Used by the stabilising controller.
"""
attitude_error(R::AbstractMatrix) = Sinv(R - R')

"""
    rk4_step(f, t, x, dt) -> x_next

One step of the classic 4th-order Runge–Kutta method for `ẋ = f(t, x)`.
"""
function rk4_step(f, t, x, dt)
    k1 = f(t,            x)
    k2 = f(t + dt/2,     x .+ (dt/2) .* k1)
    k3 = f(t + dt/2,     x .+ (dt/2) .* k2)
    k4 = f(t + dt,       x .+ dt     .* k3)
    return x .+ (dt/6) .* (k1 .+ 2k2 .+ 2k3 .+ k4)
end
