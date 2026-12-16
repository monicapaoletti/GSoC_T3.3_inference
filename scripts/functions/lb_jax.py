"""
Larter-Breakspear (LB) whole-brain model in JAX, ported to be bit-comparable with the
EBRAINS/TVB CUDA kernel (van der Vlag, FZJ/EBRAINS-Health) rather than with the published
Breakspear/Larter equations. Confirmed against TVB's own source
(tvb_library/tvb/simulator/models/larter_breakspear.py), and cross-checked directly
against `lb_sbi_ref/tvbSBI/tvbgpu/models/larter_breakspear2.c` plus van der Vlag's own
written answers (2026-12-03) about exactly what generated the `sbi_alpha_time_v3.pt`
checkpoint this port targets:

  dV/dt matches TVB exactly.
  dZ/dt matches TVB exactly.
  dW/dt does NOT: TVB uses `phi*(m_K-W)/tau_K`; the kernel version that actually produced
      the SBI training data used `aei*(m_K-W)/tau_K` instead, reading `phi` in as a
      parameter without using it. Confirmed by van der Vlag as a genuine bug ("nice bug
      catch!"), since fixed in his own working copy of the kernel going forward -- but
      the checkpoint we run inference against was trained on the buggy version, so it is
      REPLICATED here (`f_lb` below), not fixed. `phi` is still a field on `ParLB` for
      the record, and a corrected `phi`-based variant is a one-line change in `f_lb` if
      ever comparing against a *future* re-trained checkpoint instead.

  Long-range coupling uses QV(V_j) (TVB's documented/recommended sigmoid "HBT"
      coupling), NOT raw V_j. This reverses what this module said until 2026-12-16: van
      der Vlag's 2026-12-03 verbal answer said raw V_j was used for this checkpoint,
      with HBT coupling reintroduced only as a FUTURE change. The pinned, checksummed
      reference bundle `lb-portable-20261205-v1` (job 66183909, two days later) shows
      he had already made that change -- its kernel source applies QV() to the coupling
      term unconditionally, with no raw-V code path at all. Being newer and
      hash-verified, it supersedes the earlier verbal answer. `_coupling` below uses
      QV(V) accordingly; see `lb_reference_compare.py`, which reproduces this exact
      kernel's own archived output and is what caught the discrepancy.

  SC weights are column-normalized before use: `weights[i,j] / (sum_i weights[i,j] +
      1e-12)`, confirmed from `model_driver_LarterBreakspear.py:84`. Applied in
      `ParLB.create` below.

  The OU noise step on V used Euler-Maruyama until compared against the pinned
  `lb-portable-20261205-v1` reference bundle (2026-12-16): the kernel's own update is
  the EXACT OU integrator (`decay=exp(-dt/tau_eta)`, `eta_next = decay*eta +
  sigma*sqrt(1-decay**2)*normal`), not its first-order Euler approximation. At this
  model's actual dt/tau_eta ratio the two are not close (see `lb_step` below). Fixed
  here; this was not caught by the earlier coupling/dW verification, which never
  exercised the noisy case against a pinned ground-truth trace.

  The 7 per-run/inferable parameters (`params_pwi(0..6)` in the kernel) and their actual
  SBI prior bounds (`SBI_metrics_driver.py`'s `prior_ranges`, confirmed 2026-12-03):
      G / global_coupling   in [0.2, 1.2]
      nsig                  parameterized as log10(nsig) in [-6.0, -3.0] (i.e. nsig in
                             [1e-6, 1e-3] -- NOT linear; any inference script sampling
                             this prior must sample log10_weight_noise and exponentiate,
                             not sample `nsig` directly)
      rNMDA                 in [0.25, 0.55]
      speed (global_speed)  in [1.0, 20.0]
      tau_K                 in [1.0, 1.3]
      phi                   in [0.5, 0.9]
      d_V                   in [0.2, 2.5]
  The three placeholder point-defaults below (tau_K=1.0, phi=0.7, d_V=0.65) all fall
  inside these ranges and are kept as defaults, no longer flagged UNVERIFIED.

  The connectome is the 68-region "Berlin" (QL_20120814) connectome, not this repo's own
  n=10/n=88 SC -- `lb_sbi_ref/tvbSBI/tvbgpu/data/connectivity_zerlaut_68_newcentres.zip`
  (weights.txt, tract_lengths.txt). Required to match the checkpoint's conditioning.

  The observation model the SBI pipeline actually trains against is EEG, not BOLD: raw
  simulated V (TVB's single "exposure" here, `-x/--exposures` default 1) is broadcast
  from 68 regions to ~15k cortical vertices via `QL_20120814_RegionMapping.txt`, then
  projected to 61 EEG channels via the gain/lead-field matrix in
  `QL_20120814_ProjectionMatrix.mat` (`SBI_metrics_driver.py:projection`), before the
  207-ish-dim dfa/lya/fc/pli/aecc/alpha feature pipeline
  (`tvbgpu/analysis/sbi_features.py`) runs on the EEG traces. `do_bold_step`/`ParBold`
  below is NOT part of matching that checkpoint -- it stays available (unrelated code
  using this module may still want BOLD) but the SBI-replication path should call
  `integrate_lb(..., record_bold=False)` and project `result["V_d"]` directly; the
  region-to-channel projection itself is new plumbing, kept out of this file since it is
  specific to the SBI-replication scripts, not to the LB dynamics.

  Seeding: CUDA (`clock64()`-seeded curand) and JAX use different RNGs, so there is no
  way to match seeds across the two implementations directly. Per van der Vlag, the only
  route to a bit-level cross-check is a pregenerated shared noise array fed to both --
  not implemented here, since it is a validation nicety rather than something the
  inference scripts need.

BOLD reuses `do_bold_step`/`ParBold` from mpr_jax.py as-is -- that function only needs a
per-node driving scalar each step, so nothing about it is MPR-specific. Scope of this
first pass, by design: the core V/W/Z/eta SDE + delayed network coupling, driving the
existing Balloon-Windkessel step. No block-chunking, no remat, no fast_bold-style nested
scan, no inference wiring (mirroring mpr_jax_numpyro.py) -- those are future work, not
needed to validate the dynamics themselves.
"""
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from mpr_jax import do_bold_step, ParBold

_STATELIM = 20.0


def _sigmoid(x, T, d):
    arg = jnp.clip((x - T) / d, -20.0, 20.0)
    return 0.5 * (1.0 + jnp.tanh(arg))


def f_lb(V, W, Z, c0, P):
    """
    Larter-Breakspear right-hand side. `c0` is the (already delay- and
    global-coupling-scaled) long-range input for this step -- see `_coupling` below.
    `lc_0` (local/diffusive coupling) is fixed at 0 here, matching the reference kernel,
    where it is hardcoded `0.0f` and never actually driven by anything.
    """
    m_Ca = _sigmoid(V, P.TCa, P.d_Ca)
    m_Na = _sigmoid(V, P.TNa, P.d_Na)
    m_K = _sigmoid(V, P.TK, P.d_K)
    QV = P.QV_max * _sigmoid(V, P.VT, P.d_V)
    QZ = P.QZ_max * _sigmoid(Z, P.ZT, P.d_Z)

    dV = P.t_scale * (
        - (P.gCa + (1.0 - P.C) * P.rNMDA * P.aee * QV + P.C * P.rNMDA * P.aee * c0) * m_Ca * (V - P.VCa)
        - P.gK * W * (V - P.VK)
        - P.gL * (V - P.VL)
        - (P.gNa * m_Na + (1.0 - P.C) * P.aee * QV + P.C * P.aee * c0) * (V - P.VNa)
        - P.aie * Z * QZ
        + P.ane * P.Iext
    )
    # NOT phi -- see module docstring. Replicates the kernel, not the paper.
    dW = P.t_scale * (P.aei * (m_K - W)) / P.tau_K
    dZ = P.t_scale * P.b * (P.ani * P.Iext + P.aei * V * QV)
    return dV, dW, dZ


def _coupling(V_hist, t_idx, P):
    """
    Delayed long-range coupling, c0_i = G * sum_j weights[i,j] * QV(V_j(t - delay_ij)).

    Was raw V_j (no sigmoid) until the pinned `lb-portable-20261205-v1` reference
    bundle's kernel source (job 66183909, checksummed, read directly) turned out to
    apply QV() unconditionally in its coupling loop -- contradicting the 2026-12-03
    verbal answer this module was originally built from. That answer described a
    FUTURE change ("I will reintroduce the HBT coupling") which, two days later, this
    pinned kernel shows he had already made; the Dec-5 bundle is newer and verified by
    checksum, so it supersedes the Dec-3 claim. See lb_reference_compare.py, which
    reproduces this kernel's own archived output and is what caught the discrepancy.
    `V_hist` is the circular history buffer, shape (nh, nn); row (t_idx - delay) % nh
    holds V at that past step. When P.nh == 1 (instantaneous mode, delay_steps all 0)
    this collapses exactly to G * weights @ QV(V_now) -- no separate code path needed.
    """
    read_idx = jnp.mod(t_idx - P.delay_steps, P.nh)           # (nn, nn) int
    cols = jnp.broadcast_to(jnp.arange(P.nn), read_idx.shape)
    V_delayed = V_hist[read_idx, cols]                         # (nn, nn)
    arg = jnp.clip((V_delayed - P.VT) / P.d_V, -20.0, 20.0)
    QV_delayed = 0.5 * P.QV_max * (1.0 + jnp.tanh(arg))
    return P.G * jnp.sum(P.weights * QV_delayed, axis=1)       # (nn,)


def lb_step(carry, noise_t, P):
    """
    One Heun step of (V, W, Z) plus one EXACT (not Euler-Maruyama) step of the OU
    process etaV, exactly as the CUDA kernel orders it: etaV is advanced FIRST (using
    the OLD etaV), then that NEW etaV is what gets added to V after the Heun
    predictor/corrector -- not the pre-update value. Coupling is evaluated once per
    step (not re-evaluated at the Heun predictor), matching the kernel.

    The OU step itself was Euler-Maruyama until the Leonardo reference bundle
    (lb-portable-20261205-v1, README "Arrays and units") spelled out the kernel's own
    update: `decay = exp(-dt/tau_eta); eta_next = decay*eta + sigma*sqrt(1-decay**2)*
    normal` -- the exact stationary-variance-preserving OU integrator, not its
    first-order Euler approximation. The two only coincide as dt/tau_eta -> 0; at the
    values this model actually runs at (dt=0.1, tau_eta=0.05, i.e. dt/tau_eta=2) they
    are not close (Euler's "decay" factor is 1-dt/tau_eta = -1 here, vs the true
    exp(-2) = 0.135), so this was a real, previously-uncaught divergence from the
    kernel, independent of the coupling/dW issues already documented above.
    carry = (V, W, Z, etaV, V_hist, t_idx); noise_t = one (nn,) standard-normal draw.
    """
    V, W, Z, etaV, V_hist, t_idx = carry

    c0 = _coupling(V_hist, t_idx, P)

    ou_decay = jnp.exp(-P.dt * P.theta)
    etaV_new = ou_decay * etaV + P.sigma_eta * jnp.sqrt(1.0 - ou_decay ** 2) * noise_t

    k1V, k1W, k1Z = f_lb(V, W, Z, c0, P)
    Vt = V + P.dt * k1V
    Wt = W + P.dt * k1W
    Zt = Z + P.dt * k1Z
    k2V, k2W, k2Z = f_lb(Vt, Wt, Zt, c0, P)

    V_new = V + 0.5 * P.dt * (k1V + k2V) + etaV_new
    W_new = W + 0.5 * P.dt * (k1W + k2W)
    Z_new = Z + 0.5 * P.dt * (k1Z + k2Z)

    # isfinite guard BEFORE the clip, same order as the kernel.
    V_new = jnp.where(jnp.isfinite(V_new), V_new, 0.0)
    W_new = jnp.where(jnp.isfinite(W_new), W_new, 0.0)
    Z_new = jnp.where(jnp.isfinite(Z_new), Z_new, 0.0)
    V_new = jnp.clip(V_new, -_STATELIM, _STATELIM)
    W_new = jnp.clip(W_new, -_STATELIM, _STATELIM)
    Z_new = jnp.clip(Z_new, -_STATELIM, _STATELIM)

    t_idx_new = t_idx + 1
    V_hist_new = V_hist.at[jnp.mod(t_idx_new, P.nh)].set(V_new)

    carry_new = (V_new, W_new, Z_new, etaV_new, V_hist_new, t_idx_new)
    return carry_new, V_new


def integrate_lb(P, B, key, nt, record_bold=True, bold_decimate=10, bold_input="V"):
    """
    Single jax.lax.scan over `nt` neural steps, driving do_bold_step every step (the
    "exact", non-fast_bold path from mpr_jax.py -- no nested-scan optimization yet).
    bold_input: "V" (raw membrane potential, TVB's usual default observable) or "QV"
    (the bounded excitatory-rate proxy) -- which one the real EBRAINS pipeline actually
    feeds its BOLD monitor is worth confirming once that's checkable; "V" is the default
    here because that is what TVB uses for its state-variable-0 BOLD coupling by default.
    """
    nn = P.nn
    key_eta, key_init = jax.random.split(key)
    V0, W0, Z0, eta0 = _initial_state(nn, key_init)
    # ZERO everywhere except row 0 (= V0), not V0 tiled across every row: the driver
    # that produced the pinned reference trace (lb-portable-20261205-v1) allocates the
    # WHOLE delay buffer with `np.zeros(...)` and the kernel's own `i_step==0` block
    # writes only row 0 -- every other row starts at zero and is only overwritten once
    # the running simulation reaches it. Tiling V0 across every row instead makes every
    # coupling lookup that reaches further back than the sim has actually run (i.e.
    # effectively all of them for the first `nh` steps, and nh is in the thousands at
    # this connectome's delays) read the wrong, non-zero value. Confirmed against the
    # bundle's own `shared_traces.npy`: with V0 tiled, lb_jax disagreed with the
    # archived CUDA output from the very first step; zero-filled, see lb_reference_
    # compare.py for the actual agreement this produces.
    V_hist0 = jnp.zeros((P.nh, nn)).at[0].set(V0)

    noise = jax.random.normal(key_eta, (nt, nn))

    bold_state0 = (
        jnp.ones(nn), jnp.ones(nn), jnp.zeros(nn),
        jnp.zeros(nn), jnp.zeros(nn), jnp.ones(nn), jnp.ones(nn)
    )
    # dtt is the Balloon model's own substep, in SECONDS -- mpr_jax.py computes it as
    # dt(ms)*rv_decimate/1000. Here BOLD runs every neural step (no rv_decimate of its
    # own in this first pass), so dtt = dt/1000 assuming P.dt is in ms, mirroring that
    # convention. UNVERIFIED: whether the EBRAINS CUDA kernel's own dt is in ms (and
    # whether `t_scale` is itself already a unit-conversion factor) was not checkable
    # from the pasted kernel excerpt -- confirm against the real kernel's launch params
    # before trusting absolute BOLD timing/frequency content from this port.
    dtt = P.dt / 1000.0

    def body(carry, noise_t):
        lb_carry, bold_state = carry
        lb_carry_new, V_new = lb_step(lb_carry, noise_t, P)
        r_in = V_new if bold_input == "V" else P.QV_max * _sigmoid(V_new, P.VT, P.d_V)
        s, f, ftilde, vtilde, qtilde, v, q = do_bold_step(r_in, *bold_state, dtt, B)
        bold_state_new = (s, f, ftilde, vtilde, qtilde, v, q)
        out_V = V_new
        out_bold = jnp.stack([v, q]) if record_bold else None
        return (lb_carry_new, bold_state_new), (out_V, out_bold)

    init_carry = ((V0, W0, Z0, eta0, V_hist0, jnp.array(0, dtype=jnp.int32)), bold_state0)
    (final_lb_carry, final_bold_state), (V_rec, bold_rec) = jax.lax.scan(body, init_carry, noise)

    result = {"V_d": V_rec, "final_state": final_lb_carry[:4], "final_bold_state": final_bold_state}
    if record_bold:
        v_rec, q_rec = bold_rec[:, 0], bold_rec[:, 1]
        v_d = v_rec[::bold_decimate]
        q_d = q_rec[::bold_decimate]
        # Same k1/k2/k3 as mpr_jax.py:130-132 -- reuse exactly, don't re-derive.
        k1 = 4.3 * B.theta0 * B.Eo * B.TE
        k2 = B.epsilon * B.r0 * B.Eo * B.TE
        k3 = 1 - B.epsilon
        bold_d = B.vo * (k1 * (1 - q_d) + k2 * (1 - q_d / v_d) + k3 * (1 - v_d))
        result["bold_d"] = bold_d
    return result


def _initial_state(nn, key):
    k1, k2, k3 = jax.random.split(key, 3)
    V0 = 0.001 * jax.random.normal(k1, (nn,))
    W0 = 0.001 * jax.random.normal(k2, (nn,))
    Z0 = 0.001 * jax.random.normal(k3, (nn,))
    eta0 = jnp.zeros(nn)
    return V0, W0, Z0, eta0


@struct.dataclass
class ParLB:
    # Per-run / inferable -- these 7 are exactly the kernel's params_pwi(0..6), i.e. the
    # ones the EBRAINS SBI pipeline actually varies (global_coupling, nsig, rNMDA,
    # global_speed, tau_K, phi, d_V, in that params(i) order). Confirmed SBI prior bounds
    # (2026-12-03, see module docstring): G in [0.2,1.2], log10(nsig) in [-6.0,-3.0]
    # (sample log10_weight_noise, not nsig, then exponentiate), rNMDA in [0.25,0.55],
    # speed in [1.0,20.0], tau_K in [1.0,1.3], phi in [0.5,0.9], d_V in [0.2,2.5]. Point
    # defaults below are plausible central values within these ranges, not fitted.
    G: float = 0.5                  # global coupling (params(0)), prior [0.2, 1.2]
    nsig: float = 0.03              # OU noise variance on V (params(1)) -> sigma_eta=sqrt(nsig); prior is on log10(nsig) in [-6.0,-3.0], NOT this field linearly
    rNMDA: float = 0.25             # params(2), prior [0.25, 0.55]
    speed: float = 0.0              # conduction speed (params(3)); <=0 -> instantaneous coupling; prior [1.0, 20.0]
    tau_K: float = 1.0              # params(4), prior [1.0, 1.3]
    phi: float = 0.7                # params(5), prior [0.5, 0.9]; NOT used in dW regardless, see module docstring
    d_V: float = 0.65               # params(6), prior [0.2, 2.5]
    tau_eta: float = 0.05           # OU time constant; hardcoded in the kernel at this value
    dt: float = 0.05
    t_end: float = 1000.0
    seed: int = 42

    weights: jnp.ndarray = struct.field(default_factory=lambda: jnp.zeros((0, 0)))
    lengths: jnp.ndarray = struct.field(default_factory=lambda: jnp.zeros((0, 0)))

    # Fixed physiological constants -- EBRAINS/TVB defaults, see module docstring
    gCa: float = 1.0
    gK: float = 2.0
    gL: float = 0.5
    gNa: float = 6.7
    TK: float = 0.0
    TCa: float = -0.01
    TNa: float = 0.3
    VCa: float = 1.0
    VK: float = -0.7
    VL: float = -0.5
    VNa: float = 0.53
    d_K: float = 0.3
    d_Na: float = 0.15
    d_Ca: float = 0.15
    aei: float = 2.0
    aie: float = 2.0
    b: float = 0.1
    C: float = 0.1
    ane: float = 1.0
    ani: float = 0.4
    aee: float = 0.4
    Iext: float = 0.3
    VT: float = 0.0
    ZT: float = 0.0
    d_Z: float = 0.65
    QV_max: float = 1.0
    QZ_max: float = 1.0
    t_scale: float = 1.0

    nn: int = 0
    # Derived, static (fix nh/delay_steps as concrete values before tracing)
    nh: int = struct.field(default=1, pytree_node=False)
    delay_steps: jnp.ndarray = struct.field(default_factory=lambda: jnp.zeros((0, 0), dtype=jnp.int32))
    theta: float = 20.0
    sigma_eta: float = 0.0

    @classmethod
    def create(cls, **kwargs):
        # Column-normalized, matching model_driver_LarterBreakspear.py:84 exactly
        # (`weights / (weights.sum(axis=0) + 1e-12)`) -- pass raw, un-normalized SC in;
        # do not pre-normalize it yourself or this double-normalizes.
        weights_raw = jnp.asarray(kwargs.get("weights", jnp.zeros((0, 0))))
        weights = weights_raw / (jnp.sum(weights_raw, axis=0, keepdims=True) + 1e-12)
        lengths = kwargs.get("lengths", None)
        nn = int(weights.shape[0])
        dt = float(kwargs.get("dt", 0.05))
        speed = float(kwargs.get("speed", 0.0))
        tau_eta = float(kwargs.get("tau_eta", 0.05))
        nsig = float(kwargs.get("nsig", 0.03))

        if lengths is None or speed <= 0.0:
            # Instantaneous coupling: every delay is 0 steps, history buffer depth 1 ->
            # _coupling's gather degenerates to reading the current step only.
            lengths = jnp.zeros((nn, nn))
            delay_steps_np = np.zeros((nn, nn), dtype=np.int64)
        else:
            lengths_np = np.asarray(lengths)
            delay_steps_np = np.round(lengths_np / (speed * dt)).astype(np.int64)
            delay_steps_np = np.clip(delay_steps_np, 0, None)

        nh = int(delay_steps_np.max()) + 1 if delay_steps_np.size else 1

        kwargs["weights"] = weights
        kwargs["lengths"] = jnp.asarray(lengths)
        kwargs["nn"] = nn
        kwargs["nh"] = nh
        kwargs["delay_steps"] = jnp.asarray(delay_steps_np, dtype=jnp.int32)
        kwargs["theta"] = 1.0 / tau_eta
        kwargs["sigma_eta"] = float(np.sqrt(nsig))

        return cls(**kwargs)


@struct.dataclass
class LB_sde:
    P: ParLB = struct.field(default_factory=ParLB.create)
    B: ParBold = struct.field(default_factory=ParBold)
    key: jax.Array = struct.field(default_factory=lambda: jax.random.PRNGKey(0))

    @staticmethod
    def create(par_lb: dict = {}, key: jax.Array = None) -> "LB_sde":
        valid_par = list(ParLB.__annotations__.keys())
        for dictkey in par_lb:
            if dictkey not in valid_par:
                raise ValueError(f"Invalid parameter: {dictkey}")
        P = ParLB.create(**par_lb)
        set_key = key if key is not None else jax.random.PRNGKey(P.seed)
        return LB_sde(P=P, B=ParBold(), key=set_key)

    def run(self, par: dict = {}, record_bold: bool = True, tr: float = 300.0):
        P = self.P
        for k, v in par.items():
            if k not in ParLB.__annotations__:
                raise ValueError(f"Invalid parameter: {k}")
            P = P.replace(**{k: v})
        nt = int(P.t_end / P.dt)
        bold_decimate = max(1, int(round(tr / P.dt)))
        return integrate_lb(P, self.B, self.key, nt, record_bold=record_bold, bold_decimate=bold_decimate)
