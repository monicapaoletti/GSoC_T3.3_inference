#!/usr/bin/env python
"""
Larter-Breakspear: compare lb_jax.py against van der Vlag's PINNED reference trace,
not a freshly-compiled copy of his CUDA kernel. Needs no GPU, no cupy, no nvcc --
only the checksummed "lb-portable-20261205-v1" bundle he prepared for exactly this
(`shared_reference/lb-portable-20261205-v1` under his Leonardo work folder, or wherever
it was rsynced to locally).

What makes this a real test and not two codes trusting each other: `reference/
shared_traces.npy` is the CUDA kernel's OWN output for 4 fixed simulations, computed
once on Leonardo and archived. `shared_noise/{parameters,initial_normals,ou_normals}
.npy` are the exact inputs that produced it (parameters, initial V/W/Z draws, and every
OU-noise standard-normal draw used that run). Feed the same inputs to lb_jax.py and
diff against the archived output -- no noise mismatch, no RNG-library mismatch, no
"was the kernel actually invoked the way we think" uncertainty.

Reproducing that trace needs matching the ORIGINAL driver's conventions exactly, not
just lb_jax.py's own (these two do not currently agree with each other on one of them):
  dt = 0.1, 10 inner steps per output exposure (`tavg_period=1` -> n_inner_steps =
      int(1/dt) = 10 in model_driver_LarterBreakspear.py).
  delay buffer depth nh (`buf_len`): the driver sizes it from a FIXED `conduct_speed=1`
      constant, not from each simulation's own (swept) `global_speed` -- so the buffer
      is big enough for the slowest speed the prior ever allows, regardless of what any
      one simulation actually used -- then rounds UP to the next power of two.
      ParLB.create's own nh (max(delay_steps-at-this-sim's-speed)+1, no power-of-two
      rounding) is a DIFFERENT number and will misalign the circular delay buffer if
      used here; this script computes buf_len itself and overrides P.nh/P.delay_steps
      after ParLB.create, rather than trusting its defaults.
  Per-simulation delay steps DO use the real (sweep-varying) global_speed, capped at
      buf_len-1 exactly as the kernel's `if (dij_i >= nh) dij_i = nh-1;` does.
  weights column-normalized (`w/(sum_i w+1e-12)`) -- ParLB.create already does this
      correctly, confirmed against the same driver method here.

Usage:
  python lb_reference_compare.py --ref_root /path/to/lb-portable-20261205-v1 \
      --out lb_reference_compare.png
"""
import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref_root", required=True,
                    help="path to the lb-portable-20261205-v1 bundle "
                         "(contains reference/, shared_noise/, README.md, ...)")
    ap.add_argument("--lb_jax_dir", default=HERE,
                    help="directory holding the lb_jax.py to test (default: next to "
                         "this script)")
    ap.add_argument("--conduct_speed", type=float, default=1.0,
                    help="FIXED buffer-sizing constant from the driver (not a model "
                         "parameter) -- see module docstring; do not change unless the "
                         "reference bundle's own README says otherwise")
    ap.add_argument("--nodes", type=int, nargs="+", default=[0, 20, 44, 67],
                    help="which of the 68 regions to trace in the top row of the plot")
    ap.add_argument("--out", default="lb_reference_compare.png")
    return ap.parse_args()


# --------------------------------------------------------------------------- loading

def _verified_cohort(root, cohort):
    """Load one manifest.json'd array cohort, checking every sha256 -- same contract
    as his load_lb_reference.py, reimplemented here so this script has no import-path
    dependency on a read-only directory outside this repo."""
    d = Path(root) / cohort
    manifest = json.loads((d / "manifest.json").read_text())
    arrays = {}
    for key, entry in manifest["arrays"].items():
        p = d / entry["file"]
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != entry["sha256"]:
            raise ValueError(f"checksum mismatch: {p}")
        v = np.load(p, allow_pickle=False)
        if list(v.shape) != entry["shape"] or v.dtype.str != entry["dtype"]:
            raise ValueError(f"unexpected shape/dtype: {p}")
        arrays[key] = v
    return manifest, arrays


def _verified_file(root, rel_path, sources):
    """Check one reference/ file against simulator_sources.json's pinned sha256."""
    p = Path(root) / rel_path
    key = next(k for k, v in sources.items() if v["file"] == os.path.basename(rel_path))
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != sources[key]["sha256"]:
        raise ValueError(f"checksum mismatch: {p}")
    return p


def load_connectome_from_zip(zip_path):
    """Exactly Driver_Setup.tvb_connectivity: raw weights/lengths, no pre-scaling."""
    with zipfile.ZipFile(zip_path) as z:
        with z.open("QL_20120814_Connectivity/weights.txt") as f:
            W = np.loadtxt(io.BytesIO(f.read()))
        with z.open("QL_20120814_Connectivity/tract_lengths.txt") as f:
            L = np.loadtxt(io.BytesIO(f.read()))
    return W.astype(np.float32), L.astype(np.float32)


def buf_len_from_lengths(L, conduct_speed, dt):
    """Driver_Setup.__init__: buf_len_ = max(floor(L/conduct_speed/dt + .5)) + 1,
    buf_len = next power of two STRICTLY greater than buf_len_."""
    buf_len_ = int((L / conduct_speed / dt + 0.5).astype(np.int64).max()) + 1
    pow2 = 1
    while pow2 <= buf_len_:
        pow2 *= 2
    return pow2, buf_len_


def delay_steps_for(L, speed, dt, nh):
    """Kernel: dij = (int)(L*rec_speed_dt + 0.5f); if dij >= nh: dij = nh-1."""
    rec = 1.0 / float(speed) / float(dt)
    d = (L * rec + 0.5).astype(np.int64)
    return np.minimum(d, nh - 1).astype(np.int32)


# --------------------------------------------------------------------------- sim

def run_one(lb, jnp, jax, W, L, nh, params_row, V0, W0, Z0, ou_noise, dt, n_time,
            n_inner):
    """One simulation, externally-supplied init/noise, lb_jax's own lb_step (now the
    exact-OU version). Returns (n_time, nn) window-mean V, matching the kernel's
    tavg = mean of the n_inner post-update V values per output step."""
    coupling, nsig, rNMDA, speed, tau_K, phi, d_V = [float(x) for x in params_row]
    P = lb.ParLB.create(weights=W, lengths=L, dt=dt, speed=speed, nsig=nsig,
                        G=coupling, rNMDA=rNMDA, tau_K=tau_K, phi=phi, d_V=d_V)
    # Override create()'s own (sweep-speed-sized, non-power-of-two) nh/delay_steps --
    # see module docstring -- with the driver's actual buffer-sizing convention.
    delay_steps = delay_steps_for(L, speed, dt, nh)
    P = P.replace(nh=nh, delay_steps=jnp.asarray(delay_steps))

    nn = W.shape[0]
    # Zero everywhere except row 0 (= V0) -- the driver zero-fills the WHOLE state
    # buffer on the host and the kernel's i_step==0 block writes only row 0 -- see
    # lb_jax.py's integrate_lb for the full explanation (same bug, fixed there too).
    V_hist0 = jnp.zeros((nh, nn)).at[0].set(jnp.asarray(V0))
    carry0 = (jnp.asarray(V0), jnp.asarray(W0), jnp.asarray(Z0), jnp.zeros(nn),
             V_hist0, jnp.array(0, jnp.int32))

    def inner_step(carry, noise_t):
        c, acc = carry
        c, V = lb.lb_step(c, noise_t, P)
        return (c, acc + V / n_inner), None

    def outer_step(carry, noise_window):
        (lbc, acc), _ = jax.lax.scan(inner_step, (carry, jnp.zeros(nn, jnp.float32)),
                                     noise_window, length=n_inner)
        return lbc, acc

    noise = jnp.asarray(ou_noise.reshape(n_time, n_inner, nn))
    _, V_out = jax.lax.scan(outer_step, carry0, noise, length=n_time)
    return np.asarray(V_out)


def main():
    a = parse_args()
    sys.path.insert(0, os.path.abspath(a.lb_jax_dir))
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", False)
    import lb_jax as lb

    root = Path(a.ref_root)
    sources = json.loads((root / "reference" / "simulator_sources.json").read_text())["sources"]
    _verified_file(root, "reference/larter_breakspear2.c", sources)
    conn_zip = _verified_file(root, "reference/connectivity_zerlaut_68_newcentres.zip", sources)
    traces_path = _verified_file(root, "reference/shared_traces.npy", sources)
    traces = np.load(traces_path)                        # (n_time, exposures, nn, n_sim)

    _, noise_cohort = _verified_cohort(root, "shared_noise")
    params = noise_cohort["parameters"]                   # (n_sim, 7) f32
    init_normals = noise_cohort["initial_normals"]         # (n_sim, nn, 3) V/W/Z
    ou_normals = noise_cohort["ou_normals"]                # (n_sim, n_time*n_inner, nn)

    with open(root / "shared_noise" / "manifest.json") as fh:
        meta = json.load(fh)
    dt, n_time, n_inner = meta["dt"], meta["n_time"], meta["n_inner_steps"]

    W, L = load_connectome_from_zip(conn_zip)
    nh, buf_len_raw = buf_len_from_lengths(L, a.conduct_speed, dt)
    n_sim, nn = params.shape[0], W.shape[0]
    print(f"[setup] {n_sim} simulations, {nn} regions, dt={dt}, n_time={n_time}, "
          f"n_inner={n_inner}, buf_len_raw={buf_len_raw} -> nh={nh}")

    jax_out = np.empty((n_sim, n_time, nn), np.float32)
    for i in range(n_sim):
        V0 = 0.001 * init_normals[i, :, 0]
        Wv0 = 0.001 * init_normals[i, :, 1]
        Z0 = 0.001 * init_normals[i, :, 2]
        jax_out[i] = run_one(lb, jnp, jax, W, L, nh, params[i], V0, Wv0, Z0,
                             ou_normals[i], dt, n_time, n_inner)

    ref = traces[:, 0, :, :].transpose(2, 0, 1)            # (n_sim, n_time, nn)
    diff = np.abs(jax_out - ref)
    print(f"[compare] max|diff| overall  = {diff.max():.3e}")
    for i in range(n_sim):
        print(f"[compare] sim {i}: max|diff| = {diff[i].max():.3e}  "
              f"(speed={params[i,3]:.2f}, G={params[i,0]:.3f})")

    plot(jax_out, ref, diff, params, a.nodes, dt, n_inner, a.out)
    print(f"[done] wrote {a.out}")


def plot(jax_out, ref, diff, params, nodes, dt, n_inner, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_sim, n_time, nn = jax_out.shape
    t = (np.arange(n_time) + 1) * n_inner * dt
    fig, axes = plt.subplots(3, n_sim, figsize=(4.2 * n_sim, 9), squeeze=False)
    vmin = min(jax_out.min(), ref.min())
    vmax = max(jax_out.max(), ref.max())
    for i in range(n_sim):
        ax = axes[0, i]
        for n in nodes:
            ax.plot(t, ref[i, :, n], "-", lw=1.4, color="#444", alpha=0.6,
                    label="reference" if n == nodes[0] else None)
            ax.plot(t, jax_out[i, :, n], "--", lw=1.0,
                    label=f"lb_jax node {n}" if False else None)
        ax.set(title=f"sim {i}  G={params[i,0]:.2f} speed={params[i,3]:.1f}",
               xlabel="time", ylabel="V (window mean)" if i == 0 else "", ylim=(vmin, vmax))
        if i == 0:
            ax.legend(fontsize=7)

        ax = axes[1, i]
        im = ax.imshow(diff[i].T, aspect="auto", origin="lower",
                       extent=(t[0], t[-1], 0, nn), cmap="inferno")
        ax.set(xlabel="time", ylabel="region" if i == 0 else "",
               title="|lb_jax - reference|")
        fig.colorbar(im, ax=ax, fraction=0.046)

        ax = axes[2, i]
        ax.semilogy(t, np.maximum(diff[i].max(axis=1), 1e-12), lw=1.0, color="#b33")
        ax.set(xlabel="time", ylabel="max over regions" if i == 0 else "")
        ax.grid(True, which="both", alpha=0.3)

    fig.suptitle("lb_jax.py vs the pinned CUDA reference trace "
                 "(lb-portable-20261205-v1, shared_noise cohort)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)


if __name__ == "__main__":
    main()
