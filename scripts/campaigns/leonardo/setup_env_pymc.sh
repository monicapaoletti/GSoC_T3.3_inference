#!/usr/bin/env bash
# Build the env `jax_n88_pymc` for the n=10 PyMC baseline. Run ONCE on a LOGIN node:
#     bash setup_env_pymc.sh
#
# The jax_n88 pins (setup_env.sh) plus PyMC, CPU-only. The JAX version must match the GPU
# runs: from 0.5 on jax.random.normal returns different numbers for the same key
# (jax_threefry_partitionable became True), so the older `jax_conda` env (jax 0.7) would
# simulate a different observed dataset from seed 42 than the GPU cells were fitted to.
set -eo pipefail
ENV_NAME="${ENV_NAME:-jax_n88_pymc}"
unset PYTHONPATH
eval "$(micromamba shell hook --shell=bash)"
if micromamba env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "env $ENV_NAME already exists -- remove it first (micromamba env remove -n $ENV_NAME)" >&2
  exit 1
fi
micromamba create -y -n "$ENV_NAME" -c conda-forge python=3.10 pip gxx
micromamba activate "$ENV_NAME"
python -m pip install --no-cache-dir \
  "jax==0.4.27" "jaxlib==0.4.27" pymc==5.21.0 pytensor==2.28.3 numba==0.61.0 \
  numpyro==0.16.1 blackjax==1.2.1 flax==0.8.2 optax==0.2.2 \
  chex==0.1.86 orbax-checkpoint==0.5.9 jaxopt==0.8.3 \
  arviz==0.20.0 numpy==1.26.4 scipy==1.13.1 networkx==3.3 seaborn==0.13.2 \
  matplotlib==3.8.4 pandas==2.2.2 xarray==2024.3.0 h5py==3.11.0 tqdm
python - <<'EOF'
import jax, jaxlib, numpy, pymc
got = {"jax": jax.__version__, "jaxlib": jaxlib.__version__, "numpy": numpy.__version__,
       "pymc": pymc.__version__}
want = {"jax": "0.4.27", "jaxlib": "0.4.27", "numpy": "1.26.4", "pymc": "5.21.0"}
assert got == want, f"version drift: {got}"
x = float(jax.random.normal(jax.random.PRNGKey(42), (3,))[0])
assert abs(x - 0.18693547) < 1e-6, f"random stream differs from the GPU env: {x}"
print("OK", got)
EOF
