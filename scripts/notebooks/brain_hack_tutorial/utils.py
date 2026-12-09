import os
import datetime
import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp
import arviz as az

# Define the root directory of your project
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..','..'))

# Define paths for results and data
RESULTS_ROOT = os.path.join(PROJECT_ROOT, 'results')
DATA_ROOT = os.path.join(PROJECT_ROOT, 'data')

# call as:
# import utils
# results_path = utils.results_folder()
def results_folder():
    today = datetime.date.today().strftime('%Y-%m-%d') 
    folder = os.path.join(RESULTS_ROOT, today)  
    os.makedirs(folder, exist_ok=True)  
    return folder

def plot_fc_fcd(rv_t, r, bold_t, bold_d, FC, FCD, label='G=?'):
    step = 1
    fig = plt.figure(figsize=(10, 5))  # Wide and not too tall

    # r plot (top-left, shorter height)
    ax1 = plt.subplot2grid((6, 5), (0, 0), colspan=3, rowspan=1)
    ax1.plot(rv_t[::step], r[::step, :], lw=0.1)
    ax1.set_ylabel("r")

    ax1.set_title(f"Firing Rates, {label}")
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # BOLD plot (middle-left, shorter height)
    ax2 = plt.subplot2grid((6, 5), (1, 0), colspan=3, rowspan=1)
    ax2.plot(bold_t[::step], bold_d[::step], lw=0.1)
    ax2.set_ylabel("BOLD")
    ax2.set_xlabel("Time (s)")
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # FC plot (full right height, top half)
    ax3 = plt.subplot2grid((6, 5), (0, 3), rowspan=2, colspan=1)
    im1 = ax3.imshow(FC, vmin=-0.5, vmax=1, cmap='hot')
    ax3.set_title("FC")
    plt.colorbar(im1, ax=ax3, fraction=0.046, pad=0.04)

    # FCD plot (full right height, bottom half)
    ax4 = plt.subplot2grid((6, 5), (0, 4), rowspan=2, colspan=1)
    im2 = ax4.imshow(FCD, vmin=0, vmax=1, cmap='hot')
    ax4.set_title("FCD")
    plt.colorbar(im2, ax=ax4, fraction=0.046, pad=0.04)

    plt.tight_layout()
    name = f'/home/monica/Desktop/GSoC/repos/GSoC_T3.3_inference/results/figureS1.png'
    plt.savefig(name,dpi=300)
    plt.show()

def plot_trace(trace, my_var_names, theta_true, sampler, fname=None):
    axes = az.plot_trace(trace,var_names=my_var_names,compact=True, kind="trace",
        backend_kwargs={"figsize": (10, 5), "layout": "constrained"},)

    for ax, true_val in zip(axes[:, 0], theta_true):
        ax.axvline(x=true_val, color='red', linestyle='--')
    for ax, true_val in zip(axes[:, 1], theta_true):
        ax.axhline(y=true_val, color='red', linestyle='--')
        
    plt.suptitle(f"Trace Plot {sampler}")
    plt.tight_layout()

    if fname:
        plt.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Trace plot saved to: {fname}")
    else:
        plt.show()

    return axes 

def calcula_map(chains_):

    params_map = []
    for i in range(int(chains_.shape[0])):
        y = chains_[i]
        hist, bin_edges = np.histogram(y, bins=50)
        x_value_at_peak = (bin_edges[np.argmax(hist)] + bin_edges[np.argmax(hist) + 1]) / 2
        params_map.append(x_value_at_peak)
    return params_map

def rmse_fit_map(wrapper, trace, theta_true, my_var_names, params, cut, tr, starts, nn, FC_obs_flat):

    chains_pooled = trace.posterior["G"].values.reshape(1, -1)
    theta_map=calcula_map(chains_pooled)
    theta_map =jnp.array(theta_map)
    theta_err=np.sqrt(np.mean(theta_map-theta_true)**2)
    xs_= wrapper(G=theta_map, par=params, cut=cut, tr=tr, starts=starts, nn=nn)
    xs_err=np.sqrt(np.mean((xs_-FC_obs_flat)**2))
    
    return (theta_err), np.mean(xs_err)

def rmse_fit_mean(wrapper, trace, theta_true, my_var_names, params, cut, tr, starts, nn, FC_obs_flat):

    theta_mean=np.mean(az.extract(trace).to_dataframe()[my_var_names], axis=0).to_numpy()
    theta_err=np.sqrt(np.mean(theta_mean-theta_true)**2)
    xs_= wrapper(G=theta_mean, par=params, cut=cut, tr=tr, starts=starts, nn=nn)
    xs_err=np.sqrt(np.mean((xs_-FC_obs_flat)**2))
    
    return (theta_err), np.mean(xs_err)

def tails_percentile(my_var_names, prior_predictions, thr):
    tails_xth_percentile = {}
    for key, value in prior_predictions.items():
        if key in my_var_names:
            sorted_values = np.sort(value)[0, :] if value.shape[0] == 1 else np.sort(value)
            top_xth_percentile = sorted_values[int(0.05 * len(sorted_values))]
            tails_xth_percentile[key] = np.array(top_xth_percentile)
    return tails_xth_percentile

