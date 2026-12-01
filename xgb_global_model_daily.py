# Imports
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import dump
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from statsmodels.nonparametric.smoothers_lowess import lowess
import shap

# Load numpy training arrays from .npy files
static_band_names = ['roads_total', 'TPI', 'VRM', 'water_bodies']
annual_band_names = ['bare', 'broadleaf', 'cropland', 'GDP', 'grass', 'irrigated', 'needleleaf', 'rmf', 'rural_pop', 'shrub', 'total_pop', 'tree', 'urban_area'] # No fuel load or grazing_pressure
monthly_band_names = ['accum_6m_precipitation', 'CAPE', 'DD_maxconsec_30D', 'DTR', 'GPP', 'GPP_accum_6m', 'GPP_accum_12m', 'max_temp', 'ppfd', 'snow', 'soil_water', 'VPD_DT', 'VPD_NT', 'wind_max', 'wind_mean']

fire_types = ['fire_ignition', 'fire_ignition_allnocrop']
fire_titles = ['ignitions', 'non-cropland ignitions']

# --- NumPy loader ---
def load_variable(var):
    if var in static_band_names:
        path = f"/rds/general/user/aac115/home/fireveg/input_data/Static/Daily/arrays_final/{var}_array.npy"
    elif var == "fuel_load_withgrass":
        path = f"/rds/general/user/aac115/home/fireveg/input_data/Annual/Daily/arrays_final/{var}_2003_2016_array.npy"
    elif var == "rmf":
        path = f"/rds/general/user/aac115/home/fireveg/input_data/Annual/Daily/arrays_final/{var}_2003_2018_array.npy"
    elif var in annual_band_names:
        path = f"/rds/general/user/aac115/home/fireveg/input_data/Annual/Daily/arrays_final/{var}_2003_2020_array.npy"
    elif var in monthly_band_names:
        path = f"/rds/general/user/aac115/home/fireveg/input_data/Daily/arrays_final/{var}_2003_2020_array.npy"
    else:
        raise ValueError(f"Variable {var} not found!")

    return np.load(path).ravel()

for fire, title in zip(fire_types, fire_titles):
    print(f'----- Global {title} -----')
    # --- Load reference variable (fuel_load_withgrass) ---
    ref = load_variable("rmf")
    target_len = len(ref) # OG
    #target_len = int(len(ref) / 2) # Half length
    
    # --- Load all variables ---
    all_vars = static_band_names + annual_band_names + monthly_band_names
            
    X_list = []
    for var in all_vars:
        arr = load_variable(var)
    
        # --- Truncate to reference length ---
        if len(arr) >= target_len:
            arr = arr[:target_len] # OG and FIRST HALF
            #arr = arr[int(target_len - 1) : int(target_len * 2)] # Second half only

        else:
            raise ValueError(f"{var} shorter than reference length")
    
        X_list.append(arr)
    
    # --- Stack into feature matrix ---
    X_train = np.column_stack(X_list)
    print("X_train shape:", X_train.shape)
    
    # --- Load fire target ---
    y_train = np.load(
        f"/rds/general/user/aac115/home/fireveg/fire_data/Daily/arrays_final/{fire}_2003_2020_array.npy"
    ).ravel()
    
    # --- Truncate target ---
    if len(y_train) >= target_len:
        y_train = y_train[:target_len] # OG and FIRST HALF
        #y_train = y_train[int(target_len - 1) : int(target_len * 2)] # Second half only

    else:
        raise ValueError("Target shorter than reference length")
    
    print("y_train shape:", y_train.shape)
    
    print("Pre-training processes complete")

    # Convert to DMatrix
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=all_vars)
    
    params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "max_depth": 12,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eta": 0.1,
        "random_state": 42,
        "device": "cuda"
    }

    # Train 200 boosting rounds
    model = xgb.train(params, dtrain, num_boost_round=250)

    # Save the trained model
    model_output_path = f'/rds/general/user/aac115/home/fireveg/models_final/Daily/global_{fire}.json'
    model.save_model(model_output_path)
    print(f"Model saved to {model_output_path}")

    # Feature importances
    raw_importances = model.get_score(importance_type='weight')
    
    # Convert to array matching your feature list order
    importances = np.array([raw_importances.get(feature, 0.0) for feature in all_vars])
    
    # Normalize (only if sum > 0)
    total = importances.sum()
    if total > 0:
        importances = importances / total
    
    # Print nicely
    print(f"Feature Importances for {fire} fires (normalized weight):")
    for feature, importance in zip(all_vars, importances):
        print(f"{feature}: {importance:.4f}")

    # SHAP model
    X_train_df = pd.DataFrame(X_train, columns=all_vars)
    
    # Convert trained XGBoost model to SHAP TreeExplainer
    sampled_df = X_train_df.sample(n=200000, random_state=42)
    explainer = shap.TreeExplainer(model)

    # Compute SHAP values for the original (non-DMatrix) input data
    shap_values = explainer(sampled_df)

    # OG SHAP plot
    plt.figure()  # start a new figure
    shap.summary_plot(shap_values, sampled_df, show=False, max_display=len(sampled_df.columns))
    plt.tight_layout()
    plt.title(f'SHAP summary plot for global daily {title}')
    plt.savefig(f'/rds/general/user/aac115/home/fireveg/plots_final/Daily/shap_plots/xgb_global_shap_{fire}.png', dpi=300)
    plt.close()

    # New SHAP plot
    n_rows, n_cols = 6, 6
    ymin = (shap_values.values.min(axis=0)).min()
    ymax = (shap_values.values.max(axis=0)).max()
    bins_x = 60 # good starting point for ~200k points
    bins_y = 60
    frac_lowess = 0.1 # LOWESS smoothing fraction
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 18))
    axes = axes.flatten()
    fig.suptitle(f'SHAP scatter plots for global daily {title}')
    
    cmap = plt.get_cmap('viridis')
    
    # We'll store the middle scatter object for the colorbar
    mid_scatter = None
    
    for i, variable in enumerate(all_vars):
        print(f"Plotting {variable}")
        ax = axes[i]
    
        # ----------------------------
        # Get feature and SHAP values
        # ----------------------------
        feat_idx = shap_values.feature_names.index(variable)
        x = shap_values.data[:, feat_idx]
        y = shap_values.values[:, feat_idx]
    
        # Keep only finite values
        mask = np.isfinite(x) & np.isfinite(y)
        x_valid = x[mask]
        y_valid = y[mask]
    
        # ----------------------------
        # 2D histogram -> density per bin
        # ----------------------------
        counts, xedges, yedges = np.histogram2d(
            x_valid,
            y_valid,
            bins=[bins_x, bins_y]
        )
    
        # Map each point to its (x_bin, y_bin)
        x_idx = np.searchsorted(xedges, x_valid, side='right') - 1
        y_idx = np.searchsorted(yedges, y_valid, side='right') - 1
    
        # Clip indices to be within [0, bins-1]
        x_idx = np.clip(x_idx, 0, counts.shape[0] - 1)
        y_idx = np.clip(y_idx, 0, counts.shape[1] - 1)
    
        # Get the count for each point
        point_counts = counts[x_idx, y_idx]
    
        # Avoid log10(0): treat zeros as 1 (or you could mask them)
        point_counts_safe = np.where(point_counts > 0, point_counts, 1)
        log_density = np.log10(point_counts_safe)
    
        # Normalize log density for colormap
        vmin = np.nanmin(log_density)
        vmax = np.nanmax(log_density)
        # Avoid degenerate normalization if all values equal
        if vmax <= vmin:
            vmax = vmin + 1e-6
    
        norm = Normalize(vmin=vmin, vmax=vmax)
    
        # ----------------------------
        # Scatter with log-density colors
        # ----------------------------
        sc = ax.scatter(
            x_valid,
            y_valid,
            c=log_density,
            cmap=cmap,
            norm=norm,
            s=5,
            linewidths=0
        )
        if i == 11:
            mid_scatter = sc
    
        # ----------------------------
        # Axis formatting
        # ----------------------------
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("")
    
        col = i % n_cols
        if col == 0:
            ax.set_ylabel("SHAP value")
            ax.tick_params(axis="y", which="both", labelleft=True)
        else:
            ax.set_ylabel("")
            ax.tick_params(axis="y", which="both", labelleft=False)
    
        # ----------------------------
        # LOWESS smoothing on original data
        # ----------------------------
        # For 200k points this can be somewhat slow; if needed, downsample here.
        smooth = lowess(y_valid, x_valid, frac=frac_lowess)
        ax.plot(smooth[:, 0], smooth[:, 1], linewidth=2, color='red', alpha=0.7)
    
        ax.set_title(variable, fontsize=10)
    
    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    
    # Shared colorbar for log density
    #if mid_scatter is not None:
    #    cbar = fig.colorbar(mid_scatter, ax=axes[:len(all_vars)], fraction=0.02, pad=0.01)
    #    cbar.set_label('log10(point density)')
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(f'/rds/general/user/aac115/home/fireveg/plots_final/Daily/global_{fire}_ind_vars.png', dpi=600)
    plt.close()