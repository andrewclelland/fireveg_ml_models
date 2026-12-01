import os
import numpy as np
import rasterio
from pathlib import Path
import glob

# === User inputs ===
base_dir = "/rds/general/user/aac115/home/fireveg/input_data/Monthly/tiff_combined"

#variables = [
#    'accum_6m_precipitation', 'CAPE', 'DD_maxconsec_30D', 'DTR', 'GPP', # adjust DD as necessary
#    'GPP_accum_6m', 'GPP_accum_12m', 'max_temp', 'ppfd',
#    'snow', 'soil_water', 'VPD_DT', 'VPD_NT',
#    'wind_max', 'wind_mean'
#]
#variables = ['accum_6m_precipitation', 'DD', 'DTR', 'max_temp', 'ppfd', 'snow', 'soil_water', 'wind_max', 'wind_mean'] # adjust DD as necessary
#variables = ['CAPE', 'GPP', 'GPP_accum_6m', 'GPP_accum_12m']
variables = ['VPD_DT', 'VPD_NT']
#variables = ['bare', 'broadleaf', 'cropland', 'GDP', 'grass', 'grazing_pressure', 'irrigated', 'needleleaf', 'rural_pop', 'shrub', 'total_pop', 'tree', 'urban_area']
#variables = ['rmf']
#variables = ['fire_ignition', 'fire_ignition_cropland', 'firecci_gridded']
#variables = ['GFA_duration']

band_start = 169
band_end = 192
selected_bands = list(range(band_start, band_end + 1))
print(f"Processing bands {band_start} to {band_end} inclusive.")

value_mask_path = "/rds/general/user/aac115/home/fireveg/input_data/Static/pnv_biome_resampled.tif"

# === Load mask once ===
with rasterio.open(value_mask_path) as src_mask:
    mask_data = src_mask.read(1).astype(np.float32)
    nodata = src_mask.nodatavals[0] if src_mask.nodatavals else None
    if nodata is not None:
        mask_data = np.where(mask_data == nodata, np.nan, mask_data)

mask_shape = mask_data.shape

# === Precompute region masks ===
region_info = {}

for target_value in [1, 2, 3, 4, 7, 8, 9, 13, 14, 15, 16, 17, 18, 20, 22, 27, 28, 30, 31]:
    valid_bool_2d = (mask_data == target_value)
    valid_indices = np.nonzero(valid_bool_2d.flatten())[0]
    num_valid = valid_indices.size

    output_dir = Path(f"/rds/general/user/aac115/home/fireveg/input_data/Monthly/arrays_pnv/arrays_{target_value}")
    output_dir.mkdir(parents=True, exist_ok=True)

    region_info[target_value] = {
        "indices": valid_indices,
        "num_valid": num_valid,
        "output_dir": output_dir
    }

    print(f"Mask ready: Value={target_value}, valid pixels={num_valid}")

# === Helper ===
def pad_to_mask_shape(array_2d, target_shape):
    if array_2d.shape == target_shape:
        return array_2d
    padded = np.full(target_shape, np.nan, dtype=np.float32)
    min_rows = min(array_2d.shape[0], target_shape[0])
    min_cols = min(array_2d.shape[1], target_shape[1])
    padded[:min_rows, :min_cols] = array_2d[:min_rows, :min_cols]
    return padded

# === Main loop: VARIABLES FIRST ===
for var in variables:
    var_path = glob.glob(os.path.join(base_dir, f"{var}_2003_*.tif"))[0]

    if not os.path.exists(var_path):
        print(f"⚠️ Missing file for {var}, skipping...")
        continue

    print(f"\n=== Processing variable: {var} ===")

    with rasterio.open(var_path) as src:
        n_bands_total = src.count
        bands_to_use = [b for b in selected_bands if b <= n_bands_total]

        if not bands_to_use:
            print(f"⚠️ No valid bands for {var}, skipping.")
            continue
        
        # === Read ALL bands once into memory ===
        print(f"{var}: reading {len(bands_to_use)} bands into memory...")
        all_bands_data = []

        for b in bands_to_use:
            band = src.read(b).astype(np.float32)

            nodata = src.nodatavals[b - 1] if src.nodatavals else None
            if nodata is not None:
                band = np.where(band == nodata, np.nan, band)

            band_padded = pad_to_mask_shape(band, mask_shape)
            all_bands_data.append(band_padded.flatten())

        all_bands_data = np.array(all_bands_data)  # shape: (bands, pixels)

    # === Now iterate through regions ===
    for target_value, info in region_info.items():
        valid_indices = info["indices"]
        num_valid = info["num_valid"]
        output_dir = info["output_dir"]

        if num_valid == 0:
            continue

        # Extract data for this region
        var_data = all_bands_data[:, valid_indices].T  # (pixels, bands)

        print(f"{var} | region {target_value}: shape {var_data.shape}")

        out_path = output_dir / f"{var}_2017_2018_array.npy"
        np.save(out_path, var_data)

    print(f"✅ Finished {var}")

print("\n🎉 All variables processed successfully.")