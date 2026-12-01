import rasterio
from rasterio.transform import from_origin
import pyproj
import xarray as xr
import numpy as np
import pandas as pd
import time
import warnings
from datetime import datetime
from dateutil.relativedelta import relativedelta

# Hide FutureWarning warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Record the start time
start_time = time.time()

# Define the scenarios and years
variables = ['firecci_gridded']

# Define a function to save DataFrame to a TIFF file
def save_df_to_tiff(df, filename, lat_col='y', lon_col='x', data_cols=['burned_area'], resolution=0.5):
    """
    Save DataFrame to a TIFF file.
    
    Parameters:
    - df: pandas DataFrame containing 'lat', 'lon', and data columns.
    - filename: path to the output TIFF file.
    - lat_col: name of the latitude column.
    - lon_col: name of the longitude column.
    - data_cols: list of columns to be written to the TIFF file.
    - resolution: spatial resolution (size of each pixel in degrees).
    """
    if data_cols is None:
        data_cols = [
            c for c in df.columns 
            if c not in [lat_col, lon_col] and np.issubdtype(df[c].dtype, np.number)
        ]
    
    # Extract unique latitudes and longitudes
    lats = np.sort(df[lat_col].unique())[::-1]  # Sort latitudes in descending order
    lons = np.sort(df[lon_col].unique())
    
    lat_index = {lat: i for i, lat in enumerate(lats)}
    lon_index = {lon: i for i, lon in enumerate(lons)}
    
    # Initialize arrays for each data column
    data_arrays = {col: np.full((len(lats), len(lons)), np.nan, dtype='float32') for col in data_cols}
    
    for _, row in df.iterrows():
        lat_idx = lat_index[row[lat_col]]
        lon_idx = lon_index[row[lon_col]]
        for col in data_cols:
            data_arrays[col][lat_idx, lon_idx] = row[col]
    
    # Define the transform and metadata
    transform = from_origin(lons.min(), lats.max(), resolution, resolution)
    
    with rasterio.open(filename, 'w', driver='GTiff',
                       height=data_arrays[data_cols[0]].shape[0],
                       width=data_arrays[data_cols[0]].shape[1],
                       count=len(data_cols),
                       dtype='float32',
                       crs=pyproj.CRS('EPSG:4326'),
                       transform=transform) as dst:
        for i, col in enumerate(data_cols, start=1):
            dst.write(data_arrays[col], i)

    print(f"Saved TIFF file: {filename}")

# Process each scenario and year
for variable in variables:
    netcdf_path = f"/rds/general/user/aac115/home/fireveg/fire_data/Monthly/{variable}_2003_2020_monthly.nc"
    try:
        # Open the dataset and convert to DataFrame
        ds = xr.open_dataset(netcdf_path)
        #ds = xr.open_dataset(netcdf_path, decode_times=True) # Alternative
        #df = ds.to_dataframe().reset_index().drop('crs', axis=1)
        df = ds.to_dataframe().reset_index()
        
        # Alternate for time_index
        # Create correct daily time range
        #correct_time = pd.date_range(start='2003-01-01', end='2020-12-31', freq='D')
        
        # Ensure lengths match
        #if len(correct_time) != ds.dims['time_index']:
        #    raise ValueError(f"Time mismatch: {len(correct_time)} vs {ds.dims['time_index']}")
        
        # Assign new time coordinate
        #ds = ds.assign_coords(time=('time_index', correct_time))
        
        # Swap dimension so 'time' becomes the main coordinate
        #ds = ds.swap_dims({'time_index': 'time'})
        
        # Optional: drop old variable if no longer needed
        #ds = ds.drop_vars('time_index')
        
        #df = ds.to_dataframe().reset_index()
        #df['maxconsec_DD'] = df['maxconsec_DD'].dt.days.where(df['maxconsec_DD'].notna(), np.nan).astype(float) # only for maxconsec DD

        # Original processing steps
        df['time'] = pd.to_datetime(df['time'])
        df['year'] = df['time'].apply(lambda x: x.year)
        df['month'] = df['time'].apply(lambda x: x.month)
        #df['day'] = df['time'].apply(lambda x: x.day)
        #df.set_index(['year', 'month', 'day'], inplace=True)
        df.set_index(['year', 'month'], inplace=True)
        df.drop('time', axis=1, inplace=True)

        # Alternate processing steps
        #if 'Z1' in df.columns and 'time' not in df.columns:
        #    df.rename(columns={'Z1': 'time'}, inplace=True)
        
        # Ensure time is integer
        #df['time'] = df['time'].astype(int)
        #df.rename(columns={'Monthly_Qdeg_fire_duration_200201': 'duration'}, inplace=True)

        # --- Convert integer months (1–240) to datetimes ---
        #start_date = datetime(2002, 1, 1)
        #df['date'] = [start_date + relativedelta(months=int(t - 1)) for t in df['time']]

        # --- Extract year and month ---
        #df['date'] = pd.to_datetime(df['date'])
        #df['year'] = df['date'].dt.year
        #df['month'] = df['date'].dt.month
        #df['day'] = df['date'].dt.day

        # Group by the year, month index and create separate DataFrames
        #grouped = df.groupby(level=['year', 'month', 'day'])
        grouped = df.groupby(level=['year', 'month'])
        #grouped = df.groupby(['year', 'month', 'day']) # alternative processing only
        #grouped = df.groupby(['year', 'month']) # alternative processing only
        #week_dfs = {(year, month, day): group for (year, month, day), group in grouped}
        week_dfs = {(year, month): group for (year, month), group in grouped}

        # Fill missing longitude values with NaN - add code here

        # Process each month DataFrame and save as TIFF
        #for (year, month, day), week_df in week_dfs.items():
        for (year, month), week_df in week_dfs.items():
            # Define the output TIFF file name
            #filename = f"/rds/general/user/aac115/home/fireveg/fire_data/Monthly/tiff/{variable}_{year}_{month:02d}_{day:02d}.tif"
            filename = f"/rds/general/user/aac115/home/fireveg/fire_data/Monthly/tiff/{variable}_{year}_{month:02d}.tif"
                
            # Save DataFrame to TIFF file
            save_df_to_tiff(week_df, filename)
        
    except FileNotFoundError:
        print(f"File not found: {netcdf_path}")
    except Exception as e:
        print(f"Error processing {netcdf_path}: {e}")

# Calculate the time difference
end_time = time.time()
time_difference_seconds = end_time - start_time
time_difference_hours = time_difference_seconds / 3600  # Convert seconds to hours
print(f"Time taken: {time_difference_hours:.2f} hours")