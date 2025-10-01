!pip install sleap-io
!pip install movement

import sleap_io as sio
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import h5py
import cv2
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from scipy.signal import welch
from scipy import signal
import movement
from movement.io import load_poses
from movement.filtering import savgol_filter
from movement.filtering import filter_by_confidence
from movement.filtering import interpolate_over_time
import os
from PIL import Image
from IPython.display import clear_output
import traceback
import xarray as xr

analysis_path = "/Insert/Path/Here/File.slp.250725_102033.predictions.000_891.analysis.h5"


#Load file and boogy
ds = load_poses.from_sleap_file(analysis_path, fps=30)
print(ds)

position = ds.position
da = position.sel(individuals="id_0", keypoints="neck") #input bodypoint of choice here
print(da)


#visualize distribution of inference confidences
ds.confidence.plot.hist(bins=20)


#Identify frequency of gaps of 40 or more consecutive frames per keypoint
def find_long_gaps(data_array, min_gap_length):
    """
    Finds consecutive NaN gaps in a 1D numpy array and returns the lengths
    of gaps that are at least min_gap_length.
    """
    isnan = np.isnan(data_array)
    # Find the indices where the isnan sequence changes
    # This includes the start and end of NaN sequences
    changes = np.where(np.diff(isnan))[0] + 1
    # Add the start and end of the array
    changes = np.insert(changes, 0, 0)
    changes = np.append(changes, len(data_array))

    long_gaps = []
    for i in range(len(changes) - 1):
        start, end = changes[i], changes[i+1]
        # Check if the current segment is a gap (all True in isnan)
        if isnan[start] and (end - start) > 0:
            gap_length = end - start
            if gap_length >= min_gap_length:
                long_gaps.append(gap_length)
    return long_gaps

min_gap_length = 40
individual_name = "id_0" # Assuming a single individual as per previous outputs

print(f"Frequency of gaps >= {min_gap_length} frames for individual: {individual_name}")

for keypoint in ds.keypoints.values:
    print(f"\nKeypoint: {keypoint}")

    # Select position data (both x and y) for the current keypoint and individual
    position_keypoint = ds.position.sel(individuals=individual_name, keypoints=keypoint)

    # Check gaps for x coordinate
    x_data = position_keypoint.sel(space='x').values
    long_gaps_x = find_long_gaps(x_data, min_gap_length)

    # Check gaps for y coordinate
    y_data = position_keypoint.sel(space='y').values
    long_gaps_y = find_long_gaps(y_data, min_gap_length)

    print(f"  X gaps >= {min_gap_length} frames: {len(long_gaps_x)}")
    print(f"  X gap lengths: {long_gaps_x}") # Uncomment to see gap lengths

    print(f"  Y gaps >= {min_gap_length} frames: {len(long_gaps_y)}")
    print(f"  Y gap lengths: {long_gaps_y}") # Uncomment to see gap lengths


#Visualize Distribution of all consecutive empty frames
def find_consecutive_nan_lengths(data_array):
    """
    Finds consecutive NaN sequences in a 1D numpy array and returns their lengths.
    """
    isnan = np.isnan(data_array)
    # Pad with False to catch NaNs at the start and end
    padded_isnan = np.pad(isnan, (1, 1), 'constant', constant_values=False)
    # Find the indices where the sequence changes from non-NaN to NaN or vice versa
    changes = np.where(np.diff(padded_isnan))[0]
    # Calculate lengths of consecutive True (NaN) sequences
    nan_lengths = changes[1::2] - changes[0::2]
    return nan_lengths

individual_name = "id_0" # Assuming a single individual as per previous outputs

print(f"Distribution of consecutive empty frames for individual: {individual_name}")

for keypoint in ds.keypoints.values:
    print(f"\nKeypoint: {keypoint}")

    # Select position data (both x and y) for the current keypoint and individual
    position_keypoint = ds.position.sel(individuals=individual_name, keypoints=keypoint)

    # Get consecutive NaN lengths for x coordinate
    x_data = position_keypoint.sel(space='x').values
    nan_lengths_x = find_consecutive_nan_lengths(x_data)

    # Get consecutive NaN lengths for y coordinate
    y_data = position_keypoint.sel(space='y').values
    nan_lengths_y = find_consecutive_nan_lengths(y_data)

    # Create histograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if nan_lengths_x.size > 0:
        axes[0].hist(nan_lengths_x, bins=50, edgecolor='black')
        axes[0].set_title(f'{keypoint} X - Consecutive Empty Frames')
        axes[0].set_xlabel('Number of Consecutive Empty Frames')
        axes[0].set_ylabel('Frequency')

    else:
        axes[0].set_title(f'{keypoint} X - No Empty Frames Found')
        axes[0].set_xlabel('Number of Consecutive Empty Frames')
        axes[0].set_ylabel('Frequency')


    if nan_lengths_y.size > 0:
        axes[1].hist(nan_lengths_y, bins=50, edgecolor='black')
        axes[1].set_title(f'{keypoint} Y - Consecutive Empty Frames')
        axes[1].set_xlabel('Number of Consecutive Empty Frames')
        axes[1].set_ylabel('Frequency')

    else:
         axes[1].set_title(f'{keypoint} Y - No Empty Frames Found')
         axes[1].set_xlabel('Number of Consecutive Empty Frames')
         axes[1].set_ylabel('Frequency')


    plt.tight_layout()
    plt.show()


#Visualize distribution of consecutive empty frames limited to 200 consecutive frames (to deal with start and end of trial gaps, which are outliers)
for keypoint in ds.keypoints.values:
    print(f"\nKeypoint: {keypoint}")

    # Select position data (both x and y) for the current keypoint and individual
    position_keypoint = ds.position.sel(individuals=individual_name, keypoints=keypoint)

    # Get consecutive NaN lengths for x coordinate
    x_data = position_keypoint.sel(space='x').values
    nan_lengths_x = find_consecutive_nan_lengths(x_data)

    # Get consecutive NaN lengths for y coordinate
    y_data = position_keypoint.sel(space='y').values
    nan_lengths_y = find_consecutive_nan_lengths(y_data)

    # Create histograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if nan_lengths_x.size > 0:
        axes[0].hist(nan_lengths_x, bins=np.arange(0, 200 + 10, 10), edgecolor='black') # Set bins to 10
        axes[0].set_title(f'{keypoint} X - Consecutive Empty Frames')
        axes[0].set_xlabel('Number of Consecutive Empty Frames')
        axes[0].set_ylabel('Frequency')
        axes[0].set_xlim([0, 200]) # Set x-axis limit
    else:
        axes[0].set_title(f'{keypoint} X - No Empty Frames Found')
        axes[0].set_xlabel('Number of Consecutive Empty Frames')
        axes[0].set_ylabel('Frequency')


    if nan_lengths_y.size > 0:
        axes[1].hist(nan_lengths_y, bins=np.arange(0, 200 + 10, 10), edgecolor='black') # Set bins to 10
        axes[1].set_title(f'{keypoint} Y - Consecutive Empty Frames')
        axes[1].set_xlabel('Number of Consecutive Empty Frames')
        axes[1].set_ylabel('Frequency')
        axes[1].set_xlim([0, 200]) # Set x-axis limit
    else:
         axes[1].set_title(f'{keypoint} Y - No Empty Frames Found')
         axes[1].set_xlabel('Number of Consecutive Empty Frames')
         axes[1].set_ylabel('Frequency')


    plt.tight_layout()
    plt.show()


#Visualize keypoint confidence throughout trial
confidence = ds.confidence.sel(individuals="id_0")
confidence.plot.line(x="time", row="keypoints", aspect=4, size=2.5)


#Visualize position coordinates
da.plot.line(x="time", row="space", aspect=4, size=2.5)

da = position.sel(keypoints="neck")
da.plot.line(x="time", row="individuals", aspect=4, size=2.5)


#Visualize tracklet trajectory
mouse_name = "id_0"

fig, axs = plt.subplots( 1, 1,figsize=(4,8.5))

plt.scatter(
    da.sel(individuals=mouse_name, space="x"),
    da.sel(individuals=mouse_name, space="y"),
    s=3,
    c=da.time,
    cmap="viridis"
)
plt.title(f"Trajectory of {mouse_name}")
plt.xlabel("x")
plt.ylabel("y")
plt.colorbar(label="time (sec)")
ax=plt.gca()
ax.invert_yaxis()


#Optional Tracklet Cleanup; removes low confidence predictions; adjust threshold parameter
ds_filtered = ds.update({"position": movement.filtering.filter_by_confidence(ds.position, confidence=ds.confidence, threshold=0.1)}) #standard is 0.6

#Visualize cleaned tracklets
position_filtered = ds_filtered.position.sel(individuals="id_0")
position_filtered.plot.line(
    x="time", row="keypoints", hue="space", aspect=2, size=2.5
)


#Interpolate over missing values
interpolated = ds.update({"position": interpolate_over_time(ds.position, max_gap=40)}) #adjust this based on missing frame intervals


#Show the number of interpolated frames per keypoint
Original = load_poses.from_sleap_file(analysis_path, fps=30)

for keypoint in interpolated.keypoints.values:
    print(f"\nKeypoint: {keypoint}")

    # Select the position data for the current keypoint and individual
    position_keypoint_raw = Original.position.sel(individuals="id_0", keypoints=keypoint)
    position_keypoint_interpolated = interpolated.position.sel(individuals="id_0", keypoints=keypoint)

    # Count NaNs before and after interpolation for x coordinate (NaNs always occur on both x and y)
    nans_before_x = np.isnan(position_keypoint_raw.sel(space='x')).sum().values
    nans_after_x = np.isnan(position_keypoint_interpolated.sel(space='x')).sum().values
    interpolated_frames_x = nans_before_x - nans_after_x

    print(f"  NaN frames before interpolation: {nans_before_x}")
    print(f"  NaN frames after interpolation: {nans_after_x}")
    print(f"  Interpolated frames: {interpolated_frames_x}")


#Visualize interpolated tracklet
position_interpolated = interpolated.position.sel(
    individuals="id_0"
)
position_interpolated.plot.line(
    x="time", row="keypoints", hue="space", aspect=4, size=2.5
)

print(interpolated)


#Optional-interpolation smoothing
window = int(0.1 * interpolated.fps)
tracks_smooth = interpolated.copy()
tracks_smooth.update({"position": savgol_filter(tracks_smooth.position, window)})


#Viusualize smoothened track and compare to interpolated (raw) track
def plot_raw_and_smooth_timeseries_and_psd(
    ds_raw,
    ds_smooth,
    individual="id_0",
    keypoint="neck",
    space="x",
    time_range=None,
):
    # If no time range is specified, plot the entire time series
    if time_range is None:
        time_range = slice(0, ds_raw.time[-1])

    selection = {
        "time": time_range,
        "individuals": individual,
        "keypoints": keypoint,
        "space": space,
    }

    fig, ax = plt.subplots(2, 1, figsize=(10, 6))

    for ds, color, label in zip(
        [ds_raw, ds_smooth], ["k", "r"], ["raw", "smooth"], strict=False
    ):
        # plot position time series
        pos = ds.position.sel(**selection)
        ax[0].plot(
            pos.time,
            pos,
            color=color,
            lw=2,
            alpha=0.7,
            label=f"{label} {space}",
        )

        # interpolate data to remove NaNs in the PSD calculation
        pos_interp = interpolate_over_time(ds.position.sel(**selection), max_gap=100, print_report=True) # Increased max_gap and added print_report

        # Drop NaNs before computing and plotting the PSD
        pos_interp_dropna = pos_interp.dropna(dim="time")

        # compute and plot the PSD
        if pos_interp_dropna.size > 0: # Check if there's data left after dropping NaNs
            freq, psd = welch(pos_interp_dropna, fs=ds.fps, nperseg=min(256, len(pos_interp_dropna))) # Ensure nperseg is not larger than data size
            print(f"Frequency data ({label}): {freq}")
            print(f"PSD data ({label}): {psd}")
            ax[1].semilogy(
                freq,
                psd,
                color=color,
                lw=2,
                alpha=0.7,
                label=f"{label} {space}",
            )
        else:
            print(f"No valid data remaining after dropping NaNs for PSD calculation ({label}).")


    ax[0].set_ylabel(f"{space} position (px)")
    ax[0].set_xlabel("Time (s)")
    ax[0].set_title("Time Domain")
    ax[0].legend()

    ax[1].set_ylabel("PSD (px$^2$/Hz)")
    ax[1].set_xlabel("Frequency (Hz)")
    ax[1].set_title("Frequency Domain")
    ax[1].legend()

    plt.tight_layout()
    fig.show()

plot_raw_and_smooth_timeseries_and_psd(
    ds, tracks_smooth, keypoint="neck"
)


#Save interpolated, smoothened track as CSV
input_file_path = ds.source_file # Get the input file path from the original dataset
output_csv_path = input_file_path.replace(".analysis.h5", "interpolated.csv") # Updated filename

# Extract position and confidence DataArrays
position_da = tracks_smooth.position
confidence_da = tracks_smooth.confidence

# Get coordinates
times = position_da.coords['time'].values
keypoints = position_da.coords['keypoints'].values
individuals = position_da.coords['individuals'].values

# Create a dictionary to hold the data for the pandas DataFrame
data = {} # Start with an empty dictionary

# Add 'track' column (leave blank)
data['track'] = [''] * len(times)

# Add 'frame_idx' column
data['frame_idx'] = np.arange(len(times))

# Try to add 'instance.score' column by checking if 'instance.score' exists in the dataset attributes or data variables
# As per movement.io documentation, instance scores might not be directly in .analysis.h5
# We'll check if a relevant score is available at the individual level, otherwise, leave the column blank.
instance_scores_found = False
if 'instance_score' in ds.data_vars:
    # Assuming instance_score is shaped (time, individuals)
    if 'individuals' in ds['instance_score'].coords and 'id_0' in ds['instance_score'].coords['individuals'].values:
         data['instance.score'] = ds['instance_score'].sel(individuals='id_0').values
         instance_scores_found = True
elif 'score' in ds.data_vars and 'individuals' in ds['score'].coords:
     # Sometimes individual scores are named 'score'
     if 'id_0' in ds['score'].coords['individuals'].values:
        data['instance.score'] = ds['score'].sel(individuals='id_0').values
        instance_scores_found = True

if not instance_scores_found:
    # If no instance score data found, fill with NaN
    data['instance.score'] = np.full(len(times), np.nan)


# Iterate through individuals and keypoints to create columns for position and confidence
for ind in individuals:
    for kp in keypoints:
        # Add x, y columns for each keypoint and individual
        if 'space' in position_da.coords and 'time' in position_da.coords:
            if 'x' in position_da.coords['space'].values:
                if ind in position_da['individuals'].values and kp in position_da['keypoints'].values:
                    try:
                        data[f'{kp}.x'] = position_da.sel(individuals=ind, keypoints=kp, space='x').values
                    except KeyError:
                         data[f'{kp}.x'] = np.full(len(times), np.nan) # Ensure array length matches time

            if 'y' in position_da.coords['space'].values:
                if ind in position_da['individuals'].values and kp in position_da['keypoints'].values:
                    try:
                        data[f'{kp}.y'] = position_da.sel(individuals=ind, keypoints=kp, space='y').values
                    except KeyError:
                         data[f'{kp}.y'] = np.full(len(times), np.nan) # Ensure array length matches time

        # Handle confidence data
        if 'time' in confidence_da.coords and 'keypoints' in confidence_da.coords and 'individuals' in confidence_da.coords:
            if ind in confidence_da['individuals'].values and kp in confidence_da['keypoints'].values:
                try:
                    data[f'{kp}.score'] = confidence_da.sel(individuals=ind, keypoints=kp).values
                except KeyError:
                     data[f'{kp}.score'] = np.full(len(times), np.nan) # Ensure array length matches time
            else:
                 data[f'{kp}.score'] = np.full(len(times), np.nan)
        else:
            # If confidence_da doesn't have the expected structure, fill confidence columns with NaN
            data[f'{kp}.score'] = np.full(len(times), np.nan)


# Create the pandas DataFrame
df = pd.DataFrame(data)


# Define column order
column_order = ['track', 'frame_idx', 'instance.score']
for ind in individuals:
    for kp in keypoints:
        column_order.append(f'{kp}.x')
        column_order.append(f'{kp}.y')
        column_order.append(f'{kp}.score')

# Select and reorder columns
# Ensure all columns in column_order actually exist in df before selecting
existing_columns = [col for col in column_order if col in df.columns]
df_ordered = df[existing_columns]


# Save the DataFrame to a CSV file
df_ordered.to_csv(output_csv_path, index=False)

print(f"Smoothed track data saved to: {output_csv_path}")

print(df_ordered)

print("All operations successful")
