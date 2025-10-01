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

Analyses = '/Path/To/Folder' #insert path here; should be to a folder containing filenames.analysis.h5

os.listdir(Analyses)


#Define distribution of tracking loss as consectuive frames containing NaNs for keypoints in each file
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

# Get a list of all files in the directory
all_files = os.listdir(Analyses)

# Filter for .analysis.h5 files
analysis_files = [f for f in all_files if f.endswith('.analysis.h5')]

individual_name = "id_0" # Assuming a single individual as per previous outputs

for filename in analysis_files:
    file_path = os.path.join(Analyses, filename)
    print(f"Processing file for NaN distribution: {file_path}")

    try:
        # Load the data
        ds = load_poses.from_sleap_file(file_path, fps=30)

        print(f"\nDistribution of consecutive empty frames (X coordinate) for individual: {individual_name} in {filename}")

        # Check if the individual exists in the dataset
        if individual_name in ds.individuals.values:
            # Select the individual's data first
            ds_individual = ds.sel(individuals=individual_name)

            for keypoint in ds_individual.keypoints.values:
                print(f"\n  Keypoint: {keypoint}")

                # Select position data (only x) for the current keypoint from the individual's data
                position_keypoint = ds_individual.position.sel(keypoints=keypoint)

                # Get consecutive NaN lengths for x coordinate
                if 'x' in position_keypoint.coords['space'].values:
                    x_data = position_keypoint.sel(space='x').values
                    nan_lengths_x = find_consecutive_nan_lengths(x_data)

                    # Create histogram for X coordinate
                    fig, ax = plt.subplots(1, 1, figsize=(7, 3))

                    if nan_lengths_x.size > 0:
                        # Extract the filename before .slp
                        title_filename = filename.split('.slp')[0]
                        # Use a reasonable number of bins, e.g., 50, or determine based on data range
                        ax.hist(nan_lengths_x, bins=50, edgecolor='black')
                        ax.set_title(f'{keypoint} Consecutive Empty Frames in {title_filename}')
                        ax.set_xlabel('Number of Consecutive Empty Frames')
                        ax.set_ylabel('Frequency')
                    else:
                        # Extract the filename before .slp
                        title_filename = filename.split('.slp')[0]
                        ax.set_title(f'{keypoint} No Empty Frames Found in {title_filename}')
                        ax.set_xlabel('Number of Consecutive Empty Frames')
                        ax.set_ylabel('Frequency')

                    plt.tight_layout()
                    plt.show()

                else:
                    print(f"  Warning: 'x' coordinate not found for keypoint {keypoint} in {filename}")

        else:
            print(f"  Warning: Individual '{individual_name}' not found in dataset for {filename}")


    except Exception as e:
        print(f"Error processing {filename}: {e}")

print("\nFinished generating NaN distribution histograms.")


#Generate one master aggregated histogram encompassing keypoints in all files
all_files = os.listdir(Analyses)

# Filter for .analysis.h5 files
analysis_files = [f for f in all_files if f.endswith('.analysis.h5')]

individual_name = "id_0" # Assuming a single individual as per previous outputs

# Initialize a dictionary to store NaN lengths for each keypoint across all files
# Initialize with keypoints from the first file, assuming it's representative
all_nan_lengths_x = {}
if analysis_files:
    try:
        ds_first = load_poses.from_sleap_file(os.path.join(Analyses, analysis_files[0]), fps=30)
        if 'keypoints' in ds_first.coords:
            all_nan_lengths_x = {keypoint: [] for keypoint in ds_first.keypoints.values}
        else:
            print(f"Warning: 'keypoints' coordinate not found in the first file ({analysis_files[0]}). Cannot initialize all_nan_lengths_x dictionary.")
    except Exception as e:
        print(f"Error loading first file ({analysis_files[0]}) to initialize keypoints: {e}")


for filename in analysis_files:
    file_path = os.path.join(Analyses, filename)
    print(f"Processing file for master histogram: {file_path}")

    try:
        # Load the data
        ds = load_poses.from_sleap_file(file_path, fps=30)

        # Debugging: Print coordinates if keypoints or individuals are missing
        if 'keypoints' not in ds.coords or 'individuals' not in ds.coords:
            print(f"Debugging: 'keypoints' or 'individuals' coordinate not found in {filename}. Coordinates: {ds.coords}")


        # Check if the necessary coordinates and the individual exist in the dataset
        if 'keypoints' in ds.coords and 'individuals' in ds.coords and individual_name in ds.individuals.values:
            for keypoint in ds.keypoints.values:
                # Select position data (only x) for the current keypoint and individual
                position_keypoint = ds.position.sel(individuals=individual_name, keypoints=keypoint)

                # Get consecutive NaN lengths for x coordinate
                if 'space' in position_keypoint.coords and 'x' in position_keypoint.coords['space'].values:
                    x_data = position_keypoint.sel(space='x').values
                    nan_lengths_x = find_consecutive_nan_lengths(x_data)

                    # Extend the list for the current keypoint with the lengths from this file
                    # Ensure keypoint exists in the dictionary (in case initialization failed)
                    if keypoint in all_nan_lengths_x:
                        all_nan_lengths_x[keypoint].extend(nan_lengths_x)
                    else:
                        print(f"Warning: Keypoint '{keypoint}' not found in the initialized all_nan_lengths_x dictionary. Skipping.")
                else:
                    print(f"  Warning: 'x' coordinate not found for keypoint {keypoint} in {filename}")

        else:
            print(f"  Warning: Necessary coordinates ('keypoints', 'individuals') or individual '{individual_name}' not found in dataset for {filename}. Skipping file.")

    except Exception as e:
        print(f"Error processing {filename}: {e}")

print("\nGenerating master histograms for consecutive empty frames (X coordinate) across all files.")

# Generate a master histogram for each keypoint
for keypoint, nan_lengths in all_nan_lengths_x.items():
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    if len(nan_lengths) > 0:
        # Use a reasonable number of bins, e.g., 100, or determine based on data range
        ax.hist(nan_lengths, bins=100, edgecolor='black')
        ax.set_title(f'Master Histogram: {keypoint} Consecutive Empty Frames Across All Videos')
        ax.set_xlabel('Number of Consecutive Empty Frames')
        ax.set_ylabel('Frequency')
        # Optional: Set x-axis limit if needed, e.g., ax.set_xlim([0, 500])
    else:
        ax.set_title(f'Master Histogram: {keypoint} No Empty Frames Found Across All Videos')
        ax.set_xlabel('Number of Consecutive Empty Frames')
        ax.set_ylabel('Frequency')


    plt.tight_layout()
    plt.show()

print("\nFinished generating master histograms.")


#Visualize master hustograms of consecutive NaNs for each keypoint, omitting outliers
for keypoint, nan_lengths in all_nan_lengths_x.items():
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    if len(nan_lengths) > 0:
        # Use a reasonable number of bins, e.g., 100, or determine based on data range
        ax.hist(nan_lengths, bins=100, edgecolor='black')
        ax.set_title(f'Master Histogram: {keypoint} Consecutive Empty Frames Across All Videos')
        ax.set_xlabel('Number of Consecutive Empty Frames')
        ax.set_ylabel('Frequency')
        ax.set_xlim([0, 200])
    else:
        ax.set_title(f'Master Histogram: {keypoint} No Empty Frames Found Across All Videos')
        ax.set_xlabel('Number of Consecutive Empty Frames')
        ax.set_ylabel('Frequency')


    plt.tight_layout()
    plt.show()

print("\nFinished generating master histograms.")


#Visualize distribution of consecutive NaNs across all keypoints and videos in one histogram
all_files = os.listdir(Analyses)

# Filter for .analysis.h5 files
analysis_files = [f for f in all_files if f.endswith('.analysis.h5')]

individual_name = "id_0" # Assuming a single individual as per previous outputs

# Initialize a single list to store all NaN lengths across all keypoints and files
all_nan_lengths_x_combined = []

for filename in analysis_files:
    file_path = os.path.join(Analyses, filename)
    print(f"Processing file for combined histogram: {file_path}")

    try:
        # Load the data
        ds = load_poses.from_sleap_file(file_path, fps=30)

        # Check if the necessary coordinates and the individual exist in the dataset
        if 'keypoints' in ds.coords and 'individuals' in ds.coords and individual_name in ds.individuals.values:
            # Select the individual's data first
            ds_individual = ds.sel(individuals=individual_name)

            for keypoint in ds_individual.keypoints.values:
                # Select position data (only x) for the current keypoint from the individual's data
                position_keypoint = ds_individual.position.sel(keypoints=keypoint)

                # Get consecutive NaN lengths for x coordinate
                if 'x' in position_keypoint.coords['space'].values:
                    x_data = position_keypoint.sel(space='x').values
                    nan_lengths_x = find_consecutive_nan_lengths(x_data)

                    # Extend the combined list with the lengths from this keypoint and file
                    all_nan_lengths_x_combined.extend(nan_lengths_x)
                else:
                    print(f"  Warning: 'x' coordinate not found for keypoint {keypoint} in {filename}")
        else:
            print(f"  Warning: Necessary coordinates ('keypoints', 'individuals') or individual '{individual_name}' not found in dataset for {filename}. Skipping file.")

    except Exception as e:
        print(f"Error processing {filename}: {e}")

print("\nGenerating a single histogram for consecutive empty frames (X coordinate) across all keypoints and files.")

# Generate the single combined histogram
fig, ax = plt.subplots(1, 1, figsize=(8, 4))

if len(all_nan_lengths_x_combined) > 0:
    # Use a reasonable number of bins, e.g., 100, or determine based on data range
    ax.hist(all_nan_lengths_x_combined, bins=500, edgecolor='black')
    ax.set_title('Consecutive Empty Frames Across All Keypoints and Videos')
    ax.set_xlabel('Number of Consecutive Empty Frames')
    ax.set_ylabel('Frequency')
    ax.set_xlim([0, 100])
else:
    ax.set_title('Combined Histogram: No Empty Frames Found Across All Keypoints and Videos')
    ax.set_xlabel('Number of Consecutive Empty Frames')
    ax.set_ylabel('Frequency')


plt.tight_layout()
plt.show()

print("\nFinished generating the combined histogram.")


#Run interpolation and show metrics
all_files = os.listdir(Analyses)

# Filter for .analysis.h5 files
analysis_files = [f for f in all_files if f.endswith('.analysis.h5')]

# Initialize lists to store data for the summary DataFrame
summary_data = []

# Iterate through each analysis file
for filename in analysis_files:
    # Construct the full path to the file
    file_path = os.path.join(Analyses, filename)
    print(f"Processing file: {file_path}")

    try:
        # Load the data
        ds = load_poses.from_sleap_file(file_path, fps=30) #edit FPS here if different camera is used

        # Get the total number of frames in the file
        total_frames = len(ds.time)

        # --- Perform Interpolation using pandas.interpolate() ---
        # First we reshape data to a 2D array
        # where each column is a time series for a specific keypoint and space (x or y)
        position_data = ds.position # Original position data
        original_shape = position_data.shape # (time, space, keypoints, individuals)

        # Reshape for pandas DataFrame: (time, space * keypoints * individuals)
        # Flatten space, keypoints, individuals dimensions
        reshaped_position_data = position_data.values.reshape(original_shape[0], -1)

        # Create column names for the DataFrame
        column_names = []
        for ind in ds.individuals.values:
            for kp in ds.keypoints.values:
                 for space in ds.space.values:
                     column_names.append(f'{kp}.{space}.{ind}')


        # Create a pandas DataFrame
        df_position = pd.DataFrame(reshaped_position_data, columns=column_names, index=ds.time.values)

        # Interpolate the DataFrame, limiting the interpolation to the specified max_gap
        # axis=0 for interpolation along the time axis
        df_interpolated = df_position.interpolate(method='linear', limit=40, axis=0) #adjust max interpolation here


        # Reshape the interpolated DataFrame back to the original xarray shape
        interpolated_position_values = df_interpolated.values.reshape(original_shape)

        # Create a new xarray DataArray with the interpolated data, using original coordinates
        interpolated_position_da = xr.DataArray(
            interpolated_position_values,
            coords=ds.position.coords,
            dims=ds.position.dims,
            name='position' # Keep the original name
        )

        # Create an updated dataset with the interpolated position
        interpolated = ds.copy(deep=True) # Create a deep copy
        interpolated['position'] = interpolated_position_da


        # --- Collect summary data for X coordinate NaNs ---
        # Assuming a single individual "id_0" as per previous outputs
        individual_name_for_summary = "id_0" # Use a different variable name for clarity
        if individual_name_for_summary in ds.individuals.values:
            for keypoint in ds.keypoints.values:
                # Select the position data for the current keypoint and individual from ORIGINAL and INTERPOLATED datasets
                # Ensure individual and keypoint exist in both datasets before selecting
                if individual_name_for_summary in ds.individuals.values and keypoint in ds.keypoints.values and \
                   individual_name_for_summary in interpolated.individuals.values and keypoint in interpolated.keypoints.values:

                    position_keypoint_raw = ds.position.sel(individuals=individual_name_for_summary, keypoints=keypoint)
                    position_keypoint_interpolated = interpolated.position.sel(individuals=individual_name_for_summary, keypoints=keypoint)


                    # Count NaNs before and after interpolation for x coordinate
                    if 'x' in position_keypoint_raw.coords['space'].values and 'x' in position_keypoint_interpolated.coords['space'].values:
                        nans_before_x = np.isnan(position_keypoint_raw.sel(space='x')).sum().values
                        nans_after_x = np.isnan(position_keypoint_interpolated.sel(space='x')).sum().values
                        interpolated_frames_x = nans_before_x - nans_after_x

                        summary_data.append({
                            'filename': filename,
                            'keypoint': keypoint,
                            'NaNs_before': nans_before_x,
                            'NaNs_after': nans_after_x,
                            'interpolated_frames': interpolated_frames_x,
                            'total_frames': total_frames # Add total frames
                        })
                    else:
                        print(f"Warning: 'x' coordinate not found for keypoint {keypoint} in {filename} for NaN summary.")
                else:
                     print(f"Warning: Individual '{individual_name_for_summary}' or keypoint '{keypoint}' not found in both original and interpolated datasets for NaN summary.")


        # Define the output path for the CSV file (for the interpolated data)
        output_csv_filename = filename.replace(".analysis.h5", "_interpolated.csv")
        output_csv_path = os.path.join(Analyses, output_csv_filename)

        # --- Manual CSV Creation (SLEAP-like format) ---
        # This part remains the same as before, creating the interpolated CSV
        position_da = interpolated.position
        confidence_da = interpolated.confidence

        times = position_da.coords['time'].values
        keypoints_csv = interpolated.keypoints.values
        individuals = interpolated.individuals.values # This will likely still be ['id_0']

        data = {}

        # Add 'track' column (leave blank)
        data['track'] = [''] * len(times)
        data['track'] = np.array(data['track'], dtype=object)

        # Add 'frame_idx' column
        data['frame_idx'] = np.arange(len(times))

        # Try to add 'instance.score' column
        instance_scores_found = False
        # Check if 'instance_score' exists in the original dataset and has the expected dimensions
        if 'instance_score' in ds.data_vars and 'time' in ds['instance_score'].coords and 'individuals' in ds['instance_score'].coords:
             # Ensure the individual exists before selecting
             if 'id_0' in ds['instance_score'].coords['individuals'].values:
                 data['instance.score'] = ds['instance_score'].sel(individuals='id_0').values
                 instance_scores_found = True
        # Check if 'score' exists in the original dataset and has the expected dimensions
        elif 'score' in ds.data_vars and 'time' in ds['score'].coords and 'individuals' in ds['score'].coords:
             # Ensure the individual exists before selecting
             if 'id_0' in ds['score'].coords['individuals'].values:
                data['instance.score'] = ds['score'].sel(individuals='id_0').values
                instance_scores_found = True

        if not instance_scores_found:
            data['instance.score'] = np.full(len(times), np.nan)


        # Explicitly select data for individual 'id_0' once before the keypoint loop
        individual_name_csv = "id_0"
        if individual_name_csv in individuals: # Check if 'id_0' is in the individuals list
            position_ind = position_da.sel(individuals=individual_name_csv).squeeze()
            confidence_ind = confidence_da.sel(individuals=individual_name_csv).squeeze()

            for kp in keypoints_csv: # Use keypoints_csv here
                # Add x, y columns for each keypoint and individual ('id_0')
                # Now we select only by keypoint and space from the already selected individual data
                if 'space' in position_ind.coords and 'keypoints' in position_ind.coords and kp in position_ind.coords['keypoints'].values:
                    if 'x' in position_ind.coords['space'].values:
                        try:
                            data[f'{kp}.x'] = position_ind.sel(keypoints=kp, space='x').values
                        except KeyError:
                             # This should not happen if the above checks pass, but as a fallback
                             data[f'{kp}.x'] = np.full(len(times), np.nan)

                    if 'y' in position_ind.coords['space'].values:
                         try:
                            data[f'{kp}.y'] = position_ind.sel(keypoints=kp, space='y').values
                         except KeyError:
                             # This should not happen if the above checks pass, but as a fallback
                             data[f'{kp}.y'] = np.full(len(times), np.nan)
                else:
                    data[f'{kp}.x'] = np.full(len(times), np.nan)
                    data[f'{kp}.y'] = np.full(len(times), np.nan)


                # Handle confidence data
                if 'keypoints' in confidence_ind.coords and kp in confidence_ind.coords['keypoints'].values:
                    try:
                        data[f'{kp}.score'] = confidence_ind.sel(keypoints=kp).values
                    except KeyError:
                         # This should not happen if the above checks pass, but as a fallback
                         data[f'{kp}.score'] = np.full(len(times), np.nan)
                else:
                    data[f'{kp}.score'] = np.full(len(times), np.nan)
        else:
            print(f"Warning: Individual '{individual_name_csv}' not found in interpolated dataset for {filename}. Skipping CSV creation for this file.")


        # Create the pandas DataFrame
        max_len = max((len(v) if isinstance(v, np.ndarray) else 0) for v in data.values())
        for k, v in data.items():
            if isinstance(v, np.ndarray) and len(v) < max_len:
                 # Pad with NaN if the array is shorter than the maximum length
                 data[k] = np.pad(v, (0, max_len - len(v)), 'constant', constant_values=np.nan)
            elif not isinstance(v, np.ndarray) and max_len > 0:
                 # Fill with the single value if it's not an array and max_len > 0
                 data[k] = np.full(max_len, v) if not (isinstance(v, float) and np.isnan(v)) else np.full(max_len, np.nan)
            elif not isinstance(v, np.ndarray) and max_len == 0:
                 # If max_len is 0, create an empty array
                 data[k] = np.array([])


        # Only create DataFrame and save CSV if data was collected for the individual
        if data and 'frame_idx' in data and len(data['frame_idx']) > 0:
            df = pd.DataFrame(data)

            # Define column order (adjusted for single individual 'id_0')
            column_order = ['track', 'frame_idx', 'instance.score']
            # Since we processed only 'id_0', the columns will be kp.x, kp.y, kp.score
            for kp in keypoints_csv:
                 column_order.append(f'{kp}.x')
                 column_order.append(f'{kp}.y')
                 column_order.append(f'{kp}.score')


            # Select and reorder columns
            existing_columns = [col for col in column_order if col in df.columns]
            df_ordered = df[existing_columns]


            # Save the DataFrame to a CSV file
            df_ordered.to_csv(output_csv_path, index=False)

            print(f"Successfully processed and saved interpolated CSV: {output_csv_filename}")
        else:
            print(f"No data collected for individual '{individual_name_csv}' in {filename}. Skipping CSV creation.")


    except Exception as e:
        print(f"Error processing {filename}: {e}")
        traceback.print_exc() # Print the traceback for the caught exception


# Create the summary DataFrame after the loop
summary_df = pd.DataFrame(summary_data)

# Calculate and add the percentage of interpolated frames
if not summary_df.empty: # Add a check to ensure summary_df is not empty
    summary_df['percent_NaNs_Before'] = (summary_df['NaNs_before'] / summary_df['total_frames']) * 100
    summary_df['percent_interpolated'] = (summary_df['interpolated_frames'] / summary_df['total_frames']) * 100
    summary_df['percent_non_interpolated'] = (summary_df['NaNs_after'] / summary_df['total_frames']) * 100
else:
    print("No data to calculate percentage.")

print("\nFinished processing all files.")

print("\n--- NaN Interpolation Summary ---")
display(summary_df)


#Visualize tracklets in all files
all_files = os.listdir(Analyses)

# Filter for the newly created interpolated CSV files
interpolated_csv_files = [f for f in all_files if f.endswith('_interpolated.csv')]

# Assuming a single individual "id_0" and focusing on the 'neck' keypoint for visualization
keypoint_to_visualize = "nose"


for filename in interpolated_csv_files:
    file_path = os.path.join(Analyses, filename)
    print(f"Visualizing tracklet for: {file_path}")

    try:
        # Load the interpolated CSV file into a pandas DataFrame
        df_interpolated = pd.read_csv(file_path)

        # Check if the necessary columns exist for the chosen keypoint and the frame_idx column
        x_col = f'{keypoint_to_visualize}.x'
        y_col = f'{keypoint_to_visualize}.y'

        if 'frame_idx' in df_interpolated.columns and x_col in df_interpolated.columns and y_col in df_interpolated.columns:

             # Extract the filename before '.slp' for the plot title
             # This regex pattern looks for ".predictions" or ".interpolated" and splits there.
             # Then it takes the first part and removes trailing dots or underscores.
             title_filename = filename.split('.predictions')[0].split('.interpolated')[0].rstrip('._')


             # Create a scatter plot for the trajectory
             fig, axs = plt.subplots( 1, 1,figsize=(4, 8.5)) # Increased figure size for better visualization

             # Use frame_idx as color for time progression
             plt.scatter(
                 df_interpolated[x_col],
                 df_interpolated[y_col],
                 s=3,
                 c=df_interpolated['frame_idx'],
                 cmap="viridis"
             )
             plt.title(f"Trajectory of {keypoint_to_visualize} - {title_filename}")
             plt.xlabel("x")
             plt.ylabel("y")
             plt.colorbar(label="Frame Index") # Label colorbar as Frame Index
             ax=plt.gca()
             ax.invert_yaxis() # Invert y-axis to match image coordinates
             plt.axis('equal') # Ensure equal scaling for x and y axes for a true representation of trajectory
             plt.grid(True) # Add grid for better readability

             plt.show()

        else:
            print(f"  Warning: Necessary columns ({x_col}, {y_col}, or frame_idx) not found in {filename}. Skipping visualization for this file.")

    except Exception as e:
        print(f"Error processing {filename} for visualization: {e}")
        traceback.print_exc() # Print the traceback for the caught exception

print("\nFinished generating tracklet visualizations.")
