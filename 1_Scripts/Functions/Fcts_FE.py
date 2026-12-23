import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
warnings.filterwarnings("ignore", message="ignoring keyword argument 'read_only'")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*The 'nopython' keyword.*")

from skimage import filters, graph, measure, morphology, segmentation
from natsort import natsorted
from skan import Skeleton, summarize
from IPython.display import display
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import binary_fill_holes, convolve, distance_transform_edt, gaussian_filter, label, mean as ndi_mean
import seaborn as sns
import pandas as pd
from ez_zarr import ome_zarr
import numpy as np
import itertools
import datetime
import anndata
import random
import math
import cv2
import os

from Functions.Fcts_Base import (find_staining_in_ABs, find_barcodes_with_condition, save_adata,
                                 _layout_file, get_plate_folder_hints, resolve_barcode_folders)
from Functions.Fcts_Plotting import load_img_mask_by_UID

# Disable pandas performance warnings
from warnings import simplefilter
simplefilter(action="ignore", category=pd.errors.PerformanceWarning)



"""
***
FEATURE EXTRACTION (MULTICYCLE COMPATIBLE)
***

Implements multi-round feature extraction for datasets where the OME-Zarr structure is:
  <plate>.zarr/<row>/<col>/<round>/...

Important note for ez_zarr:
- ez_zarr.import_plate(..., image_name="0") selects the image group within each well (often "0").
- For multiplexing cycles stored as "0", "1", ... image groups, each round must be imported
  separately with image_name=str(round) to access that data.

Assumptions:
- ROI table exists in segmentation_round (default 0)
- labels exist in segmentation_round (default 0)
- additional rounds can be missing labels and tables
- segmentation is identical across rounds

Strategy:
- morphology features: computed once from segmentation_round labels
- intensity features: computed per round and prefixed with R{round}__
- Pearson correlations: computed across all (round, stain) vectors (within + between rounds)
"""

# NOTE: This file is a direct copy of the former top-level Fcts_FE.py with only import paths updated.


def make_experiment(source, folder, layout_sheets = ["MediumLayout", "StainingLayout", "LineLayout", "OtherLayout"]):
    
    """
    Parses an experiment's plate layout Excel file and returns a nested dictionary of well metadata.

    For each plate (barcode), this function extracts all well information from several defined sheet types
    (e.g. MediumLayout, StainingLayout, etc.) within the first Excel file matching "Layout*.xlsx" under the source directory.
    The result is a dictionary: 
        {barcode: {well: [medium, staining, line, other]}}
    Only wells with information in *all* sheets are included (all-NaN wells are omitted, error if mixed NaN/values).

    Each barcode is also resolved to exactly one OME-Zarr folder in `folder`, using the
    optional 'Folder:' cells in the layout file (see resolve_barcode_folders). The
    resulting {barcode: folder} mapping is printed and returned; pass it on in place of
    the plain folder list so that no downstream step has to pair the two by order.

    Parameters:
    - source (str): Directory containing the Layout*.xlsx that describes the experiment.
    - folder (list of str): Candidate OME-Zarr folders, e.g. from find_zarr_dirs.
    - layout_sheets (list of str): Worksheet tabs to read, in the order their values are
      stored per well (default Medium, Staining, Line, Other).

    Returns:
    - result (dict): {barcode: {well: [medium, staining, line, other]}}
    - barcodes (list of str): Barcodes present in every sheet, naturally sorted.
    - folder_map (dict): {barcode: OME-Zarr folder path}
    """


    filename = _layout_file(source)

    def extract_sheet_plates(df):
        plates = {}
        nrows, ncols = df.shape
        i = 0
        while i < nrows:
            # 1. Find next barcode
            barcode = None
            for j in range(i, nrows):
                row = df.iloc[j, :]
                for k, v in enumerate(row):
                    if str(v).strip() == "Barcode:" and (k+1)<ncols:
                        candidate = str(row[k+1]).strip()
                        # An empty barcode cell is an unused plate block (the templates ship
                        # with one); skip it instead of creating a plate named "nan".
                        barcode = None if candidate.lower() in ("", "nan", "none", "nat") else candidate
                        i = j+1
                        break
                if barcode: break
            else:
                break

            # 2. Find header row with consecutive numbers (for columns)
            grid_start_col, head_row, n_cols_detected = None, None, None
            for j in range(i, min(i+10, nrows)):
                row = df.iloc[j, :]
                max_search = ncols-6  # don't overshoot end
                for window in range(max_search):
                    nums = []
                    for q in range(0,24):  # Can be less
                        cell = row[window+q] if window+q < ncols else None
                        try:
                            n = int(float(str(cell)))
                            nums.append(n)
                        except:
                            break
                    # Is this 1-24 (384well) or 1-12 (96well)?
                    if nums == list(range(1,25)):
                        grid_start_col, head_row, n_cols_detected = window, j, 24    # 384
                        break
                    elif nums == list(range(1,13)):
                        grid_start_col, head_row, n_cols_detected = window, j, 12    # 96
                        break
                if head_row is not None:
                    break
            if head_row is None:
                # A barcode with no detectable well grid below it drops the whole plate.
                # Say so: otherwise the plate silently disappears from the experiment.
                print(f"Warning: found barcode '{barcode}' but no 1-12 / 1-24 column header "
                      f"beneath it; this plate block is skipped.")
                i += 1
                continue

            # 3. Find well rows (A-P or A-H accordingly)
            if n_cols_detected == 24:
                expected_rows = 16
                allowed_labels = list("ABCDEFGHIJKLMNOP") # 384 wells
            elif n_cols_detected == 12:
                expected_rows = 8
                allowed_labels = list("ABCDEFGH") # 96 wells
            else:
                raise ValueError(f"Unrecognized plate format after barcode {barcode}")

            wells = []
            well_labels = []
            block_end = head_row + 1 + expected_rows
            for j in range(head_row+1, block_end):
                if j >= nrows: break
                row = df.iloc[j, :]
                if any(str(v).strip() == "Barcode:" for v in row):  # shorter block: the next plate starts here
                    block_end = j
                    break
                rlab = None
                for offset in [grid_start_col-1, grid_start_col-2, 2, 1]:
                    if 0 <= offset < ncols:
                        cell = row[offset]
                        if isinstance(cell, str) and len(cell.strip())==1 and cell.strip().isalpha():
                            rlab = cell.strip()
                            break
                if rlab and rlab in allowed_labels:
                    arr = list(row[grid_start_col:grid_start_col+n_cols_detected])
                    if len(arr) < n_cols_detected:
                        arr = arr + [np.nan]*(n_cols_detected-len(arr))
                    wells.append(arr)
                    well_labels.append(rlab)
            if wells:
                plates[barcode] = pd.DataFrame(
                    wells,
                    index=well_labels,
                    columns=[f"{i:02d}" for i in range(1, n_cols_detected+1)]
                )
            i = block_end  # the next plate may follow without a blank row
        return plates

    # 1. Parse plates for each sheet
    all_plates = {}
    for sheetname in layout_sheets:
        df = pd.read_excel(filename, sheet_name=sheetname, header=None)
        all_plates[sheetname] = extract_sheet_plates(df)

    # 2. Find barcodes present in all sheets
    barcodes = set(all_plates[layout_sheets[0]].keys())
    for others in layout_sheets[1:]:
        barcodes &= set(all_plates[others].keys())
    barcodes = natsorted(list(barcodes))

    # 3. Compose nested dict: barcode -> well -> list of values from all sheets
    result = {}
    for barcode in barcodes:
        dfs = [all_plates[s][barcode] for s in layout_sheets]
        result[barcode] = {}
        for row in dfs[0].index:
            for col in dfs[0].columns:
                well = f"{row}{col}"
                values = [df.at[row, col] if (row in df.index and col in df.columns) else np.nan for df in dfs]
                arr = np.array(values, dtype=object)
                if np.all(pd.isna(arr)):
                    continue
                if np.any(pd.isna(arr)) and not np.all(pd.isna(arr)):
                    raise ValueError(
                        f"Mixture of nan/values in {barcode} {well}: {values}. "
                        "Make sure all used wells have information across sheets."
                    )
                result[barcode][well] = values

    barcodes = list(result.keys())

    folder_map = resolve_barcode_folders(
        barcodes,
        folder,
        hints=get_plate_folder_hints(source, layout_sheets=layout_sheets),
    )

    display_experiment_setup(result, folder_map)

    return result, barcodes, folder_map


def display_experiment_setup(experiment, folder):
    """
    Display the experiment setup for each barcode.

    Parameters:
    - experiment (dict): Experiment setup dictionary.
    - folder (dict or list): {barcode: folder} mapping (preferred), or a folder list
      paired by position (legacy).
    """
    # Extract row and col names
    for i, barcode in enumerate(experiment.keys()):
        current_plate = experiment[barcode]
        rows = list(set([x[0] for x in current_plate.keys()]))

        cols = list(set([x[1:] for x in current_plate.keys()]))

        rows.sort(), cols.sort()
        # Use them to make DataFrame of the same size
        df_hm = pd.DataFrame(index = rows, columns = cols)

        # Fill up DataFrame with data
        for well in current_plate.keys():
            df_hm.loc[well[0], well[1:]] = current_plate[well]
        print("\n\nPlate-Barcode: %s"%barcode)
        print("Source folder: %s"%(folder[barcode] if isinstance(folder, dict) else folder[i]))
        display(df_hm)
    
    return None


def threshold_change(threshold, staining, new_threshold):
    """
    Update the threshold value for a specific staining.

    Parameters:
    - threshold (dict): Dictionary containing threshold information.
    - staining (str): Staining name to update the threshold.
    - new_threshold (int): New threshold value.
    """
    threshold[staining][2] = new_threshold

    return threshold

def apply_threshold_changes(thresholds_raw_by_round, thresholds_by_round, thresholds_to_change):
    """
    Apply multiple threshold updates from a dict like:
    {"R0__DAPI": 1000, "R0__KRT7": 500}

    Parameters:
    - thresholds_raw_by_round (dict): Raw threshold structure by round.
    - thresholds_by_round (dict): Simplified threshold structure by round.
    - thresholds_to_change (dict): Mapping of 'R{round}__{staining}' -> new threshold

    Returns:
    - thresholds_raw_by_round (dict)
    - thresholds_by_round (dict)
    """
    for key, new_threshold in thresholds_to_change.items():
        round_to_change_str, staining = key.split("__")
        round_to_change = int(round_to_change_str.replace("R", ""))

        thresholds_raw_by_round[round_to_change] = threshold_change(
            threshold=thresholds_raw_by_round[round_to_change],
            staining=staining,
            new_threshold=new_threshold,
        )

        thresholds_by_round[round_to_change] = {
            k: v[2] for k, v in thresholds_raw_by_round[round_to_change].items()
        }

    return thresholds_raw_by_round, thresholds_by_round


def get_max_inscribed_circle(image, radius_multiplier, value):
    """
    Get the largest inscribed circle in a binary image.

    Parameters:
    - image (numpy.ndarray): Binary image.
    - radius_multiplier (float): Multiplier for the circle radius.
    - value (int): Value assigned to the circle pixels.
    Derived from Lei Yang, https://gist.github.com/DIYer22/f82dc329b27c2766b21bec4a563703cc
    """
    
    # Binarise explicitly: a bool mask would make np.zeros_like() bool (so `value=255`
    # collapses to True and the ==255 touch test in define_center_touching_branches never
    # fires), and a uint16 label image with an id >= 256 would wrap to 0 under astype(uint8).
    binary = (np.asarray(image) != 0).astype(np.uint8)

    dist_map = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    _, radius, _, center = cv2.minMaxLoc(dist_map)

    # Create a mask with the same shape as the image
    mask_circle = np.zeros(binary.shape[:2], dtype=np.uint8)

    # Generate a circular mask using the center and radius*radius_multiplier
    y_range, x_range = np.ogrid[:binary.shape[0], :binary.shape[1]]
    mask_circle[(x_range - center[0])**2 + (y_range - center[1])**2 <= (radius*radius_multiplier)**2] = value
    
    return mask_circle, radius, center

 
def calculate_eucl_distance(x1, y1, x2, y2, spacing):
    """
    Calculate the Euclidean distance between two points.

    Parameters:
    - x1, y1, x2, y2 (integers): Coordinates of the two points.
    - spacing (float): Spacing factor, usually pixel size.
    """
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2) * spacing


def define_center_touching_branches(df, center_mask):
    """
    Define branches touching the center circle.

    Parameters:
    - df (pandas.DataFrame): DataFrame containing branch information.
    - center_mask (numpy.ndarray): Binary mask of the center circle.
    """
        
    # Get dilated circle mask to see which branches are touching it
    center_mask_dilated = cv2.dilate(center_mask.astype(np.uint8), np.ones((5, 5), np.uint8), iterations = 1)

    # Get src/dist coordinates of branches and check which ones are touching the circle
    touching = []

    for row in df.index:
        y_src = int(df.loc[row,"image-coord-src-0"])
        x_src = int(df.loc[row,"image-coord-src-1"])
        y_dist = int(df.loc[row,"image-coord-dst-0"])
        x_dist = int(df.loc[row,"image-coord-dst-1"])

        if (center_mask_dilated[y_src,x_src] == 255) | (center_mask_dilated[y_dist,x_dist] == 255):
            touching.append(1)

        else:
            touching.append(0)

    df["Touching"] = touching
    
    return df


def determine_skeleton_endpoints(skeleton_data, center, spacing):
    """
    Determine endpoints of skeleton branches based on their distance to the center circle.

    Parameters:
    - skeleton_data (pandas.DataFrame): DataFrame containing skeleton branch information.
    - center (tuple): Center coordinates.
    - spacing (float): Spacing factor. Usually the pixel size.
    """
    for row in skeleton_data.index:

        y_endpoint_src = skeleton_data.loc[row,"image-coord-src-0"]
        x_endpoint_src = skeleton_data.loc[row,"image-coord-src-1"]
        y_endpoint_dst = skeleton_data.loc[row,"image-coord-dst-0"]
        x_endpoint_dst = skeleton_data.loc[row,"image-coord-dst-1"]        

        # Calculate the Euclidean distance
        distance_src = calculate_eucl_distance(center[0], center[1], x_endpoint_src, y_endpoint_src, spacing)
        distance_dst = calculate_eucl_distance(center[0], center[1], x_endpoint_dst, y_endpoint_dst, spacing)

        skeleton_data.loc[row,"distance_src"] = distance_src
        skeleton_data.loc[row,"distance_dst"] = distance_dst

        # Check if src or dst distance is bigger, and set bigger distance as endpoint
        if distance_src < distance_dst:
            skeleton_data.loc[row,"endpoint-y"] = y_endpoint_dst
            skeleton_data.loc[row,"endpoint-x"] = x_endpoint_dst
        else:
            skeleton_data.loc[row,"endpoint-y"] = y_endpoint_src
            skeleton_data.loc[row,"endpoint-x"] = x_endpoint_src
            
    return skeleton_data


def find_adjacent_nonzero_pixel(pixel_coords, image):
    """
    Find adjacent non-zero pixel coordinates to a skeleton pixel.

    Parameters:
    - pixel_coords (tuple): Coordinates of the initial pixel.
    - image (numpy.ndarray): Binary image.
    """

    # Get the coordinates of the initial pixel
    y, x = pixel_coords

    # Check all adjacent pixels (vertical, horizontal, and diagonal)
    adjacent_coords = [
        (y-1, x), (y+1, x), (y, x-1), (y, x+1),
        (y-1, x-1), (y-1, x+1), (y+1, x-1), (y+1, x+1)
    ]

    # Iterate through the adjacent pixels
    for adj_y, adj_x in adjacent_coords:
        # Check if the adjacent pixel is within the image bounds and non-zero
        if (
            adj_y >= 0 and adj_y < image.shape[0] and
            adj_x >= 0 and adj_x < image.shape[1] and
            image[adj_y, adj_x] != 0
        ):
            endpoint = 0
            return adj_y, adj_x, endpoint

    # Return same start coordinates if no adjacent pixel found
    endpoint = 1
    return y, x , endpoint


def calculate_angle(pixel1_coords, pixel2_coords):
    """
    Calculate the angle between two pixels.

    Parameters:
    - pixel1_coords, pixel2_coords (tuple of integers): Coordinates of the two pixels (x/y).
    """

    # Get the x and y coordinates of the two pixels
    x1, y1 = pixel1_coords
    x2, y2 = pixel2_coords

    # Calculate the angle using arctan2
    angle = np.arctan2(y2 - y1, x2 - x1)

    # Convert the angle to degrees
    angle_degrees = np.degrees(angle)

    # Adjust the angle to be between 0 and 360 degrees
    angle_degrees = (angle_degrees + 360) % 360

    return angle_degrees


def calculate_endpoint(start_coords, angle_degrees, raw):
    """
    Calculate the point at which the branch will hit the segmentation mask given an angle as the input.
    
    Parameters:
    - start_coords (tuple): The x and y coordinates of the starting pixel.
    - angle_degrees (float): The angle in degrees that defines the direction of the line.
    - raw (numpy.ndarray): The raw image data.
    """

    # Get the x and y coordinates of the start pixel
    x_start, y_start = start_coords

    # Convert the angle from degrees to radians
    angle_radians = np.radians(angle_degrees)

    # Initialize the distance
    distance = 5

    # Iterate along the line defined by the angle until a non-zero pixel is encountered
    while True:
        # Calculate the x and y coordinates at the current distance
        x_current = x_start + distance * np.cos(angle_radians)
        y_current = y_start + distance * np.sin(angle_radians)

        # Round the coordinates to the nearest integers
        x_current = int(round(x_current))
        y_current = int(round(y_current))

        # Check if the current pixel is within the image bounds and non-zero
        if y_current <= 0 or x_current <= 0 or y_current >= raw.shape[0] or x_current >= raw.shape[1]:
            distance -= 5
            break

        if raw[y_current, x_current] == 0:
            distance -= 5
            break

        # Increment the distance
        distance += 5

    # Calculate the x and y coordinates of the endpoint
    x_endpoint = x_start + distance * np.cos(angle_radians)
    y_endpoint = y_start + distance * np.sin(angle_radians)

    # Round the coordinates to the nearest integers
    x_endpoint = int(round(x_endpoint))
    y_endpoint = int(round(y_endpoint))

    return x_endpoint, y_endpoint


def draw_line(image, start_coords, end_coords):
    """
    Draw a line on an image given the starting and ending coordinates.

    Parameters:
    - image (numpy.ndarray): The image to draw the line on.
    - start_coords (tuple): The x and y coordinates of the starting pixel.
    - end_coords (tuple): The x and y coordinates of the ending pixel.
    """

    # Create a copy of the image to draw the line on
    image_with_line = image.copy()

    # Extract the x and y coordinates of the start and end pixels
    x_start, y_start = start_coords
    x_end, y_end = end_coords

    # Compute the difference between the start and end coordinates
    dx = abs(x_end - x_start)
    dy = abs(y_end - y_start)

    # Determine the sign of the x and y directions
    sx = 1 if x_start < x_end else -1
    sy = 1 if y_start < y_end else -1

    # Initialize the error term and current coordinates
    error = dx - dy
    x = x_start
    y = y_start

    # Draw the line by setting the corresponding pixels
    while x != x_end or y != y_end:
        # Set the pixel at the current coordinates
        image_with_line[y, x] = 255

        # Compute the error term and update the coordinates
        error_2 = 2 * error
        if error_2 > -dy:
            error -= dy
            x += sx
        if error_2 < dx:
            error += dx
            y += sy

    # Set the endpoint pixel
    image_with_line[y_end, x_end] = 255

    return image_with_line



def skeleton_feats(images, row_data, OID, spacing, sigma_skeleton, radius_multiplier=0.5,
                   n_angle_determination=50, skeleton=None):
    """
    Extracts skeleton-based features from the binary mask image and updates the results dictionary.

    Parameters:
    - images (dict): Dictionary containing the binary mask under the key "Mask".
      The mask should be a 2D numpy array representing the segmented object.
    - row_data (dict): Dictionary to store extracted features. This dict is updated and returned.
    - OID (str): Object identifier, used for bookkeeping; not directly used in this function.
    - spacing (float): Physical pixel size to convert pixel distances to real units.
    - sigma_skeleton (float): Sigma for Gaussian blur prior to skeletonization.
    - radius_multiplier (float, optional): Multiplier applied to the max inscribed circle radius 
      for feature calculation. Default is 0.5.
    - n_angle_determination (int, optional): Number of pixels used to estimate the direction of
      each branch when elongating it to the mask border. Default is 50.
    - skeleton (tuple, optional): Output of extract_skeleton_features, if already computed.
    """
    if skeleton is None:
        skeleton = extract_skeleton_features(
            images["Mask"], spacing, sigma_skeleton, radius_multiplier, n_angle_determination)
    crypt_number, crypt_length_total, longest_crypt = skeleton[4:]
    row_data["crypt_count"] = crypt_number
    row_data["crypt_length_total"] = crypt_length_total
    row_data["crypt_length_max"] = longest_crypt
    return row_data


def _crypt_branches(skeleton, mask_circle):
    """Skeleton branches that count as crypts: no links between two forks, and no stems below a fork."""
    branches = summarize(Skeleton(skeleton), separator="-")
    branches = branches[branches["branch-type"] != 2]
    branches = define_center_touching_branches(branches, mask_circle)
    return branches[~((branches["branch-type"] == 1) & (branches["Touching"] == 1))]


def extract_skeleton_features(image, spacing, sigma_skeleton=3, radius_multiplier=0.5, n_angle_determination=50):
    """
    Extract skeleton features and optionally elongate the skeleton from a binary mask image.

    Parameters:
    - image (numpy.ndarray): 2D binary mask image (e.g., uint8 or bool) representing the segmented object.
    - spacing (float): Physical pixel spacing to convert pixel distances to real-world units.
    - sigma_skeleton (float, optional): Sigma for Gaussian blur before skeletonization to smooth the mask. Default is 3.
    - radius_multiplier (float, optional): Multiplier for radius when computing the maximum inscribed circle. Default is 0.5.
    - n_angle_determination (int, optional): Number of pixels used to determine the elongation angle of skeleton endpoints. Default is 50.
    """
    # Binarise, blur, then re-threshold. filters.gaussian rescales integer input by the
    # dtype range (a uint16 label mask of 0/1 peaks at ~1.5e-5) and skeletonize() binarises
    # with `!= 0`, so blurring without re-thresholding skeletonises a mask dilated by about
    # 4*sigma rather than a smoothed one - which swallows exactly the protrusions being measured.
    binary = np.asarray(image).astype(bool)
    blurred_image = filters.gaussian(binary.astype(float), sigma=sigma_skeleton)
    skeleton = morphology.skeletonize(blurred_image > 0.5, method="lee")
    mask_circle, radius, center = get_max_inscribed_circle(binary, radius_multiplier=radius_multiplier, value=255)
    skeleton[mask_circle.astype(bool)] = 0

    if np.sum(skeleton.astype(bool)) > 2:
        elongated_skeleton = np.copy(skeleton)
        skeleton_int = np.copy(skeleton)

        skeleton_data = _crypt_branches(skeleton, mask_circle)
        skeleton_data = determine_skeleton_endpoints(skeleton_data, center, spacing)

        for row in skeleton_data.index:
            y, x = int(skeleton_data.loc[row,"endpoint-y"]), int(skeleton_data.loc[row,"endpoint-x"])
            adj_y, adj_x = y, x
            for _ in range(n_angle_determination):
                skeleton_int[adj_y, adj_x] = 0
                adj_y, adj_x, _ = find_adjacent_nonzero_pixel((adj_y, adj_x), skeleton_int)
            deg = calculate_angle((adj_x, adj_y), (x, y))
            x_end, y_end = calculate_endpoint((x, y), deg, binary)
            skeleton_data.loc[row, "x_end"] = x_end
            skeleton_data.loc[row, "y_end"] = y_end
            elongated_skeleton = draw_line(elongated_skeleton, (x, y), (x_end, y_end))

        # Re-calculate features after elongation
        skeleton_data = _crypt_branches(elongated_skeleton, mask_circle)
        crypt_number = len(skeleton_data)
        crypt_length_total = np.sum(skeleton_data["branch-distance"]) * spacing if crypt_number > 0 else 0
        longest_crypt = np.max(skeleton_data["branch-distance"]) * spacing if crypt_number > 0 else 0

        return elongated_skeleton, mask_circle, radius, center, crypt_number, crypt_length_total, longest_crypt

    return skeleton, mask_circle, radius, center, 0, 0, 0


def _above_background(img, background):
    """Pixel values (flat) above the median of the background pixels, and the background noise (robust SD)."""
    level = np.median(background)
    return img.ravel().astype(float) - level, 1.4826 * np.median(np.abs(background - level))


def _contrast(a, b, noise):
    """Compare two regions as (a - b) / (a + b), from -1 to 1; 0 if both are within the noise."""
    a, b = max(a, 0), max(b, 0)
    return (a - b) / (a + b) if max(a, b) > noise else 0.0


def trace_crypts(mask, skeleton, spacing, min_length=5):
    """
    Give every crypt pixel its distance from the crypt tip, measured along the crypt.

    Each crypt of the skeleton is followed from its tip to the neck, where it enters the largest
    circle that fits into the organoid. Every mask pixel belongs to the closest point of these
    lines, so the whole crypt width is covered and bent crypts are measured along the bend. Crypts
    that share a stem below a fork both include the stem.

    Parameters:
    - mask (numpy.ndarray): Binary mask of one organoid.
    - skeleton (tuple): Output of extract_skeleton_features for this mask.
    - spacing (float): Pixel size (um).
    - min_length (float): Crypts that protrude less than this from the circle (um) are skipped, so
      there can be fewer crypts than crypt_count.

    Returns:
    - crypts (list of dict): One per crypt, with "length" (um, tip to neck), "pixels" (flat pixel
      indices into the mask), "distance" (um from the tip, one per pixel) and "width" (um, one per
      um from the tip to the neck, NaN where no pixel is): the diameter of the largest circle that
      fits into the organoid at this place.
    """
    lines, mask_circle, radius, center, crypt_number = skeleton[:5]
    if crypt_number == 0:
        return []
    mask = np.asarray(mask).astype(bool)
    lines = lines.astype(bool)
    components = measure.label(lines, connectivity=2)
    n_neighbors = convolve(lines.astype(int), np.ones((3, 3), int), mode="constant") - 1
    y, x = np.nonzero(lines)
    from_center = np.full(mask.shape, np.inf)
    from_center[y, x] = np.hypot(y - center[1], x - center[0])  # center is (x, y)

    # Follow each crypt from the tip to the neck
    axes = []
    for _, branch in _crypt_branches(lines, mask_circle).iterrows():
        ends = [(int(branch[f"image-coord-{e}-0"]), int(branch[f"image-coord-{e}-1"])) for e in ("src", "dst")]
        # The tip is the free end; if both are free, the one further away from the center
        tip = max(ends, key=lambda p: (n_neighbors[p] == 1, from_center[p]))
        component = components == components[tip]
        inner_end = np.unravel_index(np.argmin(np.where(component, from_center, np.inf)), mask.shape)
        path, _ = graph.route_through_array(np.where(component, 1, -1), tip, inner_end)
        path = np.array(path)
        inside = from_center[path[:, 0], path[:, 1]] < radius
        if inside.any():
            path = path[:np.argmax(inside) + 1]
        distance = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))] * spacing
        if distance[-1] >= min_length:
            axes.append((np.ravel_multi_index(path.T, mask.shape), distance))
    if not axes:
        return []

    # Closest line point of every pixel. Pixels much further away than the crypt is wide belong to
    # the body, and so do pixels whose closest point is the neck itself (they lie behind it).
    off_axis = np.ones(mask.size, dtype=bool)
    off_axis[np.concatenate([a for a, _ in axes])] = False
    to_axis, nearest = distance_transform_edt(off_axis.reshape(mask.shape), return_indices=True)
    pixels = np.flatnonzero(mask)
    nearest = np.ravel_multi_index(nearest, mask.shape).ravel()[pixels]
    to_axis = to_axis.ravel()[pixels]
    half_width = distance_transform_edt(mask).ravel()

    crypts = []
    for axis, distance in axes:
        # The width drops to 0 at the end of the tip, so use at least the median width
        width, position = np.full((2, mask.size), np.nan)
        width[axis] = np.maximum(half_width[axis], np.median(half_width[axis]))
        position[axis[:-1]] = distance[:-1]
        keep = to_axis <= 1.2 * width[nearest]
        keep &= np.isfinite(position[nearest])
        along = position[nearest[keep]]
        # The largest value across the crypt, because the skeleton is not always exactly in its middle
        widths = pd.Series(2 * spacing * half_width[pixels[keep]]).groupby(along.astype(int)).max()
        crypts.append({"length": distance[-1], "pixels": pixels[keep], "distance": along,
                       "width": widths.reindex(range(int(distance[-1]) + 1)).to_numpy()})
    return crypts


def crypt_width_features(crypts):
    """
    Width of the crypts (um), averaged over the crypts of an organoid; NaN without crypts.

    `crypt_width_middle` is the median width of the middle third of a crypt. `crypt_width_neck` is
    the smallest width in the third next to the body, so it finds a constriction also if it is not
    exactly where the crypt meets the inscribed circle. `crypt_width_ratio` is middle / neck: about
    1 for a tube, above 1 for a swollen crypt with a narrow neck, below 1 if it widens to the body.

    Parameters:
    - crypts (list of dict): Output of trace_crypts.
    """
    middle, neck = [], []
    for crypt in crypts:
        _, mid, base = np.array_split(crypt["width"], 3)
        if np.isfinite(mid).any() and np.isfinite(base).any():
            middle.append(np.nanmedian(mid))
            neck.append(np.nanmin(base))
    ratio = np.divide(middle, neck)
    return {f"crypt_width_{name}": float(np.mean(v)) if len(v) else np.nan
            for name, v in [("middle", middle), ("neck", neck), ("ratio", ratio)]}


def crypt_intensity_features(img, mask, crypts, background, staining, spacing, tip_zone=30, step=5,
                             peak_blur=5):
    """
    Measure one staining along the crypts of an organoid, over the full crypt width.

    Intensities are above the local background. Each crypt is measured on its own and counts
    equally. Two regions are compared as (A - B) / (A + B): 1 = only in A, 0 = equal, -1 = only in
    B. Unlike a ratio, this stays finite if a staining is absent from one region. It is 0 if both
    regions are within the noise of the background.

    The peak is an area rather than a pixel: the staining is blurred (Gaussian), and the peak area
    is the connected part of the crypt around the blurred maximum that reaches at least half of it.
    Its distance is the mean distance of its pixels from the tip, weighted by the blurred staining.
    A uniform staining has no distinct peak, so its area is the whole crypt and the distance about
    half of the crypt length.

    Parameters:
    - img (numpy.ndarray): Image of the staining, same shape as the mask.
    - mask (numpy.ndarray): Binary mask of the organoid.
    - crypts (list of dict): Output of trace_crypts.
    - background (numpy.ndarray): Pixel values of the staining outside all segmented objects.
    - staining (str): Prefix of the feature names, e.g. "R0__KRT7".
    - spacing (float): Pixel size (um).
    - tip_zone (float): Length of the tip zone (um).
    - step (float): Step size of the profiles (um).
    - peak_blur (float): Sigma of the Gaussian blur used to find the peak (um).

    Returns:
    - features (dict): Five features, all NaN if the organoid has no crypt or no background pixels.
    - profiles (list of numpy.ndarray): Mean intensity per distance step, one array per crypt.
    """
    names = ["mean_crypt", "mean_crypt_tip", "crypt_tip_vs_rest", "crypt_vs_body", "crypt_peak_distance"]
    features = {f"{staining}_{n}": np.nan for n in names}
    if not crypts or background.size == 0:
        return features, [np.full(len(_profile_pixels(c, step)), np.nan) for c in crypts]

    values, noise = _above_background(img, background)

    # Blur only over organoid pixels, so that the dark surroundings do not lower the tip and the rim
    body = mask.astype(bool).ravel()
    weight = body.reshape(mask.shape).astype(float)
    blurred = filters.gaussian(values.reshape(mask.shape) * weight, sigma=peak_blur / spacing, preserve_range=True)
    blurred = (blurred / np.maximum(filters.gaussian(weight, sigma=peak_blur / spacing), 1e-6)).ravel()

    means, tips, tip_vs_rest, peaks, profiles = [], [], [], [], []
    for crypt in crypts:
        v, d = values[crypt["pixels"]], crypt["distance"]
        body[crypt["pixels"]] = False
        in_tip = d < tip_zone
        means.append(v.mean())
        tips.append(v[in_tip].mean())
        if crypt["length"] > tip_zone and not in_tip.all():
            tip_vs_rest.append(_contrast(tips[-1], v[~in_tip].mean(), noise))

        n = _profile_pixels(crypt, step)
        with np.errstate(invalid="ignore"):
            profile = np.bincount((d // step).astype(int), weights=v, minlength=len(n)) / n
        profiles.append(profile)

        b = blurred[crypt["pixels"]]
        if b.max() > noise:
            high = np.zeros(mask.shape, dtype=bool)
            high.ravel()[crypt["pixels"][b >= b.max() / 2]] = True
            areas = label(high, structure=np.ones((3, 3)))[0].ravel()[crypt["pixels"]]
            in_peak = areas == areas[b.argmax()]
            peaks.append(np.average(d[in_peak], weights=b[in_peak]))

    results = [np.mean(means), np.mean(tips), np.mean(tip_vs_rest) if tip_vs_rest else np.nan,
               _contrast(np.mean(means), values[body].mean(), noise) if body.any() else np.nan,
               np.mean(peaks) if peaks else np.nan]
    features.update({f"{staining}_{n}": float(r) for n, r in zip(names, results)})
    return features, profiles


def _profile_pixels(crypt, step):
    """Number of pixels in each distance step of a crypt, starting at the tip."""
    return np.bincount((crypt["distance"] // step).astype(int))


def edge_distance(mask, spacing):
    """Distance (um) of every pixel from the outer edge of the organoid; holes in the mask are no edge."""
    return distance_transform_edt(binary_fill_holes(mask)) * spacing


def edge_intensity_features(img, mask, depth, background, staining, edge_zone=15, step=5):
    """
    Measure how one staining is distributed between the edge and the center of the organoid.

    Intensities are above the local background. In a maximum intensity projection, the cells above and
    below the center are projected onto it, so a marker of all outer cells gives a flat profile rather
    than a bright edge. The features describe the projected image, not the position in 3D.

    - `_mean_edge`: mean intensity in the edge zone. In organoids less than 2 x edge_zone deep, the
      zone is the outer half of the depth, so that every organoid has an edge and a center.
    - `_edge_vs_center`: edge zone (A) and the rest (B) compared as (A - B) / (A + B): 1 = only at
      the edge, 0 = equal or both within the noise, -1 = only in the center.
    - `_relative_depth`: mean distance of the staining from the edge (weighted by intensity) / mean
      distance of all organoid pixels. 1 = even or absent, below 1 = towards the edge, above 1 =
      towards the center. Does not depend on edge_zone or the size of the organoid.

    Parameters:
    - img (numpy.ndarray): Image of the staining, same shape as the mask.
    - mask (numpy.ndarray): Binary mask of the organoid.
    - depth (numpy.ndarray): Output of edge_distance for this mask.
    - background (numpy.ndarray): Pixel values of the staining outside all segmented objects.
    - staining (str): Prefix of the feature names, e.g. "R0__KRT7".
    - edge_zone (float): Width of the edge zone (um).
    - step (float): Step size of the profile (um).

    Returns:
    - features (dict): Three features, NaN without background pixels.
    - profile (numpy.ndarray): Mean intensity per distance step, starting at the edge.
    """
    inside = mask.astype(bool).ravel()
    d = depth.ravel()[inside]
    bins = (d // step).astype(int)
    names = ["mean_edge", "edge_vs_center", "relative_depth"]
    if background.size == 0:
        return {f"{staining}_{n}": np.nan for n in names}, np.full(bins.max() + 1, np.nan)

    values, noise = _above_background(img, background)
    v = values[inside]
    in_edge = d <= min(edge_zone, d.max() / 2)
    edge, center = (v[m].mean() if m.any() else v.mean() for m in (in_edge, ~in_edge))
    n = np.bincount(bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        profile = np.bincount(bins, weights=v) / n
    # Weighted by the profile instead of single pixels, whose noise would look like an even staining
    weight = np.clip(profile, 0, None)[bins]
    stained = max(edge, center) > noise and weight.any()
    results = [edge, _contrast(edge, center, noise),
               np.average(d, weights=weight) / d.mean() if stained else 1.0]
    return {f"{staining}_{n}": float(r) for n, r in zip(names, results)}, profile


def resolve_double_positive_pairs(pairs, stainings, mixes, rounds):
    """
    Check the staining pairs for double_positive_features, or list all of them.

    Parameters:
    - pairs (None, "all" or list): None: no pairs. "all": every pair imaged together in one antibody
      mix. A list of pairs, e.g. [("R0__KI67", "R0__OLFM4")]: only these.
    - stainings (dict): Output of get_stainings.
    - mixes (iterable): Antibody mixes used in the experiment.
    - rounds (list of int): Extracted rounds.

    Returns:
    - pairs (list of tuple)
    """
    if pairs is None:
        return []
    per_mix = [sorted(f"R{r}__{s}" for r in rounds for s in get_stains_for_round(stainings, mix, r) if s)
               for mix in mixes]
    together = natsorted({pair for stains in per_mix for pair in itertools.combinations(stains, 2)})
    if isinstance(pairs, str):
        if pairs != "all":
            raise ValueError(f"double_positive_pairs must be None, 'all' or a list of pairs, got {pairs!r}.")
        return together
    pairs = [tuple(p) for p in pairs]
    wrong = [p for p in pairs if len(p) != 2 or tuple(sorted(p)) not in together]
    if wrong:
        raise ValueError(f"double_positive_pairs: {wrong} not imaged together in any antibody mix and extracted round. "
                         f"Available pairs: {together}")
    return pairs


def double_positive_features(positive, pairs, spacing):
    """
    Area that is positive for two stainings, using the same thresholds as the other features.

    In a maximum intensity projection, two markers also overlap if they lie in different cells above
    each other, so the overlap is an upper limit for true double-positive tissue.

    - `A--B_area_T_both` (um^2) and `A--B_area_T_both_ratio` (share of the organoid area)
    - `A_share_in_B`: share of the A-positive area that is also B-positive, and `B_share_in_A`.
      Compare with `B_area_T_ratio`: if equal, the overlap is what independent stainings would give.
      NaN if nothing is A-positive.

    Parameters:
    - positive (dict): {staining: boolean array, one value per organoid pixel}.
    - pairs (list of tuple): Staining pairs; pairs not imaged in this organoid are skipped.
    - spacing (float): Pixel size (um).
    """
    features = {}
    for a, b in pairs:
        if a not in positive or b not in positive:
            continue
        both = np.count_nonzero(positive[a] & positive[b])
        features[f"{a}--{b}_area_T_both"] = both * float(spacing) ** 2
        features[f"{a}--{b}_area_T_both_ratio"] = both / positive[a].size
        for x, y in [(a, b), (b, a)]:
            n = np.count_nonzero(positive[x])
            features[f"{x}_share_in_{y}"] = both / n if n else np.nan
    return features


def focus_regions(mask, depth, spacing):
    """
    Weights and pixels for focus_score that are the same for all stainings of an organoid.

    Pixels closer than 6 um to the edge are left out (but at most the outer half of the depth), since
    the blurred image is one-sided there.
    """
    mask = mask.astype(bool)
    sigmas = [max(1 / spacing, 1) * k for k in (1, 2, 4, 8)]  # 1 to 8 um, at least 1 px
    weights = [np.maximum(gaussian_filter(mask.astype(np.float32), s), 1e-3) for s in sigmas]
    return mask, depth > min(6, depth[mask].max() / 2), sigmas, weights


def focus_score(img, regions):
    """
    Sharpness of one staining in an organoid: contrast of fine (1-2 um) relative to coarse (4-8 um)
    structures. Lower = more blurred.

    As a ratio within the same pixels, it does not depend on brightness or background, but it does
    depend on the pattern of the staining: compare organoids only within one staining. The contrast
    from pixel noise is estimated from the image and subtracted, otherwise dim organoids would look
    sharp. In a maximum intensity projection, a sharp plane hides blurred ones, so a low score means
    that no plane was in focus (or that the tissue scatters strongly).

    Parameters:
    - img (numpy.ndarray): Image of the staining, same shape as the mask.
    - regions (tuple): Output of focus_regions.

    Returns:
    - score (float): NaN if the coarse structures do not stand out from the noise.
    """
    mask, region, sigmas, weights = regions
    img = np.where(mask, img, 0).astype(np.float32)
    blurred = [gaussian_filter(img, s) / w for s, w in zip(sigmas, weights)]
    # Variance of white noise, from a filter that cancels smooth structures (Immerkaer, 1996)
    filtered = convolve(img, np.outer([1, -2, 1], [1, -2, 1]).astype(np.float32))[region]
    noise = (1.4826 * np.median(np.abs(filtered)) / 6) ** 2

    def contrast(i, j):
        """Variance of the difference between two blurs, with and without its share from noise."""
        a, b = sigmas[i] ** 2, sigmas[j] ** 2
        from_noise = noise / (4 * np.pi) * (1 / a + 1 / b - 4 / (a + b))
        return np.var((blurred[i] - blurred[j])[region]) - from_noise, from_noise

    (fine, _), (coarse, coarse_noise) = contrast(0, 1), contrast(2, 3)
    return float(np.sqrt(max(fine, 0) / coarse)) if coarse > 2 * coarse_noise and coarse > 0 else np.nan


def pad_to_aspect_ratio(image, target_aspect_ratio = 1.0):
    """
    Pad a 2D image with black pixels to achieve a target aspect ratio without distortion.

    Parameters:
    - image (numpy.ndarray): 2D array representing a grayscale or binary image.
    - target_aspect_ratio (float, optional): Desired width-to-height ratio for the output image.
      Default is 1.0 (square).
    """
    height, width = image.shape
    current_aspect = width / height

    if np.isclose(current_aspect, target_aspect_ratio):
        return image

    if current_aspect < target_aspect_ratio:
        # Pad width
        new_width = int(np.ceil(target_aspect_ratio * height))
        pad_total = new_width - width
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        padded_image = np.pad(image, ((0, 0), (pad_left, pad_right)), mode='constant', constant_values=0)
    else:
        # Pad height
        new_height = int(np.ceil(width / target_aspect_ratio))
        pad_total = new_height - height
        pad_top = pad_total // 2
        pad_bottom = pad_total - pad_top
        padded_image = np.pad(image, ((pad_top, pad_bottom), (0, 0)), mode='constant', constant_values=0)

    return padded_image


def _staining_in_well(staining, stainings, experiment_setup, bc, well):
    """Return True if staining ('R#__MARKER') is imaged in the antibody mix of this well."""
    round_str, marker = staining.split("__", 1)
    return marker in get_stains_for_round(stainings, experiment_setup[bc][well][1], round_str[1:])


def test_skeletonization(barcodes, stainings, experiment_setup, ome_zarrs_dict, ome_zarr_df, table_name, label_name, pyramid_level=0,
                        n=5, seed=0, sigma_skeleton=3, n_angle_determination=50, radius_multiplier=0.5,
                        segmentation_round=0, staining=None, staining_cmap="magma", staining_range=None):
    """
    Test the skeletonization process on a set of randomly seletected organoid masks and generate visualizations.

    Parameters:
    - barcodes (list): List of barcode information. Needs to have same length and order as folder list.
    - ome_zarrs_dict (dict): Dictionary of OME-Zarr wrappers with barcode as keys.
    - ome_zarrs_df (pandas.DataFrame): Grouped DataFrame of organoid information.
    - spacing (float): Spacing parameter. Usually the pixel size.
    - table_name (str): Table name which contains organoid ROIs.
    - label_name (str): Label name which contains the organoid masks.
    - n (int): Number of masks to sample per plate.
    - seed (int): Seed for randomization.
    - sigma_skeleton (int): Sigma parameter for gaussian blurring before skeletonization.
    - n_angle_determination (int): Number of pixels used to determine angles of skeleton endpoints.
    - radius_multiplier (float): Multiplier for the radius in max inscribed circle calculation. The lower the multiplier, the more sensitive the algorithm for smaller crypts.
    - staining (str or None): Staining to show below each mask with the crypt skeleton, the crypt-free circle
      and the organoid outline drawn on top, formatted as 'R#__MARKER' (e.g. 'R0__DAPI'). The staining is
      shown inside the organoid mask only. Only organoids from wells imaged for this staining are sampled.
      None shows the masks only.
    - staining_cmap (str): Colormap for the staining. The overlays are cyan, green and white, so a colormap
      without those hues (e.g. 'magma', 'inferno') keeps them visible.
    - staining_range (list or None): [min, max] intensity range for the staining. None uses the 1st and
      99th percentile inside each organoid, which is not comparable between organoids.
    """
    if staining is not None:
        available = natsorted({
            f"R{round_id}__{stain}"
            for mix in stainings.values() if isinstance(mix, dict)
            for round_id, stains in mix.items()
            for stain in stains if stain
        })
        if not available:
            raise ValueError("Showing a staining needs a round-aware StainingLayout (with a 'Round' column).")
        if staining not in available:
            raise ValueError(f"staining '{staining}' not found in any antibody mix. "
                             f"Expected 'R#__MARKER', available: {available}")
        if staining_range is not None and not staining_range[0] < staining_range[1]:
            raise ValueError(f"staining_range must be [min, max] with min < max, got {staining_range}.")
        plt.get_cmap(staining_cmap) # Fail on an unknown colormap before any image is loaded

    random.seed(seed)
    for barcode in barcodes:
        masks_lst = ome_zarr_df[ome_zarr_df["Barcode"] == barcode]["UID"].tolist()
        if staining is not None:
            masks_lst = [uid for uid in masks_lst
                         if _staining_in_well(staining, stainings, experiment_setup, *uid.rsplit("-", 2)[:2])]
            if not masks_lst:
                print(f"{barcode}: no well contains staining '{staining}', skipping plate.")
                continue
        sampled_masks = {}
        n_attempts = 0
        while len(sampled_masks) < n and n_attempts < 5*n:
            mask_candidate = random.choice(masks_lst)
            bc, well, _ = mask_candidate.rsplit("-", 2)
            stain0 = first_stain_for_round(stainings, experiment_setup[bc][well][1], segmentation_round)
            if stain0 is None:
                n_attempts += 1
                continue
            staining_dummy = f"R{segmentation_round}__{stain0}"
            try:
                stain_img, mask_img = load_img_mask_by_UID(mask_candidate, stainings, experiment_setup, ome_zarrs_dict, table_name,
                                                           label_name, pyramid_level, staining or staining_dummy,
                                                           segmentation_round=segmentation_round)
            except KeyError:
                # The round of the selected staining is not necessarily imaged in every well
                if staining is None:
                    raise
                n_attempts += 1
                continue
            if np.max(measure.label(mask_img.astype(bool))) == 1:
                if mask_candidate not in sampled_masks:
                    sampled_masks[mask_candidate] = (stain_img, mask_img)
            n_attempts += 1

        well_names = ome_zarrs_dict[barcode].get_names()
        ncols = max(len(sampled_masks), 1)
        nrows = 1 if staining is None else 2
        fig, axarr = plt.subplots(nrows, ncols, figsize=(5*ncols, 1.5 + 6*nrows), squeeze=False, layout="constrained")
        if staining is None:
            plt.suptitle(barcode, fontsize=20)
        else:
            plt.suptitle(f"{barcode} - {staining}\ncyan: crypt skeleton, green: crypt-free circle, white: organoid outline",
                         fontsize=20)

        for i, (mask, (stain_img, image)) in enumerate(sampled_masks.items()):
            bc, well_id, obj_id = mask.rsplit("-", 2)
            spacing = ome_zarrs_dict[barcode][well_names.index(well_id)].get_scale(pyramid_level)[-1]
            # Binarise before narrowing the dtype: astype(uint8) on a uint16 label image
            # wraps ids that are multiples of 256 to 0, blanking those objects.
            image = (np.asarray(image) != 0).astype(np.uint8) * 255
            skeleton, mask_circle, radius, center, crypt_count, crypt_length_total, longest_crypt = \
                extract_skeleton_features(image, spacing, sigma_skeleton, radius_multiplier, n_angle_determination)
            widths = crypt_width_features(trace_crypts(
                image, (skeleton, mask_circle, radius, center, crypt_count, crypt_length_total, longest_crypt), spacing))
            width = (f"{widths['crypt_width_neck']:.0f} / {widths['crypt_width_middle']:.0f} µm"
                     if np.isfinite(widths["crypt_width_neck"]) else "-")
            image_plot = np.copy(image)
            image_plot[skeleton.astype(bool)] = 0
            img_plot = cv2.circle(image_plot, tuple(center), int(radius*radius_multiplier), 0) # Draw max inscribed circle
            img_plot = pad_to_aspect_ratio(img_plot)
            ax = axarr[0, i]
            ax.imshow(img_plot, cmap=plt.cm.gray)
            ax.set_axis_off()
            ax.set_title(
                f"{well_id} - {obj_id}\nNumber of crypts: {crypt_count}\nCrypt length: {int(crypt_length_total)} µm\nLongest crypt: {int(longest_crypt)} µm\n"
                f"Crypt width (neck / middle): {width}",
                fontsize=12)

            if staining is not None:
                # Lines ~1/250 of the crop wide, i.e. about 2 screen pixels on a 5 inch panel at any organoid size
                thickness = max(1, int(round(max(image.shape) / 250)))
                crypts = cv2.dilate(skeleton.astype(np.uint8), np.ones((thickness, thickness), np.uint8))
                circle = cv2.circle(np.zeros_like(image), tuple(center), int(radius*radius_multiplier), 1, thickness)
                # Outline as a ring just outside the mask, where the staining is zero, so it never covers stained pixels
                outline = cv2.dilate(image, np.ones((2*thickness + 1, 2*thickness + 1), np.uint8)) & ~image
                if staining_range is None:
                    # Leave out the edge pixels, which mix in background at higher pyramid levels
                    inner = cv2.erode(image, np.ones((3, 3), np.uint8)).astype(bool)
                    vmin, vmax = np.percentile(stain_img[inner if inner.any() else image.astype(bool)], [1, 99])
                else:
                    vmin, vmax = staining_range
                ax = axarr[1, i]
                ax.imshow(pad_to_aspect_ratio(stain_img), cmap=staining_cmap, vmin=vmin, vmax=vmax)
                for layer, color in [(outline, "white"), (circle, "lime"), (crypts, "cyan")]:
                    layer = pad_to_aspect_ratio(layer.astype(np.uint8))
                    ax.imshow(np.ma.masked_where(layer == 0, layer), cmap=ListedColormap([color]), interpolation="nearest")
                ax.set_axis_off()

        for ax in axarr[:, len(sampled_masks):].ravel():
            ax.set_axis_off()
        plt.show()



def get_border_fraction(mask, row_data, OID):
    """
    Calculate the largest fraction of an object that has a straight edge.

    Parameters:
    - mask (ndarray): Binary mask representing the segmented object.
    - row_data (dict): Dictionary to store the calculated features.
    - OID (str): Object ID (for API consistency).

    Returns:
    - row_data (dict): Updated with straight edge features.
    """
    # Ensure binary mask
    mask = mask > 0

    # Get object bounding box in mask
    indices = np.argwhere(mask)
    if indices.size == 0:
        # Empty mask: set features to zero and return
        row_data["StraightEdge_longest"] = 0
        row_data["StraightEdge_longest_fraction"] = 0
        return row_data

    y_min, x_min = indices.min(axis=0)
    y_max, x_max = indices.max(axis=0)

    # Compute straight edge lengths for bounding box edges
    v_left = np.sum(mask[:, x_min])
    v_right = np.sum(mask[:, x_max])
    h_top = np.sum(mask[y_min, :])
    h_bottom = np.sum(mask[y_max, :])

    # Candidate max straight edge length (in pixels)
    max_length = max(v_left, v_right, h_top, h_bottom)

    # Normalize by respective dimension lengths to get fraction
    # (of the object, not of the padded crop)
    height, width = y_max - y_min + 1, x_max - x_min + 1
    fractions = [v_left / height, v_right / height, h_top / width, h_bottom / width]
    max_fraction = max(fractions)

    # Store in row_data dict
    row_data["StraightEdge_longest"] = max_length
    row_data["StraightEdge_longest_fraction"] = max_fraction

    return row_data


def shape_calc_mask(mask, row_data, OID, spacing, include_moments: bool = True):
    """
    Calculate various shape features for a segmented object.

    Parameters:
    - mask (numpy.ndarray): Binary mask representing the segmented object.
    - row_data (dict): Dictionary to store the calculated features.
    - OID (str): Object ID (kept for API consistency).
    - spacing (float): Pixel spacing.
    - include_moments (bool): If False, do not compute regionprops 'moments' (saves time + columns).

    Returns:
    - row_data (dict): Updated with shape features.
    """

    # Define properties to calculate
    features = [
        'area',
        'area_bbox',
        'area_convex',
        'axis_major_length',
        'axis_minor_length',
        'centroid',
        'eccentricity',
        'equivalent_diameter_area',
        'extent',
        'feret_diameter_max',
        'perimeter',
        'solidity',
    ]
    if include_moments:
        features.append('moments')

    # Compute region properties table (returns dict of arrays)
    props = measure.regionprops_table(
        mask.astype(np.uint8),
        properties=tuple(features),
        spacing=(spacing, spacing),
        cache=True,
    )

    # Convert to DataFrame for easier access
    df_props = pd.DataFrame(props, index=[OID])

    # Update row_data dictionary with all returned features
    for col in df_props.columns:
        row_data[col] = df_props.at[OID, col]

    # Calculate additional features safely
    perimeter = row_data.get("perimeter", np.nan)
    area = row_data.get("area", np.nan)
    axis_major = row_data.get("axis_major_length", np.nan)
    axis_minor = row_data.get("axis_minor_length", np.nan)
    equiv_diameter = row_data.get("equivalent_diameter_area", np.nan)

    # Circularity: avoid division by zero
    if np.isfinite(perimeter) and perimeter > 0 and np.isfinite(area):
        row_data["circularity"] = 4 * math.pi * (area / (perimeter ** 2))
    else:
        row_data["circularity"] = np.nan

    # Axis ratio: minor/major lengths
    if np.isfinite(axis_minor) and np.isfinite(axis_major) and axis_major != 0:
        row_data["AxisRatio"] = axis_minor / axis_major
    else:
        row_data["AxisRatio"] = np.nan

    # Aspect ratio equivalent diameter
    if np.isfinite(axis_major) and np.isfinite(equiv_diameter) and equiv_diameter != 0:
        row_data["aspectRatio_equivalentDiameter"] = axis_major / equiv_diameter
    else:
        row_data["aspectRatio_equivalentDiameter"] = np.nan

    return row_data



def channel_mask_feat_calc(mask, mask_channel, staining, row_data, OID, spacing):
    """
    Calculate staining features related to the whole segmentation mask of an object.

    Parameters:
    - mask (numpy.ndarray): Binary mask representing the segmented object.
    - mask_channel (numpy.ndarray): Binary mask for the specific staining channel.
    - staining (str): Name of the staining channel.
    - row_data (dict): Row dictionary to update with calculated features.
    - OID (str): Object ID (not used here but kept for API consistency).
    - spacing (float): Pixel spacing.

    Returns:
    - row_data (dict): Updated with new features.
    """
    # Only calculate features if mask_channel contains any positive pixel
    if np.max(mask_channel.astype(np.uint8)) > 0:
        props_mask_channel = measure.regionprops(mask_channel.astype(np.uint8), spacing=(spacing, spacing))[0]
        props_mask = measure.regionprops(mask.astype(np.uint8), spacing=(spacing, spacing))[0]

        row_data[f"{staining}_area_T"] = props_mask_channel.area
        row_data[f"{staining}_area_T_ratio"] = props_mask_channel.area / props_mask.area if props_mask.area != 0 else 0

        # Calculate (normalized) asymmetry as Euclidean distance between centroids, divided by sqrt(area)
        # (both already in µm, since regionprops applies the spacing)
        centroid_dist = np.hypot(*np.subtract(props_mask_channel.centroid, props_mask.centroid))
        row_data[f"{staining}_asymmetry"] = centroid_dist / np.sqrt(props_mask.area) if props_mask.area != 0 else 0
    else:
        row_data[f"{staining}_area_T"] = 0
        row_data[f"{staining}_area_T_ratio"] = 0
        row_data[f"{staining}_asymmetry"] = 0  # not defined; 0 as for the other thresholded features

    return row_data


def convex_hull_features(mask, row_data, OID, spacing, min_area_fraction=0.005):
    """
    Calculate the number of concavities in an object above a minimum size,
    and shape-related convex hull features.

    Parameters:
    - mask (numpy.ndarray): Binary mask representing the segmented object.
    - row_data (dict): Dictionary to store the calculated features.
    - OID (str): Object ID (kept for API consistency; not used here).
    - spacing (float): Pixel spacing.
    - min_area_fraction (float): Minimum concavity area fraction.

    Returns:
    - row_data (dict): Updated dict with calculated features.
    """
    prop_2D = measure.regionprops(mask, spacing=(spacing, spacing))[0]

    object_image = prop_2D.image
    convex_image = prop_2D.image_convex
    object_area = prop_2D.area

    diff_img = convex_image ^ object_image  # True where object is concave

    # Count concavities larger than min_area_fraction
    concavity_cnt = 0
    if np.sum(diff_img) > 0:
        labeled_diff_img = measure.label(diff_img, connectivity=1)
        concavity_props = measure.regionprops(labeled_diff_img, spacing=(spacing, spacing))
        for concavity in concavity_props:
            if (concavity.area / object_area) > min_area_fraction:
                concavity_cnt += 1
    row_data["concavity_count"] = concavity_cnt

    # Calculate centroids from raw image moments for object and convex hull
    object_moments = measure.moments(object_image)
    object_centroid = np.array([
        object_moments[1, 0] / object_moments[0, 0],
        object_moments[0, 1] / object_moments[0, 0]
    ])

    convex_moments = measure.moments(convex_image)
    convex_centroid = np.array([
        convex_moments[1, 0] / convex_moments[0, 0],
        convex_moments[0, 1] / convex_moments[0, 0]
    ])

    # Normalized Euclidean distance between centroids as asymmetry measure (pixels to µm, area is in µm²)
    centroid_dist = np.linalg.norm(object_centroid - convex_centroid) * spacing / np.sqrt(object_area)
    row_data["asymmetry"] = centroid_dist

    # Normalized area difference between convex hull and object as concavity metric
    row_data["concavity"] = (prop_2D.area_convex - object_area) / prop_2D.area_convex

    return row_data


def moments_channel_mask(mask, int_image, row_data, OID, staining, spacing):
    """
    Calculate moments-based features for a staining channel within the segmented object.

    Parameters:
    - mask (numpy.ndarray): Binary mask representing the segmented object.
    - int_image (numpy.ndarray): Intensity image corresponding to the staining channel.
    - row_data (dict): Dict to update with calculated features.
    - OID (str): Object ID, for API consistency.
    - staining (str): Name of the staining channel.
    - spacing (float): Pixel spacing.

    Returns:
    - row_data (dict): Updated with moments-based features.
    """
    features = ('moments_weighted',)
    
    # Compute regionprops_table returns a dict of arrays
    props = measure.regionprops_table(
        mask.astype(np.uint8), 
        intensity_image=int_image, 
        properties=features, 
        spacing=(spacing, spacing)
    )
    
    # Convert to DataFrame with single-row indexed by OID for convenience
    df_props = pd.DataFrame(props, index=[OID])
    
    # Rename columns to prefix with staining name
    df_props.columns = [f"{staining}_{col}" for col in df_props.columns]
    
    # Update row_data dict with these features (extracting first row)
    for col in df_props.columns:
        row_data[col] = df_props.at[OID, col]

    return row_data


def intensity_feat_calc(
    img,
    mask,
    mask_channel,
    row_data,
    staining,
    OID,
    quantiles_to_calc,
    spacing,
    include_thresholded: bool = True,
    include_substructure: bool = True,
):
    """
    Calculate intensity-based features for a staining channel within a segmented object.

    Parameters:
    - spacing: physical pixel size, used to report areas in the same units as every other
      area feature (um^2) rather than in pixels.
    - include_thresholded: if False, do NOT compute any _T_ features (incl. T-quantiles, potency).
    - include_substructure: if False, do NOT run the connected-component substructure analysis.
    """

    mask_bool = mask.astype(bool)
    mask_chan_bool = mask_channel.astype(bool)

    img_masked = img[mask_bool]

    # --- Always compute full-mask intensity stats ---
    row_data[f"{staining}_min"] = np.min(img_masked) if img_masked.size > 0 else 0
    row_data[f"{staining}_mean"] = np.mean(img_masked) if img_masked.size > 0 else 0
    row_data[f"{staining}_max"] = np.max(img_masked) if img_masked.size > 0 else 0
    row_data[f"{staining}_std"] = np.std(img_masked) if img_masked.size > 0 else 0

    # Full-mask quantiles
    for q in quantiles_to_calc:
        q_name = str(int(q * 100))
        row_data[f"{staining}_Q{q_name}"] = np.quantile(img_masked, q=q) if img_masked.size > 0 else 0

    # --- Optional: thresholded (_T_) features ---
    if include_thresholded:
        if np.any(mask_chan_bool):
            img_mask_chan = img[mask_chan_bool]
            row_data[f"{staining}_T_min"] = np.min(img_mask_chan)
            row_data[f"{staining}_T_mean"] = np.mean(img_mask_chan)
            row_data[f"{staining}_T_max"] = np.max(img_mask_chan)
            row_data[f"{staining}_T_std"] = np.std(img_mask_chan)
        else:
            row_data[f"{staining}_T_min"] = 0
            row_data[f"{staining}_T_mean"] = 0
            row_data[f"{staining}_T_max"] = 0
            row_data[f"{staining}_T_std"] = 0

        for q in quantiles_to_calc:
            q_name = str(int(q * 100))
            if np.any(mask_chan_bool):
                row_data[f"{staining}_T_Q{q_name}"] = np.quantile(img[mask_chan_bool], q=q)
            else:
                row_data[f"{staining}_T_Q{q_name}"] = 0

        # Potency: mean intensity * thresholded area. `{staining}_area_T` is already set by
        # channel_mask_feat_calc in um^2, like every other area feature; writing a raw pixel
        # count here silently overwrote it with a different unit, so only potency is set.
        area_T_um2 = float(np.sum(mask_chan_bool)) * float(spacing) ** 2
        row_data[f"{staining}_potency"] = row_data[f"{staining}_mean"] * area_T_um2

    # --- Optional: substructure analysis ---
    if include_substructure:
        # Substructures are the connected components of the thresholded signal INSIDE the
        # object. The previous version zeroed the pixels inside the mask and labelled the
        # raw image, so it measured connected background outside the organoid; and because
        # scipy.ndimage.label treats every non-zero pixel as foreground, that background
        # collapsed into a single component covering the whole crop.
        labeled_image, num_speckles = label(mask_chan_bool)

        if num_speckles > 0:
            idx = np.arange(1, num_speckles + 1)
            # bincount/ndi_mean give per-component size and intensity in two passes; the
            # previous per-component boolean comparison was O(n_components * image size).
            sizes_px = np.bincount(labeled_image.ravel(), minlength=num_speckles + 1)[1:]
            intensities = np.atleast_1d(ndi_mean(img, labels=labeled_image, index=idx))
            row_data[f"{staining}_substructures_size"] = float(np.mean(sizes_px)) * float(spacing) ** 2
            row_data[f"{staining}_substructures_intensity"] = float(np.mean(intensities))
            row_data[f"{staining}_substructures_count"] = int(num_speckles)
        else:
            row_data[f"{staining}_substructures_size"] = 0.0
            row_data[f"{staining}_substructures_intensity"] = 0.0
            row_data[f"{staining}_substructures_count"] = 0

    return row_data




def _as_path_str(p) -> str:
    if isinstance(p, (list, tuple)) and len(p) > 0:
        p = p[0]
    return str(p)



def _parse_well_round_from_path(path: str) -> tuple[str, int] | tuple[None, None]:
    # Expect .../<row>/<col>/<round>
    parts = _as_path_str(path).replace("\\", "/").rstrip("/").split("/")
    if len(parts) < 3:
        return None, None
    row = parts[-3]
    col = parts[-2]
    rnd = parts[-1]
    try:
        rnd_int = int(rnd)
    except Exception:
        return None, None
    return f"{row}{col}", rnd_int



def build_well_round_map(plate) -> dict[tuple[str, int], object]:
    """Map (well, round) -> ez_zarr Image object (for the images contained in this plate object)."""
    m = {}
    for img in plate.images:
        well, rnd = _parse_well_round_from_path(img.get_path())
        if well is None:
            continue
        m[(well, rnd)] = img
    return m


# --- Round-aware plate loading (ez_zarr image_name) ---
_PLATE_CACHE: dict[tuple[str, int], object] = {}



def _infer_plate_root_from_image_path(img_path: str) -> str:
    """Infer the plate root (.zarr) path from an image path ending with /<row>/<col>/<image_name>."""
    parts = _as_path_str(img_path).replace("\\", "/").rstrip("/").split("/")
    if len(parts) < 4:
        return _as_path_str(img_path)
    # remove last 3: row/col/image_name
    return "/".join(parts[:-3])



def _default_round_from_plate(plate) -> int:
    """Attempt to infer which image_name was used to import this plate (usually 0)."""
    try:
        if hasattr(plate, "images") and len(plate.images) > 0:
            _, rnd = _parse_well_round_from_path(plate.images[0].get_path())
            if rnd is not None:
                return int(rnd)
    except Exception:
        pass
    return 0



def _plate_root_from_plate(plate) -> str:
    """Infer plate root path from the first available image path."""
    if hasattr(plate, "images") and len(plate.images) > 0:
        return _infer_plate_root_from_image_path(plate.images[0].get_path())
    # Fallback: try plate.paths if available
    if hasattr(plate, "paths") and plate.paths:
        return _infer_plate_root_from_image_path(plate.paths[0])
    raise ValueError("Cannot infer plate root path from plate object")



def get_plate_for_round(plate, round_id: int):
    """Return a plate object for a given round (image_name), caching imports."""
    round_id = int(round_id)
    default_r = _default_round_from_plate(plate)
    if round_id == default_r:
        return plate

    root = _plate_root_from_plate(plate)
    key = (root, round_id)
    if key not in _PLATE_CACHE:
        _PLATE_CACHE[key] = ome_zarr.import_plate(root, image_name=str(round_id))
    return _PLATE_CACHE[key]



def build_well_round_map_multi(plate, rounds: set[int]) -> dict[tuple[str, int], object]:
    """Build a (well, round)->image map across multiple rounds by importing each round plate."""
    m_all: dict[tuple[str, int], object] = {}
    for r in sorted({int(x) for x in rounds}):
        pr = get_plate_for_round(plate, r)
        m_all.update(build_well_round_map(pr))
    return m_all



def first_stain_for_round(stainings: dict, ab_key: str, round_id: int) -> str | None:
    """First channel that actually carries a stain for this mix/round, or None."""
    for stain in get_stains_for_round(stainings, ab_key, round_id):
        if stain:
            return stain
    return None


def get_stains_for_round(stainings: dict, ab_key: str, round_id: int) -> list[str]:
    """Return the stains of one antibody mix for one round, indexed by imaging channel.

    Position i of the returned list is the stain on imaging channel i+1, i.e. index i of the
    OME-Zarr channel axis of *that round*. Channels carrying no stain are "" and must be skipped
    by callers. Rounds of a multiplexed acquisition often differ in channel count, so a stain's
    index is only meaningful within its own round.

    Parameters:
    - stainings (dict): Output of get_stainings, {mix: {round: [stains by channel]}}.
    - ab_key (str): Antibody mix name.
    - round_id (int or str): Imaging round.

    Returns:
    - list of str: Stains by channel, or [] if the mix or round is unknown.
    """
    v = stainings.get(ab_key, [])
    round_id = str(round_id)
    if isinstance(v, dict):
        return v.get(round_id, [])
    return v



def normalize_thresholds(thresholds):
    """Normalize thresholds into dict[int, dict[str, float]]."""
    if thresholds is None:
        return {}

    # thresholds provided as dict[stain] -> [ch, ..., value] (legacy)
    try:
        any_v = next(iter(thresholds.values()))
    except StopIteration:
        return {}

    if isinstance(any_v, (list, tuple)) and len(any_v) >= 3:
        return {0: {k: float(v[2]) for k, v in thresholds.items()}}

    # thresholds provided as dict[round] -> dict[stain] -> value
    if isinstance(any_v, dict):
        out = {}
        for r, d in thresholds.items():
            out[int(r)] = {k: float(v) for k, v in d.items()}
        return out

    # thresholds provided as dict[stain] -> value
    if isinstance(any_v, (int, float, np.number)):
        return {0: {k: float(v) for k, v in thresholds.items()}}

    raise ValueError("Unrecognized thresholds format")



def morphology_features(
    mask,
    row_data,
    OID,
    spacing,
    sigma_skeleton,
    radius_multiplier,
    n_angle_determination: int = 50,
    include_moments: bool = True,
    include_skeleton: bool = True,
    skeleton=None,
):
    """Compute every shape feature of one object from its segmentation mask.

    Morphology is measured once, from the segmentation round, so these feature names carry no
    round prefix.

    Parameters:
    - mask (numpy.ndarray): Binary or label mask of a single object.
    - row_data (dict): Feature dict to update in place.
    - OID (str): Object identifier, used for bookkeeping.
    - spacing (float): Physical pixel size, so lengths are um and areas um^2.
    - sigma_skeleton (float): Gaussian sigma used to smooth the mask before skeletonization.
    - radius_multiplier (float): Fraction of the max-inscribed-circle radius treated as
      crypt-free. Lower values make the algorithm sensitive to smaller crypts.
    - n_angle_determination (int): Pixels used to estimate each branch direction.
    - include_moments (bool): Also compute regionprops image moments.
    - include_skeleton (bool): Compute the crypt features; when False they are removed.
    - skeleton (tuple, optional): Output of extract_skeleton_features, if already computed.

    Returns:
    - row_data (dict): Updated with shape, convex-hull, straight-edge and crypt features.
    """
    row_data = shape_calc_mask(mask, row_data, OID, spacing, include_moments=include_moments)
    row_data = convex_hull_features(mask, row_data, OID, spacing, min_area_fraction=0.005)
    row_data = get_border_fraction(mask, row_data, OID)

    if include_skeleton:
        row_data = skeleton_feats({"Mask": mask}, row_data, OID, spacing, sigma_skeleton,
                                  radius_multiplier, n_angle_determination, skeleton)
    else:
        # Ensure skeleton-derived features are absent
        row_data.pop("crypt_count", None)
        row_data.pop("crypt_length_total", None)
        row_data.pop("crypt_length_max", None)

    return row_data




def intensity_features_for_round(
    img_stack,
    mask,
    stain_names,
    thresholds_round: dict[str, float],
    quantiles_to_calc,
    round_id: int,
    spacing: float,
    OID: str,
    sigma: float = 3,
    include_thresholded: bool = True,
    include_substructure: bool = True,
    include_moments: bool = True,
):
    """
    Compute intensity features for a single round.

    Returns
    -------
    row_data_round : dict
        Feature names are prefixed via staining name: R{round}__{stain}
    vectors : dict[str, np.ndarray]
        Masked intensity vectors per (round, stain) for Pearson correlations.
    positive : dict[str, np.ndarray]
        Same pixels, True above the stain threshold; empty without thresholded features.
    """

    row_data_round = {}
    vectors = {}
    positive = {}

    mask_bool = mask.astype(bool)

    for ch_idx, stain in enumerate(stain_names):
        # stain_names is indexed by imaging channel: "" means no stain is imaged on that
        # channel (brightfield, secondary, or simply unused), so skip it without shifting
        # the channels that follow.
        if not stain:
            continue
        if ch_idx >= img_stack.shape[0]:
            raise ValueError(
                f"{OID}: round {round_id} declares stain '{stain}' on imaging channel "
                f"{ch_idx + 1}, but the image has only {img_stack.shape[0]} channel(s). "
                "Check the 'Imaging Channel' numbers in the staining layout."
            )

        staining_key = f"R{int(round_id)}__{stain}"

        img_crop = img_stack[ch_idx, 0]
        img = np.pad(img_crop, pad_width=20, mode="constant", constant_values=0)

        if img.shape != mask_bool.shape:
            raise ValueError(
                f"{OID}: round {round_id} image has shape {img.shape} but the "
                f"segmentation-round mask has shape {mask_bool.shape}. The rounds are "
                "probably at different pixel sizes or are not on the same grid."
            )

        # Smooth, mask and threshold - but only when something actually consumes the
        # result, since the blur runs per stain per object.
        if include_thresholded or include_substructure:
            # Blur before padding, so that the zeros do not darken the organoid's edge
            img_proc = np.pad(filters.gaussian(img_crop, sigma=sigma, preserve_range=True), pad_width=20)
            img_proc[~mask_bool] = 0
            thr = thresholds_round.get(stain, 0)
            mask_channel = (img_proc > thr) & mask_bool
        else:
            mask_channel = np.zeros_like(mask_bool)

        # Threshold-derived geometry features (area_T, asymmetry, etc.)
        if include_thresholded:
            row_data_round = channel_mask_feat_calc(
                mask,
                mask_channel.astype(bool),
                staining_key,
                row_data_round,
                OID=OID,
                spacing=spacing,
            )

        # Intensity features
        row_data_round = intensity_feat_calc(
            img,
            mask,
            mask_channel.astype(bool),
            row_data_round,
            staining_key,
            OID,
            quantiles_to_calc=quantiles_to_calc,
            spacing=spacing,
            include_thresholded=include_thresholded,
            include_substructure=include_substructure,
        )

        # Channel moments (moments_weighted)
        if include_moments:
            row_data_round = moments_channel_mask(
                mask,
                img,
                row_data_round,
                OID=OID,
                staining=staining_key,
                spacing=spacing,
            )

        # Pearson vectors (raw intensities within mask) – keep regardless of flags
        vectors[staining_key] = img[mask_bool]
        if include_thresholded:
            positive[staining_key] = mask_channel[mask_bool]

    return row_data_round, vectors, positive




def pearson_features_from_vectors(vectors: dict[str, np.ndarray]) -> dict:
    """Pairwise Pearson correlation between every (round, stain) intensity vector.

    All vectors are the same object's pixels under the same mask, so they can be stacked
    and correlated in one pass instead of calling np.corrcoef once per pair - which matters
    because the number of pairs grows quadratically with rounds x channels.
    """
    out = {}
    keys = sorted(vectors.keys())
    if len(keys) < 2:
        return out

    sizes = {int(np.asarray(vectors[k]).size) for k in keys}
    if len(sizes) != 1 or 0 in sizes:
        # Ragged or empty (should not happen for one object) - fall back to pairwise.
        for k1, k2 in itertools.combinations(keys, 2):
            v1, v2 = np.asarray(vectors[k1]), np.asarray(vectors[k2])
            ok = v1.size and v2.size and v1.size == v2.size and np.std(v1) and np.std(v2)
            out[f"{k1}--{k2}_PearsonR"] = float(np.corrcoef(v1, v2)[0, 1]) if ok else np.nan
        return out

    matrix = np.vstack([np.asarray(vectors[k], dtype=float) for k in keys])
    stds = matrix.std(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.atleast_2d(np.corrcoef(matrix))

    for i, j in itertools.combinations(range(len(keys)), 2):
        # A constant channel has no correlation defined; report NaN rather than 0.
        r = np.nan if (stds[i] == 0 or stds[j] == 0) else float(corr[i, j])
        out[f"{keys[i]}--{keys[j]}_PearsonR"] = r

    return out



def estimate_staining_thresholds_all_rounds(
    rounds: list[int],
    ome_zarr_df,
    ome_zarr_dict,
    stainings,
    experiment_setup,
    table_name,
    label_name,
    pyramid_level=0,
    segmentation_round: int = 0,
    control_condition=None,
    n=20,
    seed=0,
    sigma=3,
    q=0.5,
):
    """Run threshold estimation across all rounds and aggregate results.

    Wraps `estimate_staining_thresholds_multicycle` for each round in `rounds`
    and collects results into per-round dictionaries.

    Returns
    -------
    thresholds_raw_by_round : dict
        {round_id: {stain: [channel_idx, raw_values, final_threshold]}}
    thresholds_by_round : dict
        {round_id: {stain: final_threshold}}
    dict_org_by_round : dict
        {round_id: {stain: {day: [UIDs]}}}
    timepoints_by_round : dict
        {round_id: [days]}
    """
    thresholds_raw_by_round = {}
    thresholds_by_round = {}
    dict_org_by_round = {}
    timepoints_by_round = {}

    for r in rounds:
        thr_r, dict_org, timepoints = estimate_staining_thresholds_multicycle(
            ome_zarr_df=ome_zarr_df,
            ome_zarr_dict=ome_zarr_dict,
            stainings=stainings,
            experiment_setup=experiment_setup,
            table_name=table_name,
            label_name=label_name,
            pyramid_level=pyramid_level,
            control_condition=control_condition,
            n=n,
            seed=seed,
            sigma=sigma,
            q=q,
            round_id=r,
            segmentation_round=segmentation_round,
        )
        thresholds_raw_by_round[r] = thr_r
        thresholds_by_round[r] = {stain: vals[2] for stain, vals in thr_r.items()}
        dict_org_by_round[r] = dict_org
        timepoints_by_round[r] = timepoints

    return thresholds_raw_by_round, thresholds_by_round, dict_org_by_round, timepoints_by_round

def estimate_staining_thresholds_multicycle(
    ome_zarr_df,
    ome_zarr_dict,
    stainings,
    experiment_setup,
    table_name,
    label_name,
    pyramid_level=0,
    control_condition=None,
    n=20,
    seed=0,
    sigma=3,
    q=0.5,
    round_id: int = 0,
    segmentation_round: int = 0,
):
    """Estimate staining thresholds for a specific round using segmentation_round ROI table coordinates.

    For each staining, randomly samples up to `n` organoids per day from control wells
    (or all wells if control_condition is None), extracts the bounding-box image crop,
    applies Gaussian blur, computes the triangle threshold, and returns the q-quantile
    over all samples as the final threshold.

    Returns
    -------
    thresholds : dict
        {stain: [channel_index, [raw_threshold_values], final_threshold]}
    dict_org : dict
        {stain: {day: [UIDs]}}
    timepoints_lst : list
        natsorted list of days present in the experiment.
    """
    random.seed(seed)
    rounds_needed = {round_id, segmentation_round}
    # Build stain → [channel_idx, raw_values, final_threshold] per AB mix for this round
    thresholds = {}
    channel_source = {}
    for ab_mix in stainings:
        for i, stain in enumerate(get_stains_for_round(stainings, ab_mix, round_id)):
            if not stain:
                continue  # no stain on this imaging channel
            channel = i + 1  # 1-based imaging channel, matching the layout file
            if stain in thresholds and thresholds[stain][0] != channel:
                raise ValueError(
                    f"Stain '{stain}' is on imaging channel {channel} in mix '{ab_mix}' but on "
                    f"channel {thresholds[stain][0]} in mix '{channel_source[stain]}' for round "
                    f"{round_id}. Thresholds are keyed by stain, so a stain must sit on the same "
                    "channel in every antibody mix of a round."
                )
            thresholds[stain] = [channel, [], np.nan]
            channel_source[stain] = ab_mix

    # Collect unique days from experiment setup (index 3 = OtherLayout value)
    days = natsorted({
        experiment_setup[plate][well][3]
        for plate in experiment_setup
        for well in experiment_setup[plate]
    })

    dict_org = {stain: {day: [] for day in days} for stain in thresholds}
    dict_org_lst = {stain: [] for stain in thresholds}

    # Populate dict_org: map each stain × day to a list of UIDs
    for stain in thresholds:
        ab_mixes = find_staining_in_ABs(stainings, stain)
        for day in days:
            barcodes_day = find_barcodes_with_condition(experiment_setup, day)
            mask = (
                ome_zarr_df["Barcode"].isin(barcodes_day)
                & ome_zarr_df["AB"].isin(ab_mixes)
                & (ome_zarr_df["Other"] == day)
            )
            if control_condition is not None:
                mask &= ome_zarr_df["Medium"] == control_condition
            dict_org[stain][day] = list(ome_zarr_df.loc[mask, "UID"])

    # Randomly sample up to n organoids per day; take all if fewer than n available
    for stain in thresholds:
        sampled = []
        for day in days:
            pool = dict_org[stain][day]
            sampled.extend(pool if len(pool) <= n else random.sample(pool, n))
        dict_org_lst[stain] = sampled

    # Cache well-round maps per barcode to avoid repeated imports
    maps_by_barcode: dict[str, dict[tuple[str, int], object]] = {}

    # Compute per-organoid triangle thresholds
    for stain, uids in dict_org_lst.items():
        ch = thresholds[stain][0] - 1  # 0-based channel index

        for uid in uids:
            bc, well, index_str = uid.rsplit("-", 2)
            idx = int(index_str)

            plate = ome_zarr_dict[bc]
            if bc not in maps_by_barcode:
                maps_by_barcode[bc] = build_well_round_map_multi(plate, rounds=rounds_needed)
            m = maps_by_barcode[bc]

            img_seg = m.get((well, segmentation_round))
            img_r = m.get((well, round_id))
            if img_seg is None or img_r is None:
                thresholds[stain][1].append(np.nan)
                continue

            table = img_seg.get_table(table_name, as_AnnData=True)
            if table is None:
                thresholds[stain][1].append(np.nan)
                continue

            if "label" in table.obs.columns:
                table.obs_names = table.obs["label"].astype(str)
            table = table.to_df()

            if table.empty or str(idx) not in table.index:
                thresholds[stain][1].append(np.nan)
                continue

            entry = table.loc[str(idx)]
            ul_y, ul_x = entry["y_micrometer"], entry["x_micrometer"]
            lr_y = ul_y + entry["len_y_micrometer"]
            lr_x = ul_x + entry["len_x_micrometer"]

            try:
                img = img_r.get_array_by_coordinate(
                    pyramid_level=pyramid_level,
                    upper_left_yx=(ul_y, ul_x),
                    lower_right_yx=(lr_y, lr_x),
                )[ch, 0]
            except Exception as e:
                warnings.warn(f"Image load failed for {uid} ({stain}): {e}")
                thresholds[stain][1].append(np.nan)
                continue

            img = filters.gaussian(img, sigma=sigma, preserve_range=True)
            raw = filters.threshold_triangle(img) if np.max(img) != 0 else np.nan
            thresholds[stain][1].append(raw)

        raw_vals = thresholds[stain][1]
        thresholds[stain][2] = float(np.nanquantile(raw_vals, q=q)) if raw_vals else np.nan

    return thresholds, dict_org, days



def plot_thresholds_multicycle(
    thresholds,
    dict_org,
    timepoints_lst,
    ome_zarr_dict,
    table_name,
    label_name,
    seed=0,
    pyramid_level=0,
    round_id: int = 0,
    segmentation_round: int = 0,
):
    """A minimal round-aware replacement for plot_thresholds (supports Round>0 without labels)."""

    random.seed(seed)

    round_id = int(round_id)
    segmentation_round = int(segmentation_round)
    rounds_needed = {round_id, segmentation_round}

    if not dict_org:
        print("No stains to plot for this round.")
        return

    rows = len(dict_org[list(dict_org.items())[0][0]].keys()) + 1
    cols = len(dict_org.keys())

    # squeeze=False keeps ax 2-D; without it a single stain or single timepoint collapses
    # the array to 1-D and every ax[row, col] access raises IndexError.
    fig, ax = plt.subplots(nrows=rows, ncols=cols, figsize=(3 * cols, 3 * rows), squeeze=False)

    for i, stain in enumerate(thresholds.keys()):
        if len(thresholds[stain][1]) > 1:
            sns.kdeplot(
                ax=ax[0, i],
                x=thresholds[stain][1],
                color="green",
                cut=0,
                fill=True,
                linewidth=1,
            )
            ax[0, i].axes.get_yaxis().set_visible(False)
            ax[0, i].set_title(stain, fontsize=12)
            ax[0, i].axvline(thresholds[stain][2], color="red")
            ax[0, i].text(x=0.9, y=0.9, s="T: " + str(int(thresholds[stain][2])), transform=ax[0, i].transAxes, ha="right")
        else:
            ax[0, i].imshow(np.zeros((200, 200)), aspect="auto", cmap="binary")
            ax[0, i].set_title(stain, fontsize=12)
            ax[0, i].set_axis_off()
            ax[0, i].text(x=0.5, y=0.5, s="No threshold found", transform=ax[0, i].transAxes, ha="center")

    # Cache per-barcode maps
    maps_by_barcode: dict[str, dict[tuple[str, int], object]] = {}

    # Show one random ROI per timepoint
    for col, stain in enumerate(thresholds.keys()):
        for row in range(1, len(timepoints_lst) + 1):
            uids = dict_org[stain][timepoints_lst[row - 1]]
            if len(uids) == 0:
                ax[row, col].imshow(np.zeros((200, 200)), aspect="auto", cmap="binary")
                ax[row, col].set_axis_off()
                ax[row, col].text(x=0.5, y=0.5, s="No image found", transform=ax[row, col].transAxes, ha="center")
                continue

            UID = random.sample(uids, 1)[0]
            bc, well, index_str = UID.rsplit("-", 2)   # split from right into 3 parts
            idx = int(index_str)
            
            plate = ome_zarr_dict[bc]
            if bc not in maps_by_barcode:
                maps_by_barcode[bc] = build_well_round_map_multi(plate, rounds=rounds_needed)
            m = maps_by_barcode[bc]

            img_seg = m.get((well, segmentation_round))
            img_r = m.get((well, round_id))

            if img_seg is None or img_r is None:
                ax[row, col].imshow(np.zeros((200, 200)), aspect="auto", cmap="binary")
                ax[row, col].set_axis_off()
                continue

            table = img_seg.get_table(table_name, as_AnnData = True)

            if "label" in table.obs.columns:
                table.obs_names = table.obs["label"]
            table = table.to_df()

            entry = table.loc[str(idx), :]
            ul_y, ul_x = entry["y_micrometer"], entry["x_micrometer"]
            lr_y = ul_y + entry["len_y_micrometer"]
            lr_x = ul_x + entry["len_x_micrometer"]

            ch = thresholds[stain][0] - 1
            try:
                img = img_r.get_array_by_coordinate(
                    pyramid_level=pyramid_level,
                    upper_left_yx=(ul_y, ul_x),
                    lower_right_yx=(lr_y, lr_x),
                )
                img = img[ch, 0]

                _, mask0 = img_seg.get_array_pair_by_coordinate(
                    label_name=label_name,
                    pyramid_level=pyramid_level,
                    upper_left_yx=(ul_y, ul_x),
                    lower_right_yx=(lr_y, lr_x),
                )

                mask_arr = mask0[label_name][0]
                mask_for_oid = (mask_arr == int(idx)).astype(mask_arr.dtype).astype(bool)
                img[~mask_for_oid] = 0

                boundary = segmentation.find_boundaries(mask_for_oid, mode="outer")

            except Exception:
                img = np.zeros((200, 200))
                mask_for_oid = np.zeros_like(img, dtype=bool)
                boundary = np.zeros_like(img, dtype=bool)

            # An all-False mask (the error path above) makes img[mask_for_oid] empty, which
            # np.percentile cannot reduce; and vmin is NaN when no threshold was found.
            vmin = thresholds[stain][2]
            if not np.isfinite(vmin):
                vmin = float(img.min())
            inside = img[mask_for_oid]
            vmax = max(float(np.percentile(inside, 99)), vmin + 1) if inside.size else vmin + 1

            if np.any(boundary):
                img[boundary] = max(vmax, img.max())

            ax[row, col].imshow(img, vmin=vmin, vmax=vmax, aspect="auto", cmap="inferno")
            ax[row, col].set_axis_off()

    plt.tight_layout()
    plt.show()



def extract_features_multicycle(
    ome_zarrs_dict,
    table_name,
    label_name,
    pyramid_level,
    source,
    folder,
    analysis_dir,
    barcodes,
    experiment_setup,
    thresholds,
    stainings,
    result_file_name,
    radius_multiplier,
    sigma_skeleton,
    quantiles_to_calc,
    experiment_ID,
    rounds_to_extract: list[int] | None = None,
    segmentation_round: int = 0,
    sigma_intensity: float = 3,
    n_angle_determination: int = 50,
    compute_cross_round_pearson: bool = True,
    do_moments_features: bool = True,
    do_skeleton_features: bool = True,
    do_thresholded_features: bool = True,
    do_substructure_features: bool = True,
    do_crypt_intensity_features: bool = True,
    crypt_tip_zone: float = 30,
    crypt_step: float = 5,
    crypt_peak_blur: float = 5,
    do_edge_intensity_features: bool = True,
    edge_zone: float = 15,
    edge_step: float = 5,
    double_positive_pairs="all",
    do_focus_scores: bool = True,
    ):
    """Extract features with multi-round intensity support.

    `folder` is the {barcode: OME-Zarr folder} mapping returned by make_experiment. A
    plain list is still accepted and paired by position, but that pairing is unverifiable
    and silently mislabels whole plates when the sort orders of barcodes and folders
    differ, so pass the mapping.

    With `do_crypt_intensity_features` (needs `do_skeleton_features`), every stain is also measured
    along the crypts (see trace_crypts and crypt_intensity_features): `crypt_tip_zone` is the length
    of the tip zone, `crypt_step` the step size of the profiles and `crypt_peak_blur` the sigma of
    the blur used to find the peak, all in um. The profiles are saved as a separate .csv, named in
    ad.uns["crypt_profiles"], with one row per organoid, crypt and distance step.

    With `do_edge_intensity_features`, every stain is also measured by distance from the organoid edge
    (see edge_intensity_features; `edge_zone` and `edge_step` in um), with the profiles in a second .csv,
    named in ad.uns["edge_profiles"]. `double_positive_pairs` (None, "all" or a list of pairs, needs
    `do_thresholded_features`) are the stain pairs of double_positive_features. With `do_focus_scores`,
    ad.obs gets one "<stain>_focus" column per stain (see focus_score); it is a quality measure, so it
    is not among the features.
    """

    thresholds_by_round = normalize_thresholds(thresholds)
    do_crypt_intensity_features = do_crypt_intensity_features and do_skeleton_features

    if rounds_to_extract is None:
        rounds_to_extract = [0]
    rounds_to_extract = [int(r) for r in rounds_to_extract]
    segmentation_round = int(segmentation_round)

    rounds_needed = set(rounds_to_extract + [segmentation_round])

    # Validate that every antibody mix used on a plate is described in the staining layout.
    # The mix name in the StainingLayout *grid* must match an "Antibody Mix" entry in the
    # immunostaining *table*; when it does not (e.g. the grid says 2 but the table says AB1),
    # every intensity feature is silently dropped and the run still "succeeds" with morphology
    # only, so refuse instead.
    used_mixes = {info[1] for wells in experiment_setup.values() for info in wells.values()}
    unknown_mixes = sorted(
        (str(m) for m in used_mixes if m not in stainings),
        key=str,
    )
    if unknown_mixes:
        raise ValueError(
            f"These antibody mixes are used in the plate layout but are not described in the "
            f"staining layout: {unknown_mixes}.\n"
            f"Mixes defined in the immunostaining table: {sorted(map(str, stainings))}.\n"
            "The value in the StainingLayout grid must match the 'Antibody Mix' name in the "
            "immunostaining table exactly (note that a bare number in the grid is read as a "
            "number, so '1' does not match 'AB1')."
        )

    # Validate thresholds up front. A missing or NaN threshold silently turns every
    # thresholded feature into 0 for every object (`value > nan` is always False), which is
    # indistinguishable from a genuinely negative stain, so refuse before extracting.
    if do_thresholded_features or do_substructure_features:
        unusable = set()
        for r in rounds_to_extract:
            thr_r = thresholds_by_round.get(int(r), {})
            for ab in used_mixes:
                for stain in get_stains_for_round(stainings, ab, r):
                    if not stain:
                        continue
                    value = thr_r.get(stain)
                    if value is None:
                        unusable.add(f"  round {r}, mix {ab}, stain {stain}: no threshold")
                    elif not np.isfinite(value):
                        unusable.add(f"  round {r}, mix {ab}, stain {stain}: threshold is {value}")
        if unusable:
            raise ValueError(
                "Thresholded and/or substructure features were requested, but these stains "
                "have no usable threshold:\n" + "\n".join(sorted(unusable)) +
                "\n\nRe-run the threshold estimation cell, set the values manually with "
                "apply_threshold_changes, or disable do_thresholded_features and "
                "do_substructure_features."
            )

    pairs = resolve_double_positive_pairs(double_positive_pairs if do_thresholded_features else None,
                                          stainings, used_mixes, rounds_to_extract)
    print(f"Double-positive area: {len(pairs)} staining pairs, 4 features each.")

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%Hh%Mmin%Ss")

    for subfolder in ["1_Scripts", "2_Tables", "3_Plots", "4_Results"]:
        os.makedirs(os.path.join(analysis_dir, subfolder), exist_ok=True)

    df_total_list = []
    crypt_profiles, edge_profiles = [], []
    spacings_seen = {}

    for bc in ome_zarrs_dict.keys():
        print(f"Processing barcode: {bc}")
        plate = ome_zarrs_dict[bc]
        m = build_well_round_map_multi(plate, rounds=rounds_needed)
        wells_in_exp = experiment_setup[bc]
        rows = []
        # Every `continue` below discards a well, an object or a round. Count them so the
        # run reports what it dropped instead of silently returning a short table.
        skipped = {
            "wells: no image in segmentation round": 0,
            "wells: ROI table missing": 0,
            "wells: ROI table empty": 0,
            "objects: mask could not be loaded": 0,
            "objects: mask not a single connected component": 0,
            "object-rounds: round image missing": 0,
            "object-rounds: round image could not be loaded": 0,
        }
        for well in wells_in_exp.keys():
            print(f"  Processing well: {well}")
            img_seg = m.get((well, segmentation_round))
            if img_seg is None:
                skipped["wells: no image in segmentation round"] += 1
                continue

            exp_info = wells_in_exp[well]
            ab_key = exp_info[1]

            table = img_seg.get_table(table_name, as_AnnData = True)

            if table is None:
                skipped["wells: ROI table missing"] += 1
                continue

            if "label" in table.obs.columns:
                table.obs_names = table.obs["label"]
            table = table.to_df()

            if table.empty:
                skipped["wells: ROI table empty"] += 1
                continue

            scale = img_seg.get_scale(pyramid_level=pyramid_level)
            pixel_spacing = scale[-1]
            if len(scale) >= 2 and not np.isclose(scale[-1], scale[-2]):
                print(f"    Warning: anisotropic pixels in {bc}/{well} (y={scale[-2]}, "
                      f"x={scale[-1]}); using x for both axes.")
            spacings_seen.setdefault(float(pixel_spacing), f"{bc}/{well}")

            for row in table.itertuples():
                row_idx = row.Index
                OID = f"{bc}-{well}-{row_idx}"
                ul_y, ul_x = row.y_micrometer, row.x_micrometer
                lr_y = row.y_micrometer + row.len_y_micrometer
                lr_x = row.x_micrometer + row.len_x_micrometer

                # Load segmentation round pair for mask
                try:
                    _, mask0 = img_seg.get_array_pair_by_coordinate(
                        label_name=label_name,
                        pyramid_level=pyramid_level,
                        upper_left_yx=(ul_y, ul_x),
                        lower_right_yx=(lr_y, lr_x),
                    )
                except Exception:
                    skipped["objects: mask could not be loaded"] += 1
                    continue

                mask_arr = mask0[label_name][0]
                mask_arr  = np.pad(mask_arr, pad_width=20, mode="constant", constant_values=0)
                mask_for_oid = (mask_arr == int(row_idx)).astype(mask_arr.dtype)

                # Skip multi-label ROIs
                if np.max(measure.label(mask_for_oid.astype(bool))) != 1:
                    skipped["objects: mask not a single connected component"] += 1
                    continue

                row_data = {
                    "Organoid_ID": OID,
                    "Barcode": bc,
                    "Well": well,
                    "Object": str(row_idx),
                    "Medium": exp_info[0],
                    "ABs": exp_info[1],
                    "Cell_line": exp_info[2],
                    "Other": exp_info[3],
                    "PATH": img_seg.get_path(),
                    "y_micrometer": row.y_micrometer,
                    "x_micrometer": row.x_micrometer,
                    "len_y_micrometer": row.len_y_micrometer,
                    "len_x_micrometer": row.len_x_micrometer,
                    "centroid_y_micrometer": row.y_micrometer + row.len_y_micrometer / 2.0,
                    "centroid_x_micrometer": row.x_micrometer + row.len_x_micrometer / 2.0,
                    "Experiment_ID": experiment_ID,
                }

                # Add staining columns for each round
                for r in sorted(rounds_needed):
                    stains_r = get_stains_for_round(stainings, ab_key, r)
                    for ch_i, stain in enumerate(stains_r):
                        if stain:  # "" = no stain imaged on this channel
                            row_data[f"Staining_R{r}_Ch{ch_i+1}"] = stain

                # Morphology once (segmentation round)
                skeleton = None
                if do_skeleton_features:
                    skeleton = extract_skeleton_features(
                        mask_for_oid, pixel_spacing, sigma_skeleton, radius_multiplier, n_angle_determination)
                row_data = morphology_features(
                    mask_for_oid,
                    row_data,
                    OID,
                    spacing=pixel_spacing,
                    sigma_skeleton=sigma_skeleton,
                    radius_multiplier=radius_multiplier,
                    n_angle_determination=n_angle_determination,
                    include_moments=do_moments_features,
                    include_skeleton=do_skeleton_features,
                    skeleton=skeleton,
                )
                if do_skeleton_features:
                    crypts = trace_crypts(mask_for_oid, skeleton, pixel_spacing, min_length=crypt_step)
                    row_data.update(crypt_width_features(crypts))
                outside = mask0[label_name][0] == 0  # background: not part of any object
                depth = edge_distance(mask_for_oid, pixel_spacing)
                if do_focus_scores:
                    focus_px = focus_regions(mask_for_oid, depth, pixel_spacing)
                crypt_profiles_oid, edge_profiles_oid = {}, {}

                # Intensity per round
                pearson_vectors, positive = {}, {}
                for r in rounds_to_extract:
                    img_r_obj = m.get((well, int(r)))
                    if img_r_obj is None:
                        skipped["object-rounds: round image missing"] += 1
                        continue

                    stains_r = get_stains_for_round(stainings, ab_key, r)
                    if not any(stains_r):
                        continue  # this mix images nothing in this round; not an error

                    try:
                        img_r = img_r_obj.get_array_by_coordinate(
                            pyramid_level=pyramid_level,
                            upper_left_yx=(ul_y, ul_x),
                            lower_right_yx=(lr_y, lr_x),
                        )
                    except Exception:
                        skipped["object-rounds: round image could not be loaded"] += 1
                        continue

                    thr_r = thresholds_by_round.get(int(r), {})

                    feats_r, vecs_r, positive_r = intensity_features_for_round(
                    img_stack=img_r,
                    mask=mask_for_oid,
                    stain_names=stains_r,
                    thresholds_round=thr_r,
                    quantiles_to_calc=quantiles_to_calc,
                    round_id=int(r),
                    spacing=pixel_spacing,
                    OID=OID,
                    sigma=sigma_intensity,
                    include_thresholded=do_thresholded_features,
                    include_substructure=do_substructure_features,
                    include_moments=do_moments_features,
                    )

                    row_data.update(feats_r)
                    pearson_vectors.update(vecs_r)
                    positive.update(positive_r)

                    for ch_i, stain in enumerate(stains_r):
                        if not stain:
                            continue
                        staining = f"R{r}__{stain}"
                        img_ch = img_r[ch_i, 0]
                        background = img_ch[outside]
                        img_ch = np.pad(img_ch, pad_width=20)  # like the mask
                        if do_crypt_intensity_features:
                            feats_c, crypt_profiles_oid[staining] = crypt_intensity_features(
                                img_ch, mask_for_oid, crypts, background, staining, pixel_spacing,
                                tip_zone=crypt_tip_zone, step=crypt_step, peak_blur=crypt_peak_blur)
                            row_data.update(feats_c)
                        if do_edge_intensity_features:
                            feats_e, edge_profiles_oid[staining] = edge_intensity_features(
                                img_ch, mask_for_oid, depth, background, staining, edge_zone, edge_step)
                            row_data.update(feats_e)
                        if do_focus_scores:
                            row_data[f"{staining}_focus"] = focus_score(img_ch, focus_px)

                row_data.update(double_positive_features(positive, pairs, pixel_spacing))

                if do_crypt_intensity_features:
                    for i, crypt in enumerate(crypts):
                        n_pixels = _profile_pixels(crypt, crypt_step)
                        crypt_profiles.append(pd.DataFrame({
                            "Organoid_ID": OID,
                            "Crypt": i + 1,
                            "crypt_length_um": crypt["length"],
                            "distance_from_tip_um": (np.arange(len(n_pixels)) + 0.5) * crypt_step,
                            "n_pixels": n_pixels,
                            **{stain: profiles[i] for stain, profiles in crypt_profiles_oid.items()},
                        }))
                if do_edge_intensity_features and edge_profiles_oid:
                    n_pixels = np.bincount((depth[mask_for_oid.astype(bool)] // edge_step).astype(int))
                    edge_profiles.append(pd.DataFrame({
                        "Organoid_ID": OID,
                        "distance_from_edge_um": (np.arange(len(n_pixels)) + 0.5) * edge_step,
                        "n_pixels": n_pixels,
                        **edge_profiles_oid,
                    }))

                # Pearson across all rounds/channels
                if compute_cross_round_pearson and len(pearson_vectors) >= 2:
                    row_data.update(pearson_features_from_vectors(pearson_vectors))

                rows.append(row_data)

        dropped = {k: v for k, v in skipped.items() if v}
        print(f"  {bc}: extracted {len(rows)} objects"
              + ("; skipped " + ", ".join(f"{v} {k}" for k, v in dropped.items()) if dropped else "; nothing skipped"))

        if not rows:
            continue

        df = pd.DataFrame(rows)
        df = df.drop(columns=[col for col in df.columns if "moments-0-0" in col or "moments_weighted-0-0" in col], errors="ignore")

        # Save per-plate next to the merged table (writing into the .zarr store would
        # pollute the OME-Zarr and, with positional pairing, the wrong plate's store).
        save_path = os.path.join(analysis_dir, "2_Tables", f"{result_file_name}_{bc}_{timestamp}.csv")
        df.to_csv(save_path)
        print(f"Saved {bc} results as {save_path}.")

        df_total_list.append(df)

    if not df_total_list:
        raise ValueError("No features extracted for any barcode; check your input data.")

    df_total = pd.concat(df_total_list, axis=0)
    df_total = df_total.set_index("Organoid_ID", drop=False)

    total_save_path = os.path.join(analysis_dir, "2_Tables", f"{result_file_name}_{timestamp}.csv")
    df_total.to_csv(total_save_path)
    print(f"Saved merged csv as {total_save_path}.")

    feats_categorical = [
        "Organoid_ID", "Barcode", "Well", "Object", "Medium",
        "ABs", "Cell_line", "Other", "PATH", "Experiment_ID",
        'y_micrometer', 'x_micrometer', 'len_y_micrometer',
        'len_x_micrometer', 'centroid_y_micrometer', 'centroid_x_micrometer',
        # regionprops 'centroid' is the object's position inside its own crop, so it carries
        # no phenotype - keep it as metadata instead of feeding it to PCA/UMAP/clustering.
        'centroid-0', 'centroid-1',
        ]
    
    feats_categorical += [col for col in df_total.columns if col.startswith("Staining_")]
    # Focus is image quality, not phenotype
    feats_categorical += [col for col in df_total.columns if col.endswith("_focus")]
    feats_categorical = [col for col in feats_categorical if col in df_total.columns]
    feats_numerical = [col for col in df_total.columns if col not in feats_categorical]

    # Layout cells can mix text and numbers (e.g. Medium "Ctrl" and 74), and h5ad can only
    # write object columns that hold strings only.
    obs = df_total.loc[:, feats_categorical].copy()
    obj_cols = obs.select_dtypes(include="object").columns
    obs[obj_cols] = obs[obj_cols].astype(str)

    ad = anndata.AnnData(
        X=df_total[feats_numerical].values,
        obs=obs,
        var=pd.DataFrame(index=feats_numerical),
    )

    ad.uns["stainings"] = _stringify_dict_keys(stainings)
    ad.uns["thresholds_by_round"] = _stringify_dict_keys(thresholds_by_round)
    ad.uns["experiment_setup"] = experiment_setup
    if len(spacings_seen) > 1:
        print(f"Warning: several pixel sizes across wells at pyramid level {pyramid_level}: "
              + ", ".join(f"{s} ({w})" for s, w in sorted(spacings_seen.items()))
              + f". Storing {min(spacings_seen)}; area features are per-well correct, but "
                "anything using ad.uns['pixel_spacing'] assumes one value.")
    ad.uns["pixel_spacing"] = min(spacings_seen) if spacings_seen else pixel_spacing
    ad.uns["pyramid_level"] = pyramid_level
    ad.uns["folders"] = (
        folder if isinstance(folder, dict)
        else dict(zip(list(ome_zarrs_dict.keys()), list(folder)))
    )
    ad.uns["source_dir"] = source
    ad.uns["table_dir"] = os.path.join(analysis_dir, "2_Tables")
    ad.uns["plot_dir"] = os.path.join(analysis_dir, "3_Plots")
    ad.uns["table_name"] = table_name
    ad.uns["label_name"] = label_name
    ad.uns["rounds_to_extract"] = rounds_to_extract
    ad.uns["segmentation_round"] = int(segmentation_round)

    if crypt_profiles:
        profile_path = os.path.join(analysis_dir, "2_Tables", f"{result_file_name}_CryptProfiles_{timestamp}.csv")
        pd.concat(crypt_profiles, ignore_index=True).to_csv(profile_path, index=False, float_format="%.5g")
        ad.uns["crypt_profiles"] = {"file": profile_path, "tip_zone": crypt_tip_zone, "step": crypt_step,
                                    "peak_blur": crypt_peak_blur}
        print(f"Saved the staining profiles of {len(crypt_profiles)} crypts as {profile_path}.")
    elif do_crypt_intensity_features:
        print("No crypts found, so no staining profiles along crypts were saved.")
    if edge_profiles:
        profile_path = os.path.join(analysis_dir, "2_Tables", f"{result_file_name}_EdgeProfiles_{timestamp}.csv")
        pd.concat(edge_profiles, ignore_index=True).to_csv(profile_path, index=False, float_format="%.5g")
        ad.uns["edge_profiles"] = {"file": profile_path, "edge_zone": edge_zone, "step": edge_step}
        print(f"Saved the edge-to-center staining profiles of {len(edge_profiles)} organoids as {profile_path}.")

    save_adata(ad, f"{result_file_name}_{timestamp}")
    return ad


def _stringify_dict_keys(obj):
    if isinstance(obj, dict):
        return {str(k): _stringify_dict_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stringify_dict_keys(x) for x in obj]
    return obj



def _prefix_vars_with_round(ad_t, round_id: int):
    """Prefix AnnData var_names with R{round}__ to match 1_FeatureExtraction naming."""
    ad_cp = ad_t.copy()
    ad_cp.var_names = [f"R{int(round_id)}__{v}" for v in ad_cp.var_names]
    return ad_cp


# Older ngio names for the table backends.
_TABLE_BACKEND_ALIASES = {
    "anndata_v1": "anndata",
    "experimental_parquet_v1": "parquet",
    "experimental_csv_v1": "csv",
    "experimental_json_v1": "json",
}


def _read_feature_table(table_zarr_path: str):
    """Read one well's feature table as AnnData, whichever backend wrote it.

    Fractal tasks built on ngio store a table as AnnData (obs/var/X groups), as a
    table.parquet or table.csv file inside the table group, or as JSON in the attributes of
    a "table" subgroup; the group's "backend" attribute says which. Non-AnnData tables are
    converted the way ngio converts them: the index column (usually "label") becomes
    obs_names, numeric columns become X and string columns go to obs.

    Returns None when the table holds no objects: no table folder, a folder with metadata
    but no data, or zero rows. Wells without segmented objects end up in one of these states.
    """
    import zarr
    from anndata.io import read_zarr

    try:
        attrs = zarr.open_group(table_zarr_path, mode="r").attrs.asdict()
    except FileNotFoundError:
        return None

    backend = str(attrs.get("backend", "anndata"))
    backend = _TABLE_BACKEND_ALIASES.get(backend, backend)

    if backend == "anndata":
        if not os.path.isdir(os.path.join(table_zarr_path, "obs")):
            return None
        table = read_zarr(table_zarr_path)
        # fractal-tasks-core tables keep the label in obs["label"] and number obs_names 0..n-1;
        # Organoid_ID has to carry the label so load_img_mask_by_UID finds the object.
        if "label" in table.obs.columns:
            table.obs_names = table.obs["label"].astype(str)
        return table if table.n_obs > 0 else None

    if backend in ("parquet", "csv"):
        data_path = os.path.join(table_zarr_path, f"table.{backend}")
        if not os.path.exists(data_path):
            return None
        df = pd.read_parquet(data_path) if backend == "parquet" else pd.read_csv(data_path)
    elif backend == "json":
        try:
            columns = zarr.open_group(os.path.join(table_zarr_path, "table"), mode="r").attrs.asdict()
        except FileNotFoundError:
            return None
        df = pd.DataFrame.from_dict(columns)
    else:
        raise ValueError(f"Unsupported table backend '{backend}' in {table_zarr_path}")

    if len(df) == 0:
        return None
    index_key = attrs.get("index_key", "label")
    if index_key in df.columns:
        df = df.set_index(index_key)
    df.index = df.index.astype(str)

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return anndata.AnnData(
        X=df[num_cols].to_numpy(dtype="float64"),
        obs=df.drop(columns=num_cols),
        var=pd.DataFrame(index=num_cols),
    )



def merge_feature_tables_from_zarr(
    source: str,
    folder: list[str],
    experiment_setup: dict,
    stainings: dict | None,
    experiment_ID: str,
    result_file_name: str = "1_FeatureLoading",
    analysis_dir: str | None = None,
    feature_table_names: str | list[str] = "features",
    roi_table_name: str = "nuclei_ROI_table",
    label_name: str = "nuclei",
    multiplexing_round: int = 0,
    file_ending: str = ".zarr",
):
    """Load and merge precomputed feature tables stored in OME-Zarr under <round>/tables/<name>.

    Tables can be stored with any ngio backend (AnnData, Parquet, CSV, JSON). Wells whose
    tables hold no objects (typically nothing was segmented there) are skipped and listed.
    """

    import os
    import anndata as ad
    from ez_zarr import ome_zarr

    if analysis_dir is None:
        analysis_dir = source

    multiplexing_round = int(multiplexing_round)

    if isinstance(feature_table_names, str):
        feature_table_names = [feature_table_names]
    if len(feature_table_names) == 0:
        raise ValueError("feature_table_names is empty. Provide at least one table name.")

    def _load_plate_for_round(plate_path: str, round_id: int):
        return ome_zarr.import_plate(plate_path, image_name=str(int(round_id)))

    tables_all = []
    skipped_wells = []

    # `folder` is the {barcode: folder} mapping from make_experiment. A plain list is
    # resolved here the same way, so that a barcode is never paired with a plate by
    # sort order (which is unverifiable and mislabels the whole plate when wrong).
    folder_map = resolve_barcode_folders(
        list(experiment_setup.keys()),
        folder,
        hints=None if isinstance(folder, dict) else get_plate_folder_hints(source),
        verbose=not isinstance(folder, dict),
    )

    for barcode_guess, plate_folder in folder_map.items():
        plate_path = os.path.join(source, plate_folder)
        plate = _load_plate_for_round(plate_path, multiplexing_round)

        wells = plate.get_names()
        well_paths = plate.paths

        meta = experiment_setup[barcode_guess]

        for well, path_in_plate in zip(wells, well_paths):

            if well in meta.keys():
                ad_list = [
                    _read_feature_table(os.path.join(plate_path, path_in_plate, "tables", tname))
                    for tname in feature_table_names
                ]

                # Wells without segmented objects get no table, or a table without data.
                empty = [t for t, ad_t in zip(feature_table_names, ad_list) if ad_t is None]
                if len(empty) == len(ad_list):
                    skipped_wells.append(f"{barcode_guess} {well}")
                    continue
                if empty:
                    raise ValueError(
                        f"Well {well} ({barcode_guess}) has objects in some feature tables but none in {empty}. "
                        "Check that every feature extraction task ran on this well."
                    )

                obs0 = ad_list[0].obs_names
                for j, ad_t in enumerate(ad_list[1:], start=1):
                    if ad_t.n_obs != ad_list[0].n_obs:
                        raise ValueError(
                            f"n_obs mismatch in well {well} between table {feature_table_names[0]} and {feature_table_names[j]}"
                        )
                    if not obs0.equals(ad_t.obs_names):
                        raise ValueError(
                            f"obs_names order mismatch in well {well} between table {feature_table_names[0]} and {feature_table_names[j]}"
                        )

                ad_list_pref = []
                for tname, ad_t in zip(feature_table_names, ad_list):
                    ad_cp = ad_t.copy()
                    ad_cp.var_names = [f"{tname}__{v}" for v in ad_cp.var_names]
                    ad_list_pref.append(ad_cp)

                ad_well = ad.concat(ad_list_pref, axis=1, merge="same", join="outer")
                ad_well = _prefix_vars_with_round(ad_well, multiplexing_round)

                ad_well.obs = ad_well.obs.copy()
                ad_well.obs["Barcode"] = barcode_guess
                ad_well.obs["Well"] = well
                ad_well.obs["PATH"] = path_in_plate
                ad_well.obs["Multiplexing_Round"] = multiplexing_round

                ad_well.obs["Organoid_ID"] = barcode_guess + "-" + well + "-" + ad_well.obs_names.astype(str).values

                exp_info = meta.get(well, [None, None, None, None])
                ad_well.obs["Medium"] = exp_info[0]
                ad_well.obs["ABs"] = exp_info[1]
                ad_well.obs["Cell_line"] = exp_info[2]
                ad_well.obs["Other"] = exp_info[3] if len(exp_info) > 3 else None
                ad_well.obs["Experiment_ID"] = experiment_ID

                tables_all.append(ad_well)

    if skipped_wells:
        print(
            f"Round {multiplexing_round}: skipped {len(skipped_wells)} well(s) without objects "
            f"(no {feature_table_names} table, or an empty one): {', '.join(skipped_wells)}"
        )

    if len(tables_all) == 0:
        raise RuntimeError("No feature tables loaded. Check table names and OME-Zarr structure.")

    ad_all = ad.concat(tables_all, axis=0, merge="same", join="outer", index_unique=None)
    ad_all.obs = ad_all.obs.copy()
    # Layout cells can mix text and numbers (e.g. Medium "Ctrl" and 74), and h5ad can only
    # write object columns that hold strings only.
    obj_cols = ad_all.obs.select_dtypes(include="object").columns
    ad_all.obs[obj_cols] = ad_all.obs[obj_cols].astype(str)
    ad_all.obs_names = ad_all.obs["Organoid_ID"].astype(str)

    ad_all.uns["stainings"] = _stringify_dict_keys(stainings) if stainings is not None else {}
    ad_all.uns["experiment_setup"] = _stringify_dict_keys(experiment_setup)
    ad_all.uns["folders"] = folder_map
    ad_all.uns["source_dir"] = source
    ad_all.uns["table_name"] = roi_table_name
    ad_all.uns["label_name"] = label_name
    ad_all.uns["feature_table_names"] = feature_table_names
    ad_all.uns["multiplexing_round"] = multiplexing_round
    ad_all.uns["experiment_ID"] = experiment_ID
    ad_all.uns["table_dir"] = os.path.join(analysis_dir, "2_Tables")

    save_adata(ad_all, f"{result_file_name}_R{multiplexing_round}")

    return ad_all

def _merge_round_obs(obs_list, obs_names):
    """Combine the obs of several rounds, taking each object's metadata from any round that has it.

    Keeps the columns that exist in every round and agree for the objects the rounds share;
    round-specific ones (e.g. PATH, Multiplexing_Round) are dropped.
    """
    categorical = obs_list[0].select_dtypes("category").columns
    # Compare values, not categories: these differ if e.g. a whole well is missing in one round
    obs_list = [o.astype({c: object for c in o.select_dtypes("category")}) for o in obs_list]
    merged = obs_list[0]
    for obs in obs_list[1:]:
        shared = merged.index.intersection(obs.index)
        same = [c for c in merged.columns if c in obs.columns and merged.loc[shared, c].equals(obs.loc[shared, c])]
        merged = pd.concat([merged[same], obs.loc[obs.index.difference(shared, sort=False), same]])
    # Without any shared object, round-specific columns cannot be told apart by their values
    merged = merged.reindex(obs_names).drop(columns=["PATH", "Multiplexing_Round"], errors="ignore")
    return merged.astype({c: "category" for c in merged.columns.intersection(categorical)})


def merge_feature_tables_from_zarr_rounds(
    source: str,
    folder: list[str],
    experiment_setup: dict,
    stainings: dict | None,
    experiment_ID: str,
    multiplexing_rounds: int | list[int] = 0,
    result_file_name: str = "1_FeatureLoading",
    analysis_dir: str | None = None,
    feature_table_names: str | list[str] = "features",
    roi_table_name: str = "nuclei_ROI_table",
    label_name: str = "nuclei",
    file_ending: str = ".zarr",
    validate_obs_names: bool = False,
    save_merged: bool = True,
    join: str = "outer",
):
    """Load one merged AnnData per round, then concatenate rounds along vars.

    Default behavior matches 1_FeatureExtraction: keep all objects across rounds and fill missing
    round-specific features with NaN.

    Parameters:
    - source (str), folder (dict or list), experiment_setup (dict), stainings (dict or None),
      experiment_ID (str): As in merge_feature_tables_from_zarr.
    - multiplexing_rounds (int or list of int): Round(s) to load.
    - result_file_name (str), analysis_dir (str or None): Output naming and location.
    - feature_table_names (str or list of str): Table(s) to read from each well.
    - roi_table_name (str), label_name (str): Recorded in .uns for later image loading.
    - file_ending (str): Plate folder suffix.
    - validate_obs_names (bool): Require identical obs_names across rounds; only sensible
      with join="inner".
    - save_merged (bool): Write the merged AnnData to disk.
    - join (str): How to combine objects across rounds. "outer" (default) takes the union of
      Organoid_IDs and fills missing round-specific features with NaN; "inner" keeps only
      objects present in every round.

    Returns:
    - ad_all (anndata.AnnData): One object with every requested round's features.
    """

    import anndata as ad

    if isinstance(multiplexing_rounds, int):
        rounds = [multiplexing_rounds]
    else:
        rounds = list(multiplexing_rounds)

    if len(rounds) == 0:
        raise ValueError("multiplexing_rounds is empty. Provide at least one round id.")

    ad_list = []
    for r in rounds:
        ad_r = merge_feature_tables_from_zarr(
            source=source,
            folder=folder,
            experiment_setup=experiment_setup,
            stainings=stainings,
            experiment_ID=experiment_ID,
            result_file_name=result_file_name,
            analysis_dir=analysis_dir,
            feature_table_names=feature_table_names,
            roi_table_name=roi_table_name,
            label_name=label_name,
            multiplexing_round=int(r),
            file_ending=file_ending,
        )
        ad_list.append(ad_r)

    if len(ad_list) == 1:
        ad_all = ad_list[0]
    else:
        if join not in {"inner", "outer"}:
            raise ValueError("join must be 'inner' or 'outer'")

        if join == "inner":
            common = ad_list[0].obs_names
            for ad_r in ad_list[1:]:
                common = common.intersection(ad_r.obs_names)
            if len(common) == 0:
                raise ValueError("No overlapping Organoid_IDs across requested rounds. Use join='outer' to keep union.")
            ad_list = [ad_r[common, :].copy() for ad_r in ad_list]

        if validate_obs_names:
            obs0 = ad_list[0].obs_names
            for j, ad_r in enumerate(ad_list[1:], start=1):
                if not obs0.equals(ad_r.obs_names):
                    raise ValueError(f"obs_names mismatch between rounds {rounds[0]} and {rounds[j]}")

        # join='outer' unions obs_names and fills missing values with NaN
        ad_all = ad.concat(ad_list, axis=1, merge="same", join="outer")
        # concat drops every obs column as soon as one object is missing in a round
        ad_all.obs = _merge_round_obs([ad_r.obs for ad_r in ad_list], ad_all.obs_names)

    ad_all.uns = ad_list[0].uns.copy()
    ad_all.uns["multiplexing_rounds"] = [int(r) for r in rounds]
    ad_all.uns["round_join"] = join

    if save_merged:
        rtag = "-".join([str(int(r)) for r in rounds])
        save_adata(ad_all, f"{result_file_name}_merged_R{rtag}")

    return ad_all