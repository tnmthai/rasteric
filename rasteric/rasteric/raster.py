import os
import re
import json
import math
import shutil
from glob import glob

import numpy as np
import pandas as pd
import geopandas as gpd
from matplotlib import pyplot
import rasterio
from rasterio import transform, features
from rasterio.enums import Resampling, MergeAlg
from rasterio.mask import mask
from rasterio.plot import show, show_hist
from rasterio.warp import calculate_default_transform, reproject as _rasterio_reproject
from rasterstats import zonal_stats
from shapely.geometry import Point

def convpath(file_path):
    """
    Converts backslashes in a file path to forward slashes for cross-platform compatibility.

    Parameters:
    - file_path (str): The original file path string with potential backslashes.

    Returns:
    - str: The file path with backslashes replaced by forward slashes.
    """
    return str(file_path).replace("\\", "/")

def normalize(data):
    """
    Normalize the input data to the range [0, 1].
    """
    min_val = np.min(data)
    max_val = np.max(data)
    return (data - min_val) / (max_val - min_val)

def norm(array):
    """
    Normalizes a given NumPy array to a range between 0 and 1 based on its percentiles.

    Parameters:
    - array (numpy.ndarray): The input array to be normalized.

    How it works:
    1. **Calculate the minimum and maximum**:
        - The function computes the 0.5th percentile as the minimum value and the 99.5th percentile as the maximum value of the input array. This helps to mitigate the influence of outliers on the normalization process.

    2. **Normalize the array**:
        - The normalization formula `(array - min) / (max - min)` is applied to scale the values of the array between 0 and 1. Values below the minimum percentile will be set to 0, and values above the maximum percentile will be set to 1.

    3. **Clamp values**:
        - The normalized values are clamped to ensure they remain within the range of 0 to 1. Any value in the normalized array that is less than 0 is set to 0, and any value greater than 1 is set to 1.

    4. **Return the normalized array**:
        - The function returns the normalized array.

    Example usage:
    normalized_array = norm(np.array([1, 2, 3, 4, 5, 100]))
    """
    pmin = np.percentile(array, 0.5)  
    pmax = np.percentile(array, 99.5)
    result = (array - pmin) / (pmax - pmin)
    result = np.clip(result, 0.0, 1.0)
    return result

def brighten(image, brightness_factor):
    """Brighten the normalized image by scaling pixel values."""
    brightened_image = np.clip(image * brightness_factor, 0, 1)  # Clip to [0, 1]
    return brightened_image

def plot(file, bands=(3, 2, 1), cmap='viridis', title='Raster photo', ax=None, brightness_factor=4):
    """
    Plots a raster image using specified bands and colormap, skipping pixel values of -10000.0 and 65536 from the plot.
    Automatically sets vmin and vmax based on the image data.

    Parameters:
    - file (str): The path to the raster file.
    - bands (tuple): A tuple of band indices to be displayed.
    - cmap (str): The colormap to be used for the plot.
    - title (str): The title of the plot.
    - ax (matplotlib.axes.Axes, optional): An optional axes object to plot on. If not provided, a new figure and axes will be created.
    - brightness_factor (float): Factor to adjust brightness of the image (default is 1, meaning no change).
    """
    # Open the raster file
    with rasterio.open(file) as src:
        # Read specified bands
        if len(bands) == 3:
            image_data = src.read(bands)
        elif len(bands) == 1:
            image_data = src.read(bands)
        else:
            raise ValueError("You must provide 1 or 3 bands to display.")

        # Mask special pixel values
        image_data = np.ma.masked_where((image_data == -10000.0) | (image_data == 65536.0), image_data)



        # Normalize the bands if they are outside the range [0, 1]
        normalized_data = np.stack([normalize(band) for band in image_data]) if np.any((image_data < 0) | (image_data > 1)) else image_data

        # Brighten the normalized data
        brightened_data = np.stack([brighten(band, brightness_factor) for band in normalized_data])

        # Set vmin and vmax based on the non-masked data
        vmin = np.min(brightened_data)
        vmax = np.max(brightened_data)

    # Plot the raster data with calculated vmin and vmax
    return show(brightened_data, cmap=cmap, title=title, ax=ax, vmin=vmin, vmax=vmax)

def contour(file):
    """
    Plots contour lines on a raster image.

    Parameters:
    - file (str): The path to the raster file for which the contours will be plotted.

    How it works:
    1. **Open the raster file**:
        - The function uses `rasterio.open(file)` to open the specified raster file.

    2. **Create a figure and axes**:
        - A new figure and axes are created using `pyplot.subplots`, setting the figure size to 12x12 inches.

    3. **Display the raster image**:
        - The function displays the first band of the raster file using the `show` function with a grayscale colormap (`'Greys_r'`) and no interpolation.

    4. **Plot contour lines**:
        - Contour lines are added to the plot by calling `show` again with the same raster data, enabling contour plotting.

    5. **Show the plot**:
        - The plot is displayed using `pyplot.show()`.

    Example usage:
    contour('T60GVV.tif')
    """
    with rasterio.open(file) as src:
        fig, ax = pyplot.subplots(1, figsize=(12, 12))
        show((src, 1), cmap='Greys_r', interpolation='none', ax=ax)
        show((src, 1), contour=True, ax=ax)
        pyplot.show()


def hist(file, bin=50, title="Histogram"):
    """
    Plots a histogram for the pixel values in a raster file.

    Parameters:
    - file (str): The path to the raster file for which the histogram will be generated.
    - bin (int, optional): The number of bins to divide the pixel values into. Default is 50.
    - title (str, optional): The title of the histogram plot. Default is "Histogram".

    How it works:
    1. **Open the raster file**:
        - The function uses `rasterio.open(file)` to open the specified raster file.

    2. **Generate a histogram**:
        - The `show_hist` function from the `rasterio.plot` module is used to generate the histogram of pixel values. The number of bins is determined by the `bin` parameter.
        - The histogram is displayed as a filled step plot with the following settings:
            - `lw=0.0`: Line width is set to 0, meaning the histogram is filled rather than outlined.
            - `stacked=False`: The histogram is not stacked.
            - `alpha=0.3`: The transparency level of the histogram fill.
            - `histtype='stepfilled'`: The histogram is plotted as filled steps.

    3. **Display the histogram**:
        - The histogram is displayed with the specified title.

    Example usage:
    hist('T60GVV.tif', bin=100, title="Raster Pixel Value Distribution")
    """
    with rasterio.open(file) as src:
        show_hist(
            src, bins=bin, lw=0.0, stacked=False, alpha=0.3,
            histtype='stepfilled', title=title)

def haversine(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """
    Calculate the great-circle distance between two points on the Earth
    specified by their longitude and latitude.

    Parameters:
    - lon1: Longitude of the first point in decimal degrees
    - lat1: Latitude of the first point in decimal degrees
    - lon2: Longitude of the second point in decimal degrees
    - lat2: Latitude of the second point in decimal degrees

    Returns:
    - Distance between the two points in kilometers
    """

    # Convert latitude and longitude from degrees to radians
    lon1_rad = math.radians(lon1)
    lat1_rad = math.radians(lat1)
    lon2_rad = math.radians(lon2)
    lat2_rad = math.radians(lat2)

    # Haversine formula
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad

    a = (math.sin(dlat / 2) ** 2 +
         math.cos(lat1_rad) * math.cos(lat2_rad) * (math.sin(dlon / 2) ** 2))
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    # Radius of the Earth in kilometers (mean radius)
    radius = 6371.0

    # Calculate the distance
    distance = radius * c

    return distance

def list_tif(input_folder):
    """
    List all .tif, .TIF, .tiff, and .TIFF files in the given folder.

    Parameters:
    - input_folder (str): The folder path where the .tif files are stored.

    Returns:
    - list: A list of .tif/.tiff files (case-insensitive).
    """
    # List all files in the folder
    all_files = os.listdir(input_folder)

    # Filter files that end with .tif, .TIF, .tiff, or .TIFF
    tif_files = [f for f in all_files if f.lower().endswith(('.tif', '.tiff'))]

    return tif_files

def extract_band_name(file_path):
    """
    Extracts the substring between the last underscore and the file extension from the file name.
    Example: For 'abc_ddd_red.tif', it returns 'red'.

    Parameters:
    - file_path (str): The full path of the file.

    Returns:
    - str: The extracted band name, or None if no match is found.
    """
    base_name = os.path.splitext(os.path.basename(file_path))[0]

    # Use regex to find the part between the last underscore and the extension
    match = re.search(r'_(\w+)$', base_name)
    if match:
        return match.group(1).lower()
    else:
        return base_name.lower()  # fallback to base name if no match

def stack(input_folder, output_file):
    """
    Stacks multiple raster files in a folder (excluding subfolders) into a single raster file,
    combining their data into separate bands. If a file has multiple bands, all bands are included.
    Band names are derived from the original band names or extracted from the file name (between
    the last underscore and the file extension).

    Parameters:
    - input_folder (str): The folder path containing the raster files to be stacked.
    - output_file (str): The file path for the output stacked raster.

    Returns:
    - str: The file path of the created stacked raster file.
    """
    input_files = list_tif(input_folder)

    if not input_files:
        raise ValueError("No TIFF files found in the input folder.")

    all_bands = []
    band_names = []

    # Collect all bands and their names from all input files
    for file in input_files:
        with rasterio.open(os.path.join(input_folder, file)) as src:
            file_band_count = src.count  # Number of bands in the file
            extracted_name = extract_band_name(file)

            # Loop through each band in the current file
            for i in range(1, file_band_count + 1):
                all_bands.append(src.read(i))

                # Try to get the band description, if available, otherwise use extracted name
                band_desc = src.descriptions[i - 1]
                if band_desc:
                    band_names.append(band_desc)
                else:
                    band_names.append(f"{extracted_name}_band{i}")

    # Read metadata from the first file
    with rasterio.open(os.path.join(input_folder,input_files[0])) as src0:
        meta = src0.meta

    # Update metadata to reflect the total number of bands across all files
    meta.update(count=len(all_bands))

    # Create the output stacked raster file
    with rasterio.open(output_file, 'w', **meta) as dst:
        for idx, band_data in enumerate(all_bands):
            dst.write(band_data, idx + 1)  # Write each band
            dst.set_band_description(idx + 1, band_names[idx])  # Set band description

    return output_file

def bandnames(input_raster, band_names):
    """
    Updates the band descriptions of an existing raster file.

    Parameters:
    - input_raster (str): The file path of the raster file whose band names will be updated.
    - band_names (list): A list of new names for the bands in the raster file.
                         The length of this list must match the number of bands in the raster.

    How it works:
    1. **Open Raster File**: The function opens the specified raster file in read/write mode ('r+').

    2. **Update Band Names**: It assigns the provided `band_names` as descriptions for the bands in the raster file.
       The descriptions are stored as a tuple.

    3. **Ensure Matching Length**: It is the user's responsibility to ensure that the length of `band_names`
       matches the number of bands in the raster file; otherwise, an error may occur.

    Example usage:
    bandnames('example_raster.tif', ['Band 1', 'Band 2', 'Band 3'])
    """
    with rasterio.open(input_raster, 'r+') as src:
        src.descriptions = tuple(band_names)



def getFeatures(geo):
    """
    Parses features from a GeoDataFrame to a format compatible with rasterio.

    Parameters:
    - geo (GeoDataFrame): A GeoDataFrame containing geospatial features.

    Returns:
    - List[dict]: A list containing geometries extracted from the GeoDataFrame.

    How it works:
    1. **Convert to JSON**: The function converts the GeoDataFrame to a JSON format using the `to_json` method.

    2. **Extract Geometry**: It then parses the JSON to retrieve the geometry of the first feature.
       This is done by accessing the 'features' key in the JSON dictionary and extracting the geometry
       of the first feature in the list.

    Note:
    - The function currently returns only the geometry of the first feature. If the GeoDataFrame contains
      multiple features and you want all of them, you may need to modify the function to iterate over all features.

    Example usage:
    features = getFeatures(my_geodataframe)
    """
    import json
    return [json.loads(geo.to_json())['features'][0]['geometry']]


def clip(raster_file, shapefile, output_file, epsg_code=None):
    """
    Clips a raster file using a shapefile and saves the output to a specified file.

    Parameters:
    - raster_file (str): Path to the input raster file.
    - shapefile (str): Path to the shapefile used for clipping.
    - output_file (str): Path to the output file where the clipped raster will be saved.
    - epsg_code (int, optional): EPSG code for the coordinate reference system of the output.
      If None, the EPSG code of the input file will be used.

    Returns:
    - None: The function saves the clipped raster to the specified output file.
    """
    # Read the shapefile to get geometries for clipping
    geo = gpd.read_file(shapefile)
    coords = geo.geometry.values  # Get the geometries

    # Open the input raster
    with rasterio.open(raster_file) as src:
        # Clip the raster with the shapefile's geometry
        out_img, out_transform = mask(dataset=src, shapes=coords, crop=True)

        # Copy the metadata
        out_meta = src.meta.copy()
        band_names = src.descriptions

        # Use the input raster's EPSG code if epsg_code is None
        if epsg_code is None:
            epsg_code = src.crs.to_epsg()

        # Update metadata
        out_meta.update({
            "driver": "GTiff",
            "height": out_img.shape[1],
            "width": out_img.shape[2],
            "transform": out_transform,
            "crs": f"EPSG:{epsg_code}",
        })

    # Save the clipped raster to the specified output file
    with rasterio.open(output_file, "w", **out_meta) as dest:
        dest.write(out_img)

    # Set band names if provided
    if band_names:
        bandnames(output_file, band_names)


# def extract(rf, shp, all_touched=False):
#     """
#     Extracts raster values at the locations of features in a shapefile.

#     Parameters:
#     - rf (str): Path to the input raster file.
#     - shp (str): Path to the shapefile containing geometries for extraction.
#     - all_touched (bool, optional): If True, all pixels touched by the geometry will be included.
#                                      If False, only the pixels that are completely within the geometry are extracted. Default is False.

#     Returns:
#     - gdf_extracted (GeoDataFrame): A GeoDataFrame containing the extracted raster values and their corresponding geometries.

#     How it works:
#     1. **Read Shapefile**: The function reads the specified shapefile using GeoPandas to obtain geometries for extraction.

#     2. **Open Raster**: The raster file is opened using Rasterio to access its pixel values.

#     3. **Initialize Lists**: Empty lists are initialized to store pixel coordinates and the extracted data.

#     4. **Iterate Through Features**: The function iterates through each feature in the GeoDataFrame:
#         - **Mask Creation**: A mask is created based on the feature geometry to determine which pixels are within or touched by the geometry.
#         - **Data Extraction**: For each band in the raster, the pixel values are extracted using the mask and stored in a dictionary.
#         - **Coordinate Calculation**: The row and column indices of the masked pixels are obtained, and their geographical coordinates are calculated.
#         - **DataFrame Creation**: A DataFrame is created for the extracted raster values, and attributes from the shapefile are included.

#     5. **Combine DataFrames**: All extracted DataFrames are concatenated into a single GeoDataFrame.

#     Example usage:
#     extracted_data = extract('input_raster.tif', 'features.shp', all_touched=True)
#     """
#     gdf = gpd.read_file(shp)
#     src = rasterio.open(rf)
#     pixel_coords = []
#     extracted_data = []

#     for idx, row in gdf.iterrows():
#         geom = row.geometry
#         attributes = row.to_dict()  # Get all columns as a dictionary

#         mask = rasterio.features.geometry_mask([geom], src.shape, transform=src.transform, invert=True, all_touched=all_touched)
#         data = {}
#         for i in range(src.count):
#             band = src.read(i + 1, masked=True)[mask]
#             column_name = f'band_{i+1}'
#             data[column_name] = band.flatten()

#         row, col = np.where(mask == True)
#         coords = [Point(src.xy(r, c)) for r, c in zip(row, col)]

#         # Create a DataFrame for the extracted data
#         extracted_df = pd.DataFrame(data)

#         # Include all shapefile columns as attributes
#         for key, value in attributes.items():
#             extracted_df[key] = value

#         extracted_df['geometry'] = coords

#         extracted_data.append(extracted_df)

#     gdf_extracted = pd.concat(extracted_data, ignore_index=True)
#     gdf_extracted = gpd.GeoDataFrame(gdf_extracted, geometry='geometry', crs=src.crs)

#     return gdf_extracted

def extract(input_data, shp, output_csv=None, all_touched=False):
    """
    Extracts data (raster or CSV) based on a shapefile and saves the output to a CSV file.

    Parameters:
    - input_data (str): Path to the input data file (raster or CSV).
    - shp (str): Path to the shapefile containing geometries for extraction.
    - output_csv (str): Path to the output CSV file.
    - all_touched (bool): If True, includes all pixels touched by the geometry (for rasters).

    Returns:
    - output_csv (str): Path to the output CSV file.
    """
    # Determine the input file type
    input_ext = os.path.splitext(input_data)[1].lower()
    if output_csv is None:
        output_csv = f"output_{os.path.splitext(os.path.basename(input_data))[0]}.csv"

    # Step 1: Load the shapefile
    gdf = gpd.read_file(shp)

    if input_ext in ['.tif', '.tiff']:  # Handle raster input
        print("Processing raster file...")
        src = rasterio.open(input_data)
        extracted_data = []

        for idx, row in gdf.iterrows():
            geom = row.geometry
            attributes = row.to_dict()  # Get all shapefile attributes

            # Create a mask for the geometry
            mask = rasterio.features.geometry_mask(
                [geom],
                src.shape,
                transform=src.transform,
                invert=True,
                all_touched=all_touched
            )
            data = {}
            for i in range(src.count):  # Process each raster band
                band = src.read(i + 1, masked=True)[mask]
                data[f'band_{i+1}'] = band.flatten()

            # Get coordinates of masked pixels
            rows, cols = np.where(mask)
            coords = [Point(src.xy(r, c)) for r, c in zip(rows, cols)]

            # Create a DataFrame for extracted data
            extracted_df = pd.DataFrame(data)
            for key, value in attributes.items():
                extracted_df[key] = value
            extracted_df['geometry'] = coords

            extracted_data.append(extracted_df)

        # Combine all extracted data
        gdf_extracted = pd.concat(extracted_data, ignore_index=True)
        gdf_extracted = gpd.GeoDataFrame(gdf_extracted, geometry='geometry', crs=src.crs)

    elif input_ext in ['.csv']:  # Handle CSV input
        print("Processing CSV file...")
        data = pd.read_csv(input_data)

        # Standardize column names to lowercase for case-insensitive matching
        data.columns = data.columns.str.lower()

        # Attempt to find latitude and longitude column names
        possible_lat_names = ['lat', 'latitude']
        possible_lon_names = ['lon', 'longitude']

        # Match latitude and longitude column names dynamically
        lat_col = next((col for col in possible_lat_names if col in data.columns), None)
        lon_col = next((col for col in possible_lon_names if col in data.columns), None)

        if not lat_col or not lon_col:
            raise ValueError(
                "CSV must contain valid latitude and longitude columns. "
                f"Expected one of {possible_lat_names} for latitude and {possible_lon_names} for longitude."
            )

        # Convert CSV to GeoDataFrame
        geometry = [Point(xy) for xy in zip(data[lon_col], data[lat_col])]
        gdf_extracted = gpd.GeoDataFrame(data, geometry=geometry)
        gdf_extracted.set_crs(epsg=4326, inplace=True)  # Assuming WGS84
        gdf_extracted = gdf_extracted.to_crs(gdf.crs)  # Match CRS of shapefile

    else:
        raise ValueError("Unsupported input data format. Only .tif, .tiff, and .csv are supported.")

    # Step 2: Perform spatial join between extracted data and shapefile geometries
    joined = gpd.sjoin(gdf_extracted, gdf, how='inner', predicate='within')

    # Step 3: Save the output to a CSV file
    joined.drop(columns='geometry').to_csv(output_csv, index=False)
    print(f"Output saved to: {output_csv}")
    return output_csv


def savetif(output, gdf, colname='FVC', input_raster=None, resolution=10, dtype=rasterio.float32):
    """
    Saves a GeoDataFrame as a raster file (GeoTIFF) by rasterizing its geometries.

    Parameters:
    - output (str): Path to the output raster file.
    - gdf (GeoDataFrame): A GeoDataFrame containing the geometries to be rasterized.
    - colname (str, optional): The name of the column in the GeoDataFrame whose values will be used to populate the raster. Default is 'FVC'.
    - input_raster (str, optional): Path to an input raster file to obtain resolution from. If not provided, the specified resolution will be used.
    - resolution (int, optional): Desired resolution for the output raster in the same units as the geometries. Default is 10.
    - dtype: Data type of the raster values. Default is `rasterio.float32`.

    Returns:
    - None: The function writes a raster file at the specified output path.

    How it works:
    1. **Bounding Box Calculation**: The function calculates the bounding box of the provided GeoDataFrame to determine the extent of the raster.

    2. **Resolution Determination**: If an input raster is provided, the function retrieves its resolution; otherwise, it uses the specified default resolution.

    3. **Output Raster Metadata**: The function prepares metadata for the output raster, including its dimensions, data type, coordinate reference system (CRS), and transform based on the bounding box.

    4. **Rasterization**: The geometries in the GeoDataFrame are rasterized using the specified column's values:
        - A generator of geometry-value pairs is created.
        - The `rasterio.features.rasterize` function is called to create a raster array from these geometries.
        - The background value is set to 255, and the rasterization method is specified.

    5. **Writing the Raster**: The resulting raster array is written to the output file.

    Example usage:
    savetif('output_raster.tif', gdf, colname='Vegetation_Index', input_raster='input.tif', resolution=10)
    """
    bbox = gdf.total_bounds
    xmin, ymin, xmax, ymax = bbox

    if input_raster:
        with rasterio.open(input_raster) as src:
            res = src.res[0]
    else:
        res = resolution  # Default desired resolution

    w = int(xmax - xmin) // res
    h = int(ymax - ymin) // res
    out_meta = {
        "driver": "GTiff",
        "dtype": dtype,
        "height": h,
        "width": w,
        "count": 1,
        "crs": gdf.crs,
        "transform": transform.from_bounds(xmin, ymin, xmax, ymax, w, h),
        "compress": 'lzw'
    }
    with rasterio.open(output, 'w+', **out_meta) as out:
        out_arr = out.read(1)

        # This is where we create a generator of geom, value pairs to use in rasterizing
        shapes = ((geom, value)
                  for geom, value in zip(gdf.geometry, gdf[colname]))
        burned = features.rasterize(shapes, out=out_arr,
                                    out_shape=out.shape,
                                    transform=out.transform,
                                    all_touched=True,
                                    fill=255,   # Background value
                                    merge_alg=MergeAlg.replace,
                                    dtype=dtype)

        out.write_band(1, burned)

def mergecsv(path, outfile='combined_all.csv'):
    """
    Merges all CSV files in a directory into a single CSV file.

    Parameters:
    - path (str): The directory where CSV files are located.
    - outfile (str, optional): The name of the output merged CSV file. Default is 'combined_all.csv'.

    How it works:
    1. **Get a list of CSV files**:
        - The `glob` function is used to search the directory (specified by `path`) for all `.csv` files and returns their file paths.

    2. **Initialize an empty DataFrame**:
        - An empty DataFrame `df` is created to store the merged data from all CSV files.

    3. **Loop through each CSV file and merge them**:
        - The function iterates over each CSV file in the list of files.
        - Each file is read into a temporary DataFrame (`df0`) using `pd.read_csv`.
        - The contents of `df0` are concatenated with the existing data in `df` using `pd.concat`. This accumulates data from all CSV files.

    4. **Reset the index of the merged DataFrame**:
        - The index of the merged DataFrame is reset using `df.reset_index(drop=True)` to ensure that it is sequential and doesn't retain any index from the original CSV files.

    5. **Print the shape of the merged DataFrame**:
        - It prints the shape (rows, columns) of the final merged DataFrame, giving the user a quick summary of how many rows and columns it contains.

    6. **Save the merged DataFrame to a CSV file**:
        - The merged DataFrame is saved to the output file (`outfile`) using `df.to_csv`. The default name is 'combined_all.csv', but you can specify a different name.

    Example usage:
    merged_df = mergecsv('/path/to/csv_files')
    """
    # Get a list of CSV files using glob
    files = glob(path + "/*.csv")

    # Check if any CSV files are found
    if not files:
        print("No CSV files found in the specified directory.")
        return None  # Return None if no files are found

    # Initialize an empty DataFrame to store the merged data
    df = pd.DataFrame()

    # Loop through each CSV file and merge them into df
    for f in files:
        try:
            df0 = pd.read_csv(f)
            df = pd.concat([df, df0], ignore_index=True)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    # Reset the index of the merged DataFrame
    df.reset_index(drop=True, inplace=True)

    # Print the shape of the merged DataFrame
    print("Shape of the merged DataFrame:", df.shape)

    # Save the merged DataFrame to a CSV file
    df.to_csv(outfile, index=False)

    return df  # Return the merged DataFrame



def align_to_shp(input_tif, source_shp, output_tif):
    """
    Reprojects a GeoTIFF file to match the coordinate reference system (CRS) of a shapefile.

    This function reads the CRS from a specified shapefile and uses it to reproject
    a GeoTIFF file. The reprojected raster is saved to a new file, preserving the
    original data while transforming its coordinate system.

    Parameters:
    -----------
    input_tif : str
        Path to the input GeoTIFF file that needs its CRS changed.
    source_shp : str
        Path to the shapefile whose CRS will be used as the target projection.
    output_tif : str
        Path where the reprojected GeoTIFF file will be saved.

    Returns:
    --------
    None
        Prints a confirmation message with the new CRS after successful execution.

    Required Dependencies:
    ---------------------
    - geopandas (as gpd)
    - rasterio
    - rasterio.warp.calculate_default_transform
    - rasterio.warp.reproject
    - rasterio.enums.Resampling

    Example:
    --------
    >>> align_to_shp('input.tif', 'reference.shp', 'output.tif')
    CRS of the new .tif file set to: EPSG:4326
    """
    # Load the CRS from the shapefile
    gdf = gpd.read_file(source_shp)
    shp_crs = gdf.crs

    # Open the original .tif file
    with rasterio.open(input_tif) as src:
        # Calculate the transform and metadata for the new CRS
        transform, width, height = calculate_default_transform(
            src.crs, shp_crs, src.width, src.height, *src.bounds)
        kwargs = src.meta.copy()
        kwargs.update({
            'crs': shp_crs,
            'transform': transform,
            'width': width,
            'height': height
        })

        # Create the output .tif file with the new CRS
        with rasterio.open(output_tif, 'w', **kwargs) as dst:
            for i in range(1, src.count + 1):
                _rasterio_reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=shp_crs,
                    resampling=Resampling.nearest
                )

    print(f"CRS of the new .tif file set to: {shp_crs}")


def ndvi(raster_file, output_file, red_band=3, nir_band=4):
    """
    Calculates the Normalized Difference Vegetation Index (NDVI) from red and near-infrared (NIR) bands
    and saves the output as a raster file.

    Parameters:
    raster_file (str): Path to the input raster file containing the bands.
    output_file (str): Path to the output raster file where the NDVI values will be saved.
    red_band (int, optional): The band index for the red band (1-based index). Default is 3.
    nir_band (int, optional): The band index for the near-infrared (NIR) band (1-based index). Default is 4.

    Returns:
    str: The path to the output NDVI raster file.
    """
    # Open the raster file
    with rasterio.open(raster_file) as src:
        # Read the specified bands (note that rasterio uses 1-based indexing)
        red = src.read(red_band)
        nir = src.read(nir_band)

        # Prepare metadata for the output NDVI raster
        meta = src.meta.copy()
        meta.update({
            'count': 1,                  # Only one band for NDVI
            'dtype': 'float32',          # Set the data type for NDVI
            'compress': 'lzw',           # Optional: compression method
        })

    # Avoid division by zero
    np.seterr(divide='ignore', invalid='ignore')

    # Calculate NDVI
    ndvi = (nir - red) / (nir + red)

    # Handle NaN values by setting them to -10
    ndvi = np.nan_to_num(ndvi, nan=-10.0)

    # Set NDVI values > 1 or < -1 to -10
    ndvi[(ndvi > 1) | (ndvi < -1)] = -10

    # Save the NDVI as a raster file
    with rasterio.open(output_file, 'w', **meta) as dst:
        dst.write(ndvi, 1)  # Write NDVI to the first band

    return output_file





def zonalstats(raster_file, vector_file, stats=['mean', 'max', 'min', 'std']):
    """
    Calculates zonal statistics for each polygon in a vector file based on the values of a raster file.

    Parameters:
    raster_file (str): Path to the input raster file.
    vector_file (str): Path to the input vector file (shapefile or GeoJSON).
    stats (list): A list of statistics to calculate (default is ['mean', 'max', 'min', 'std']).
                  Other options include 'sum', 'median', 'count', 'range', 'nodata', 'percentile_X' (where X is a number), etc.

    Returns:
    GeoDataFrame: A GeoDataFrame containing the original vector file and the calculated statistics.
    """
    # Load the vector file
    vector_data = gpd.read_file(vector_file)

    # Calculate zonal statistics
    zone_stats = zonal_stats(vector_file, raster_file, stats=stats, geojson_out=True)

    # Convert the zonal stats into a GeoDataFrame
    stats_gdf = gpd.GeoDataFrame.from_features(zone_stats)

    # Merge the statistics with the original vector data
    result = vector_data.merge(stats_gdf, on='geometry', how='left')

    return result

def convras(raster_file, output_shapefile, field_name='value'):
    """
    Converts a raster file to a vector format (polygons) and saves it as a shapefile.

    Parameters:
    raster_file (str): Path to the input raster file.
    output_shapefile (str): Path to save the output vector (shapefile).
    field_name (str): The name of the attribute field in the output shapefile to store raster values (default is 'value').

    Returns:
    None
    """
    # Open the raster file
    with rasterio.open(raster_file) as src:
        # Read the raster data
        image = src.read(1)  # Assuming single-band raster
        transform = src.transform

        # Mask out nodata values if any
        mask = image != src.nodata

        # Generate shapes (polygons) from the raster data
        results = (
            {'properties': {field_name: v}, 'geometry': s}
            for s, v in features.shapes(image, mask=mask, transform=transform)
        )

        # Convert results to a list of geometries
        geoms = list(results)

    # Convert geometries to a GeoDataFrame
    gdf = gpd.GeoDataFrame.from_features(geoms, crs=src.crs)

    # Save the vector data to a shapefile
    gdf.to_file(output_shapefile, driver='ESRI Shapefile')

def resample(input_raster, output_raster, scale_factor=2, resampling_method='bilinear'):
    """
    Resamples a raster to a different resolution using a given scale factor.

    Parameters:
    input_raster (str): Path to the input raster file.
    output_raster (str): Path to save the resampled raster file.
    scale_factor (float): The scale factor by which to adjust the resolution (default is 2).
                          Values greater than 1 increase resolution (downsampling), and
                          values less than 1 decrease resolution (upsampling).
    resampling_method (str): The resampling method to use (default is 'bilinear'). Other options include
                             'nearest', 'cubic', 'lanczos', etc.

    Returns:
    None
    """
    # Map resampling method to rasterio's Resampling enum
    resampling_methods = {
        'nearest': Resampling.nearest,
        'bilinear': Resampling.bilinear,
        'cubic': Resampling.cubic,
        'lanczos': Resampling.lanczos
    }

    if resampling_method not in resampling_methods:
        raise ValueError(f"Invalid resampling method. Choose from {list(resampling_methods.keys())}")

    with rasterio.open(input_raster) as src:
        # Calculate the new dimensions based on the scale factor
        new_width = int(src.width * scale_factor)
        new_height = int(src.height * scale_factor)

        # Calculate the transform for the new raster
        new_transform = src.transform * src.transform.scale(
            (src.width / new_width),
            (src.height / new_height)
        )

        # Update metadata with new width, height, and transform
        kwargs = src.meta.copy()
        kwargs.update({
            'width': new_width,
            'height': new_height,
            'transform': new_transform
        })

        # Resample and save the output raster
        with rasterio.open(output_raster, 'w', **kwargs) as dst:
            for i in range(1, src.count + 1):
                # Read the data from the source
                data = src.read(i, out_shape=(new_height, new_width), resampling=resampling_methods[resampling_method])

                # Write the resampled data to the destination
                dst.write(data, i)

def stats(raster_file):
    """
    Calculates basic statistics (min, max, mean, std) for a raster file.

    Parameters:
    raster_file (str): Path to the input raster file.

    Returns:
    dict: A dictionary containing the min, max, mean, and standard deviation of the raster.
    """
    with rasterio.open(raster_file) as src:
        # Read the raster data (assuming single-band raster)
        data = src.read(1)

        # Mask out nodata values (if any)
        data = np.ma.masked_equal(data, src.nodata)

        # Calculate statistics
        stats_dict = {
            'min': np.min(data),
            'max': np.max(data),
            'mean': np.mean(data),
            'std': np.std(data)
        }

        return stats_dict

def reproject(input_raster, output_raster, target_crs):
    """
    Reprojects a raster file to a specified coordinate reference system (CRS).

    Parameters:
    - input_raster (str): Path to the input raster file.
    - output_raster (str): Path to save the reprojected raster file.
    - target_crs (str or int): The target CRS. Can be an EPSG code (e.g. 4326),
      a CRS string (e.g. 'EPSG:4326'), or a rasterio CRS object.

    Returns:
    - str: The path to the output reprojected raster file.

    Example usage:
    reproject('input.tif', 'output.tif', 'EPSG:4326')
    reproject('input.tif', 'output.tif', 32648)
    """
    with rasterio.open(input_raster) as src:
        # Normalize target_crs
        if isinstance(target_crs, int):
            target_crs = f'EPSG:{target_crs}'

        # Calculate the transform and dimensions for the new CRS
        transform, width, height = calculate_default_transform(
            src.crs, target_crs, src.width, src.height, *src.bounds)

        # Update metadata
        kwargs = src.meta.copy()
        kwargs.update({
            'crs': target_crs,
            'transform': transform,
            'width': width,
            'height': height
        })

        with rasterio.open(output_raster, 'w', **kwargs) as dst:
            for i in range(1, src.count + 1):
                _rasterio_reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.nearest
                )

    return output_raster


# ============================================================================
# Vegetation Indices
# ============================================================================

def evi(raster_file, output_file, nir_band=4, red_band=3, blue_band=2, G=2.5, C1=6.0, C2=7.5, L=1.0):
    """
    Computes the Enhanced Vegetation Index (EVI).

    EVI = G * (NIR - RED) / (NIR + C1*RED - C2*BLUE + L)

    Parameters:
    - raster_file (str): Path to the input raster file.
    - output_file (str): Path to save the EVI raster.
    - nir_band (int): Band number for Near Infrared (default 4).
    - red_band (int): Band number for Red (default 3).
    - blue_band (int): Band number for Blue (default 2).
    - G (float): Gain factor (default 2.5).
    - C1 (float): Coefficient 1 (default 6.0).
    - C2 (float): Coefficient 2 (default 7.5).
    - L (float): Canopy background adjustment (default 1.0).

    Returns:
    - str: Path to the output EVI raster file.
    """
    with rasterio.open(raster_file) as src:
        nir = src.read(nir_band).astype(np.float32).copy()
        red = src.read(red_band).astype(np.float32).copy()
        blue = src.read(blue_band).astype(np.float32).copy()

        numerator = nir - red
        denominator = nir + C1 * red - C2 * blue + L
        evi_data = G * (numerator / denominator)
        evi_data = np.clip(evi_data, -1, 1)

        # Handle nodata
        nodata_mask = (nir == src.nodata) | (red == src.nodata) | (blue == src.nodata)
        evi_data[nodata_mask] = np.nan

        meta = src.meta.copy()
        meta.update(count=1, dtype='float32', nodata=np.nan)

        with rasterio.open(output_file, 'w', **meta) as dst:
            dst.write(evi_data, 1)

    return output_file


def savi(raster_file, output_file, nir_band=4, red_band=3, L=0.5):
    """
    Computes the Soil-Adjusted Vegetation Index (SAVI).

    SAVI = ((NIR - RED) / (NIR + RED + L)) * (1 + L)

    Parameters:
    - raster_file (str): Path to the input raster file.
    - output_file (str): Path to save the SAVI raster.
    - nir_band (int): Band number for Near Infrared (default 4).
    - red_band (int): Band number for Red (default 3).
    - L (float): Soil brightness correction factor (default 0.5).

    Returns:
    - str: Path to the output SAVI raster file.
    """
    with rasterio.open(raster_file) as src:
        nir = src.read(nir_band).astype(np.float32).copy()
        red = src.read(red_band).astype(np.float32).copy()

        savi_data = ((nir - red) / (nir + red + L)) * (1 + L)
        savi_data = np.clip(savi_data, -1, 1)

        nodata_mask = (nir == src.nodata) | (red == src.nodata)
        savi_data[nodata_mask] = np.nan

        meta = src.meta.copy()
        meta.update(count=1, dtype='float32', nodata=np.nan)

        with rasterio.open(output_file, 'w', **meta) as dst:
            dst.write(savi_data, 1)

    return output_file


def ndwi(raster_file, output_file, green_band=3, swir_band=11):
    """
    Computes the Normalized Difference Water Index (NDWI).

    NDWI = (GREEN - SWIR) / (GREEN + SWIR)

    Used for:
    - Water body detection
    - Surface water mapping
    - Flood monitoring

    Parameters:
    - raster_file (str): Path to the input raster file.
    - output_file (str): Path to save the NDWI raster.
    - green_band (int): Band number for Green (default 3).
    - swir_band (int): Band number for SWIR (default 11).

    Returns:
    - str: Path to the output NDWI raster file.
    """
    with rasterio.open(raster_file) as src:
        green = src.read(green_band).astype(np.float32).copy()
        swir = src.read(swir_band).astype(np.float32).copy()

        ndwi_data = (green - swir) / (green + swir)
        ndwi_data = np.clip(ndwi_data, -1, 1)

        nodata_mask = (green == src.nodata) | (swir == src.nodata)
        ndwi_data[nodata_mask] = np.nan

        meta = src.meta.copy()
        meta.update(count=1, dtype='float32', nodata=np.nan)

        with rasterio.open(output_file, 'w', **meta) as dst:
            dst.write(ndwi_data, 1)

    return output_file


def gndvi(raster_file, output_file, nir_band=4, green_band=3):
    """
    Computes the Green Normalized Difference Vegetation Index (GNDVI).

    GNDVI = (NIR - GREEN) / (NIR + GREEN)

    More sensitive to chlorophyll content than NDVI.

    Parameters:
    - raster_file (str): Path to the input raster file.
    - output_file (str): Path to save the GNDVI raster.
    - nir_band (int): Band number for Near Infrared (default 4).
    - green_band (int): Band number for Green (default 3).

    Returns:
    - str: Path to the output GNDVI raster file.
    """
    with rasterio.open(raster_file) as src:
        nir = src.read(nir_band).astype(np.float32).copy()
        green = src.read(green_band).astype(np.float32).copy()

        gndvi_data = (nir - green) / (nir + green)
        gndvi_data = np.clip(gndvi_data, -1, 1)

        nodata_mask = (nir == src.nodata) | (green == src.nodata)
        gndvi_data[nodata_mask] = np.nan

        meta = src.meta.copy()
        meta.update(count=1, dtype='float32', nodata=np.nan)

        with rasterio.open(output_file, 'w', **meta) as dst:
            dst.write(gndvi_data, 1)

    return output_file


def ndmi(raster_file, output_file, nir_band=8, swir_band=11):
    """
    Computes the Normalized Difference Moisture Index (NDMI).

    NDMI = (NIR - SWIR) / (NIR + SWIR)

    Used for:
    - Vegetation water content
    - Drought monitoring
    - Forest health assessment

    Parameters:
    - raster_file (str): Path to the input raster file.
    - output_file (str): Path to save the NDMI raster.
    - nir_band (int): Band number for Near Infrared (default 8).
    - swir_band (int): Band number for SWIR (default 11).

    Returns:
    - str: Path to the output NDMI raster file.
    """
    with rasterio.open(raster_file) as src:
        nir = src.read(nir_band).astype(np.float32).copy()
        swir = src.read(swir_band).astype(np.float32).copy()

        ndmi_data = (nir - swir) / (nir + swir)
        ndmi_data = np.clip(ndmi_data, -1, 1)

        nodata_mask = (nir == src.nodata) | (swir == src.nodata)
        ndmi_data[nodata_mask] = np.nan

        meta = src.meta.copy()
        meta.update(count=1, dtype='float32', nodata=np.nan)

        with rasterio.open(output_file, 'w', **meta) as dst:
            dst.write(ndmi_data, 1)

    return output_file


# ============================================================================
# Mosaic
# ============================================================================

def mosaic(input_folder, output_file, method='last'):
    """
    Merges multiple raster files in a folder into a single raster.

    Unlike stack() which creates multi-band output, mosaic() spatially
    merges tiles into one continuous raster.

    Parameters:
    - input_folder (str): Folder containing raster files to merge.
    - output_file (str): Path for the output merged raster.
    - method (str): Overlap resolution method:
        - 'first': Use value from first file
        - 'last': Use value from last file (default)
        - 'min': Use minimum value
        - 'max': Use maximum value

    Returns:
    - str: Path to the output merged raster file.
    """
    input_files = sorted(glob(os.path.join(input_folder, '*.tif')) +
                         glob(os.path.join(input_folder, '*.TIF')) +
                         glob(os.path.join(input_folder, '*.tiff')) +
                         glob(os.path.join(input_folder, '*.TIFF')))

    if not input_files:
        raise ValueError("No TIFF files found in the input folder.")

    # Read all datasets
    src_files = [rasterio.open(f) for f in input_files]

    # Use rasterio.merge
    from rasterio.merge import merge
    merge_method = {'first': 'first', 'last': 'last', 'min': 'min', 'max': 'max'}
    merged_data, merged_transform = merge(src_files, method=merge_method.get(method, 'last'))

    # Update metadata
    meta = src_files[0].meta.copy()
    meta.update(
        driver='GTiff',
        height=merged_data.shape[1],
        width=merged_data.shape[2],
        transform=merged_transform,
        count=merged_data.shape[0]
    )

    with rasterio.open(output_file, 'w', **meta) as dst:
        dst.write(merged_data)

    # Close source files
    for src in src_files:
        src.close()

    return output_file


# ============================================================================
# Raster Calculator (Band Math)
# ============================================================================

def calc(expression, inputs, output_file, output_dtype='float32'):
    """
    Evaluates a band math expression on raster files.

    Parameters:
    - expression (str): Mathematical expression using band names.
        Band names can be:
        - File paths: '(B4.tif - B3.tif) / (B4.tif + B3.tif)'
        - Short names mapped via inputs dict
    - inputs (dict or list): 
        - dict: Maps variable names to file paths, e.g. {'B4': 'nir.tif', 'B3': 'red.tif'}
        - list: File paths, referenced as B1, B2, ... in expression
    - output_file (str): Path to save the result.
    - output_dtype (str): Output data type (default 'float32').

    Returns:
    - str: Path to the output raster file.

    Example:
        # Using dict mapping
        raster.calc(
            '(B8 - B4) / (B8 + B4)',
            inputs={'B8': 'nir.tif', 'B4': 'red.tif'},
            output='ndvi.tif'
        )

        # Using list (auto-named B1, B2, ...)
        raster.calc(
            '(B1 - B2) / (B1 + B2)',
            inputs=['nir.tif', 'red.tif'],
            output='ndvi.tif'
        )
    """
    # Build variable mapping
    if isinstance(inputs, list):
        var_map = {f'B{i+1}': f for i, f in enumerate(inputs)}
    elif isinstance(inputs, dict):
        var_map = inputs
    else:
        raise ValueError("inputs must be a list or dict")

    # Read all input rasters
    data = {}
    meta = None
    for var_name, file_path in var_map.items():
        with rasterio.open(file_path) as src:
            data[var_name] = src.read(1).astype(np.float32).copy()
            if meta is None:
                meta = src.meta.copy()

    # Evaluate expression
    # Replace variable names with numpy array references
    safe_expr = expression
    # Sort by length descending to avoid partial replacement
    for var_name in sorted(data.keys(), key=len, reverse=True):
        safe_expr = safe_expr.replace(var_name, f'data["{var_name}"]')

    result = eval(safe_expr, {'data': data, 'np': np, '__builtins__': {}})

    # Write output
    meta.update(count=1, dtype=output_dtype, nodata=np.nan)
    result = result.astype(output_dtype).copy()
    result[np.isinf(result)] = np.nan

    with rasterio.open(output_file, 'w', **meta) as dst:
        dst.write(result, 1)

    return output_file


def bandmath(input_file, equation, output_file, output_dtype='float32'):
    """
    Applies band math using band numbers (B1, B2, B3, ...).

    Parameters:
    - input_file (str): Path to a multi-band raster file.
    - equation (str): Expression using B1, B2, B3, ... for bands.
    - output_file (str): Path to save the result.
    - output_dtype (str): Output data type (default 'float32').

    Returns:
    - str: Path to the output raster file.

    Example:
        raster.bandmath('sentinel2.tif', '(B4 - B3) / (B4 + B3)', 'ndvi.tif')
    """
    with rasterio.open(input_file) as src:
        meta = src.meta.copy()
        data = {}
        for i in range(1, src.count + 1):
            band_name = src.descriptions[i - 1] or f'B{i}'
            # Also map by number
            data[f'B{i}'] = src.read(i).astype(np.float32).copy()
            if band_name and band_name != f'B{i}':
                data[band_name] = data[f'B{i}']

    # Evaluate
    safe_expr = equation
    for var_name in sorted(data.keys(), key=len, reverse=True):
        safe_expr = safe_expr.replace(var_name, f'data["{var_name}"]')

    result = eval(safe_expr, {'data': data, 'np': np, '__builtins__': {}})
    result = result.astype(output_dtype).copy()
    result[np.isinf(result)] = np.nan

    meta.update(count=1, dtype=output_dtype, nodata=np.nan)

    with rasterio.open(output_file, 'w', **meta) as dst:
        dst.write(result, 1)

    return output_file


# ============================================================================
# Gap Filling / Interpolation
# ============================================================================

def fillnodata(input_raster, output_file, max_search_distance=100, smoothing_iterations=0):
    """
    Fills NoData pixels using interpolation from neighboring pixels.

    Parameters:
    - input_raster (str): Path to the input raster with NoData gaps.
    - output_file (str): Path to save the filled raster.
    - max_search_distance (float): Maximum distance to search for valid pixels (default 100).
    - smoothing_iterations (int): Number of smoothing passes (default 0).

    Returns:
    - str: Path to the output filled raster file.

    Uses scipy.ndimage for interpolation. Falls back to simple nearest-pixel
    fill if scipy is not available.
    """
    try:
        from scipy.ndimage import uniform_filter, binary_dilation, generate_binary_structure
        has_scipy = True
    except ImportError:
        has_scipy = False

    with rasterio.open(input_raster) as src:
        meta = src.meta.copy()
        filled_bands = []

        for i in range(1, src.count + 1):
            data = src.read(i).astype(np.float32).copy()
            nodata = src.nodata

            if nodata is not None:
                mask = (data == nodata) | np.isnan(data)
            else:
                mask = np.isnan(data)

            if not np.any(mask):
                filled_bands.append(data)
                continue

            if has_scipy:
                # Iterative dilation fill
                filled = data.copy()
                valid = ~mask

                for _ in range(int(max_search_distance)):
                    if not np.any(~valid):
                        break
                    # Dilate the valid mask
                    struct = generate_binary_structure(2, 1)
                    dilated = binary_dilation(valid, structure=struct, iterations=1)
                    # Fill newly valid pixels with mean of neighbors
                    new_pixels = dilated & ~valid
                    if not np.any(new_pixels):
                        break
                    smoothed = uniform_filter(np.where(valid, filled, 0), size=3)
                    count_filter = uniform_filter(valid.astype(np.float32).copy(), size=3)
                    count_filter[count_filter == 0] = 1
                    neighbor_mean = smoothed / count_filter
                    filled[new_pixels] = neighbor_mean[new_pixels]
                    valid = dilated

                # Apply smoothing
                for _ in range(smoothing_iterations):
                    filled = uniform_filter(filled, size=3)

                filled_bands.append(filled)
            else:
                # Simple fallback: replace nodata with 0
                data[mask] = 0
                filled_bands.append(data)

        meta.update(dtype='float32', nodata=np.nan)

        with rasterio.open(output_file, 'w', **meta) as dst:
            for idx, band_data in enumerate(filled_bands, 1):
                dst.write(band_data, idx)

    return output_file


# ============================================================================
# Time-Series Analysis
# ============================================================================

def timeseries(folder, output_csv=None, band=1, date_pattern=None, stat='mean'):
    """
    Analyzes a time-series of raster files in a folder.

    Reads all rasters, extracts a statistic per file, and optionally
    parses dates from filenames.

    Parameters:
    - folder (str): Folder containing raster files (one per time step).
    - output_csv (str, optional): Path to save the time-series as CSV.
    - band (int): Band number to analyze (default 1).
    - date_pattern (str, optional): Regex pattern to extract date from filename.
        Must contain named groups: year, month, day.
        Example: r'_(?P<year>\\d{4})(?P<month>\\d{2})(?P<day>\\d{2})_'
        If None, tries common patterns automatically.
    - stat (str): Statistic to compute per timestep ('mean', 'median', 'min', 'max', 'std').

    Returns:
    - pandas.DataFrame: DataFrame with columns [date, statistic, file].

    Example:
        df = raster.timeseries('ndvi_folder/', output_csv='ndvi_ts.csv')
    """
    files = sorted(glob(os.path.join(folder, '*.tif')) +
                   glob(os.path.join(folder, '*.TIF')) +
                   glob(os.path.join(folder, '*.tiff')) +
                   glob(os.path.join(folder, '*.TIFF')))

    if not files:
        raise ValueError("No TIFF files found in the folder.")

    date_patterns = [
        r'_(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})_',
        r'(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})',
        r'(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})',
    ]

    stat_funcs = {
        'mean': np.nanmean,
        'median': np.nanmedian,
        'min': np.nanmin,
        'max': np.nanmax,
        'std': np.nanstd,
    }
    stat_func = stat_funcs.get(stat, np.nanmean)

    rows = []
    for f in files:
        basename = os.path.basename(f)
        date_val = None
        patterns_to_try = [date_pattern] if date_pattern else date_patterns
        for pat in patterns_to_try:
            if pat is None:
                continue
            match = re.search(pat, basename)
            if match:
                try:
                    y = int(match.group('year'))
                    m = int(match.group('month'))
                    d = int(match.group('day'))
                    date_val = f"{y:04d}-{m:02d}-{d:02d}"
                    break
                except (IndexError, ValueError):
                    continue

        if date_val is None:
            date_val = basename

        with rasterio.open(f) as src:
            data = src.read(band).astype(np.float32).copy()
            if src.nodata is not None:
                data = np.where(data == src.nodata, np.nan, data)
            val = float(stat_func(data))

        rows.append({'date': date_val, stat: val, 'file': basename})

    df = pd.DataFrame(rows)
    if output_csv:
        df.to_csv(output_csv, index=False)

    return df


def change_detect(image1, image2, output_file=None, method='difference', threshold=None):
    """
    Detects changes between two raster images (same area, different dates).

    Parameters:
    - image1 (str): Path to the first (earlier) raster.
    - image2 (str): Path to the second (later) raster.
    - output_file (str, optional): Path to save the change raster.
    - method (str): Change detection method:
        - 'difference': image2 - image1
        - 'ratio': image2 / image1
        - 'normalized': (image2 - image1) / (image2 + image1)
    - threshold (float, optional): If provided, outputs binary change map.

    Returns:
    - dict: Statistics about the change.
    """
    with rasterio.open(image1) as src1:
        data1 = src1.read(1).astype(np.float32).copy()
        meta = src1.meta.copy()
        nodata1 = src1.nodata

    with rasterio.open(image2) as src2:
        data2 = src2.read(1).astype(np.float32).copy()
        nodata2 = src2.nodata

    mask = np.zeros_like(data1, dtype=bool)
    if nodata1 is not None:
        mask |= (data1 == nodata1)
    if nodata2 is not None:
        mask |= (data2 == nodata2)
    mask |= np.isnan(data1) | np.isnan(data2)

    data1[mask] = np.nan
    data2[mask] = np.nan

    if method == 'difference':
        change = data2 - data1
    elif method == 'ratio':
        with np.errstate(divide='ignore', invalid='ignore'):
            change = data2 / data1
            change[~np.isfinite(change)] = np.nan
    elif method == 'normalized':
        with np.errstate(divide='ignore', invalid='ignore'):
            change = (data2 - data1) / (data2 + data1)
            change[~np.isfinite(change)] = np.nan
    else:
        raise ValueError(f"Unknown method: {method}. Use 'difference', 'ratio', or 'normalized'.")

    binary_mask = None
    if threshold is not None:
        binary_mask = (np.abs(change) > threshold).astype(np.uint8)
        binary_mask[np.isnan(change)] = 0

    if output_file:
        meta.update(dtype='float32', nodata=np.nan, count=1)
        with rasterio.open(output_file, 'w', **meta) as dst:
            if threshold is not None and binary_mask is not None:
                dst.write(binary_mask.astype('float32'), 1)
            else:
                dst.write(change, 1)

    valid_change = change[~np.isnan(change)]
    result = {
        'mean_change': float(np.nanmean(valid_change)) if len(valid_change) > 0 else 0,
        'max_change': float(np.nanmax(np.abs(valid_change))) if len(valid_change) > 0 else 0,
        'method': method,
    }

    if threshold is not None and binary_mask is not None:
        total_valid = np.sum(~np.isnan(change))
        changed_pixels = np.sum(binary_mask)
        result['change_pixels'] = int(changed_pixels)
        result['total_pixels'] = int(total_valid)
        result['change_ratio'] = float(changed_pixels / total_valid) if total_valid > 0 else 0

    if output_file:
        result['output'] = output_file

    return result


# ============================================================================
# Cloud Masking
# ============================================================================

def cloudmask(input_raster, output_file, method='qa60', cloud_band=None):
    """
    Masks clouds in a Sentinel-2 raster.

    Parameters:
    - input_raster (str): Path to the input Sentinel-2 raster.
    - output_file (str): Path to save the cloud-masked raster.
    - method (str): 'qa60' or 'scl' (Scene Classification Layer).
    - cloud_band (int, optional): Band number with cloud info. Default: last band.

    Returns:
    - str: Path to the output file.
    """
    with rasterio.open(input_raster) as src:
        meta = src.meta.copy()
        num_bands = src.count

        if cloud_band is None:
            cloud_band = num_bands

        data_bands = []
        for i in range(1, num_bands + 1):
            if i != cloud_band:
                data_bands.append(src.read(i).astype(np.float32).copy())

        cloud_data = src.read(cloud_band)

        if method == 'qa60':
            # QA60 uses bit 10 and 11 for cloud/cloud-shadow
            # Ensure integer type for bitwise ops
            cloud_int = cloud_data.astype(np.uint16)
            is_cloud = ((cloud_int & (1 << 10)) > 0) | ((cloud_int & (1 << 11)) > 0)
            clear_mask = ~is_cloud
        elif method == 'scl':
            cloud_classes = [3, 8, 9, 10]
            is_cloud = np.isin(cloud_data, cloud_classes)
            clear_mask = ~is_cloud
        else:
            raise ValueError(f"Unknown method: {method}. Use 'qa60' or 'scl'.")

        masked_bands = []
        for band_data in data_bands:
            masked = band_data.copy()
            masked[~clear_mask] = np.nan
            masked_bands.append(masked)

        meta.update(count=len(masked_bands), dtype='float32', nodata=np.nan)

        with rasterio.open(output_file, 'w', **meta) as dst:
            for idx, bd in enumerate(masked_bands, 1):
                dst.write(bd, idx)

    return output_file


# ============================================================================
# Texture Features (GLCM)
# ============================================================================

def texture(input_raster, output_file, band=1, distances=[1], angles=[0],
            properties=['contrast', 'homogeneity', 'energy', 'correlation']):
    """
    Computes GLCM texture features from a raster band.

    Parameters:
    - input_raster (str): Path to the input raster.
    - output_file (str): Path to save the multi-band texture raster.
    - band (int): Band number to compute texture on.
    - distances (list): Pixel pair distances.
    - angles (list): Pixel pair angles in radians.
    - properties (list): GLCM properties ('contrast', 'homogeneity', 'energy', 'correlation', 'dissimilarity', 'ASM').

    Returns:
    - str: Path to the output texture raster.
    """
    try:
        from skimage.feature import graycomatrix, graycoprops
    except ImportError:
        raise ImportError("scikit-image is required. Install with: pip install scikit-image")

    with rasterio.open(input_raster) as src:
        data = src.read(band).astype(np.float64)
        meta = src.meta.copy()
        nodata = src.nodata

    if nodata is not None:
        valid_mask = data != nodata
    else:
        valid_mask = ~np.isnan(data)

    valid_data = data[valid_mask]
    if len(valid_data) == 0:
        raise ValueError("No valid pixels found.")

    dmin, dmax = np.nanmin(valid_data), np.nanmax(valid_data)
    if dmax == dmin:
        scaled = np.zeros_like(data, dtype=np.uint8)
    else:
        scaled = np.where(valid_mask,
                          ((data - dmin) / (dmax - dmin) * 255).astype(np.uint8), 0)

    h, w = scaled.shape
    window_size = 7
    half = window_size // 2
    padded = np.pad(scaled, half, mode='constant', constant_values=0)

    texture_bands = []
    texture_names = []
    for prop in properties:
        result = np.full((h, w), np.nan, dtype=np.float32)
        for y in range(h):
            for x in range(w):
                window = padded[y:y + window_size, x:x + window_size]
                if np.std(window) == 0:
                    result[y, x] = 0
                    continue
                glcm = graycomatrix(window, distances=distances, angles=angles,
                                    levels=256, symmetric=True, normed=True)
                result[y, x] = float(np.mean(graycoprops(glcm, prop)))
        texture_bands.append(result)
        texture_names.append(prop)

    meta.update(count=len(texture_bands), dtype='float32', nodata=np.nan)

    with rasterio.open(output_file, 'w', **meta) as dst:
        for idx, (bd, name) in enumerate(zip(texture_bands, texture_names), 1):
            dst.write(bd, idx)
            dst.set_band_description(idx, name)

    return output_file


# ============================================================================
# Image Classification
# ============================================================================

def classify(input_raster, output_file, method='randomforest', n_clusters=5,
             training_shp=None, label_column=None, bands=None):
    """
    Classifies a raster image.

    Parameters:
    - input_raster (str): Path to the input multi-band raster.
    - output_file (str): Path to save the classified raster.
    - method (str): 'kmeans' (unsupervised) or 'randomforest' (supervised).
    - n_clusters (int): Number of clusters for K-Means.
    - training_shp (str): Training shapefile for supervised classification.
    - label_column (str): Column with class labels.
    - bands (list): Band numbers to use. None = all bands.

    Returns:
    - str: Path to the output classified raster.
    """
    with rasterio.open(input_raster) as src:
        if bands is None:
            bands = list(range(1, src.count + 1))
        band_data = [src.read(b).astype(np.float32).copy() for b in bands]
        stack_data = np.stack(band_data, axis=-1)
        meta = src.meta.copy()
        nodata = src.nodata

    h, w, num_bands = stack_data.shape

    if nodata is not None:
        valid_mask = np.all(stack_data != nodata, axis=-1)
    else:
        valid_mask = np.all(np.isfinite(stack_data), axis=-1)

    flat_data = stack_data[valid_mask]

    if method == 'kmeans':
        from sklearn.cluster import KMeans

        max_samples = 50000
        if len(flat_data) > max_samples:
            idx = np.random.choice(len(flat_data), max_samples, replace=False)
            sample_data = flat_data[idx]
        else:
            sample_data = flat_data

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans.fit(sample_data)
        labels = kmeans.predict(flat_data)

    elif method == 'randomforest':
        from sklearn.ensemble import RandomForestClassifier

        if training_shp is None or label_column is None:
            raise ValueError("training_shp and label_column required for supervised classification.")

        gdf = gpd.read_file(training_shp)
        train_labels = gdf[label_column].values

        train_features = []
        with rasterio.open(input_raster) as src:
            for geom in gdf.geometry:
                coords = [(geom.x, geom.y)] if geom.geom_type == 'Point' else [(geom.centroid.x, geom.centroid.y)]
                vals = list(src.sample(coords))[0]
                train_features.append(vals[:num_bands])

        train_features = np.array(train_features)

        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        clf.fit(train_features, train_labels)
        labels = clf.predict(flat_data)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'kmeans' or 'randomforest'.")

    result = np.full((h, w), np.nan, dtype=np.float32)
    result[valid_mask] = labels.astype(np.float32).copy()

    meta.update(count=1, dtype='float32', nodata=np.nan)

    with rasterio.open(output_file, 'w', **meta) as dst:
        dst.write(result, 1)

    return output_file


# ============================================================================
# ML Training Data Preparation
# ============================================================================

def sample(input_raster, shp, output_csv=None, label_column=None, all_touched=False):
    """
    Extracts raster pixel values at vector locations for ML training.

    Parameters:
    - input_raster (str): Path to the multi-band raster.
    - shp (str): Path to the shapefile with training points.
    - output_csv (str, optional): Path to save the output CSV.
    - label_column (str, optional): Column with class labels.

    Returns:
    - pandas.DataFrame: DataFrame with pixel values and labels.
    """
    gdf = gpd.read_file(shp)

    with rasterio.open(input_raster) as src:
        num_bands = src.count
        band_names = []
        for i in range(num_bands):
            desc = src.descriptions[i]
            band_names.append(desc if desc else f'B{i+1}')

        rows = []
        for _, row in gdf.iterrows():
            geom = row.geometry
            if geom.geom_type == 'Point':
                coords = [(geom.x, geom.y)]
                vals = list(src.sample(coords))[0]
                record = {name: float(v) for name, v in zip(band_names, vals)}
                if label_column and label_column in gdf.columns:
                    record['label'] = row[label_column]
                record['geometry_x'] = geom.x
                record['geometry_y'] = geom.y
                rows.append(record)

    df = pd.DataFrame(rows)
    if output_csv:
        df.to_csv(output_csv, index=False)

    return df


def train_test_split(csv_path, test_size=0.2, label_column='label', random_state=42):
    """
    Splits a sample CSV into training and test sets.

    Returns:
    - tuple: (train_df, test_df)
    """
    from sklearn.model_selection import train_test_split as sklearn_split

    df = pd.read_csv(csv_path)
    train, test = sklearn_split(df, test_size=test_size, random_state=random_state,
                                 stratify=df[label_column] if label_column in df.columns else None)
    return train, test


def thumbnail(input_raster, output_png, bands=(1, 2, 3), size=(512, 512), brightness_factor=4):
    """
    Creates a quick thumbnail PNG from a raster.

    Parameters:
    - input_raster (str): Path to the input raster.
    - output_png (str): Path to save the PNG.
    - bands (tuple): Band indices for RGB.
    - size (tuple): Output (width, height).
    - brightness_factor (float): Brightness multiplier.

    Returns:
    - str: Path to the output PNG.
    """
    try:
        from PIL import Image
    except ImportError:
        raise ImportError("Pillow is required. Install with: pip install Pillow")

    with rasterio.open(input_raster) as src:
        data = src.read(bands).astype(np.float32).copy()

    channels = []
    for i in range(data.shape[0]):
        band = data[i]
        valid = band[~np.isnan(band)]
        if len(valid) == 0:
            channels.append(np.zeros_like(band, dtype=np.uint8))
            continue
        pmin = np.percentile(valid, 2)
        pmax = np.percentile(valid, 98)
        norm = (band - pmin) / (pmax - pmin) if pmax > pmin else np.zeros_like(band)
        norm = np.clip(norm * brightness_factor, 0, 1)
        channels.append((norm * 255).astype(np.uint8))

    rgb = np.stack(channels, axis=-1)
    rgb = np.nan_to_num(rgb, nan=0).astype(np.uint8)

    img = Image.fromarray(rgb)
    img = img.resize(size, Image.LANCZOS)
    img.save(output_png)

    return output_png


def pansharpen(ms_raster, pan_raster, output_raster, method='brovey'):
    """
    Pan-sharpen a multispectral raster using a panchromatic band to increase spatial resolution.

    Combines low-resolution multispectral bands (e.g. RGB, NIR) with a high-resolution
    panchromatic image to produce high-resolution multispectral output.

    Parameters:
    - ms_raster (str): Path to the multispectral raster file (e.g. RGB or RGB+NIR at 5m).
    - pan_raster (str): Path to the panchromatic raster file (single band at 1m).
    - output_raster (str): Path to save the pan-sharpened output raster.
    - method (str): Pan-sharpening algorithm. Options:
        - 'brovey' (default): Brovey transform — fast, good spatial detail.
        - 'ihs': IHS (Intensity-Hue-Saturation) — good color preservation.
        - 'gram-schmidt': Gram-Schmidt orthogonalization — best spectral integrity.
        - 'simple_mean': Average of upsampled MS and pan — simple fallback.

    Returns:
    - str: Path to the output raster file.

    Example:
        >>> import rasteric
        >>> rasteric.pansharpen('rgb_5m.tif', 'pan_1m.tif', 'rgb_1m.tif', method='gram-schmidt')

    Notes:
    - The multispectral raster is first resampled to match the pan raster resolution.
    - Both rasters must cover the same geographic extent.
    - The pan band should spectrally overlap with the MS bands (typically covers visible + NIR).
    - For classification work, 'gram-schmidt' preserves spectral values best.
    - For visual inspection, 'brovey' or 'ihs' produce sharper-looking results.
    """
    valid_methods = ['brovey', 'ihs', 'gram-schmidt', 'simple_mean']
    if method not in valid_methods:
        raise ValueError(f"Invalid method '{method}'. Choose from {valid_methods}")

    # Read pan raster
    with rasterio.open(pan_raster) as pan_src:
        pan = pan_src.read(1).astype(np.float64)
        pan_profile = pan_src.profile.copy()
        pan_transform = pan_src.transform
        pan_crs = pan_src.crs
        pan_shape = pan_src.shape  # (height, width)

    # Read multispectral raster
    with rasterio.open(ms_raster) as ms_src:
        ms_data = ms_src.read().astype(np.float64)  # (bands, H, W)
        ms_transform = ms_src.transform
        ms_profile = ms_src.profile.copy()
        n_bands = ms_data.shape[0]

    # Resample MS to match pan resolution
    scale_x = pan_shape[1] / ms_data.shape[2]
    scale_y = pan_shape[0] / ms_data.shape[1]

    ms_resampled = np.empty((n_bands, pan_shape[0], pan_shape[1]), dtype=np.float64)
    for i in range(n_bands):
        dst = np.empty(pan_shape, dtype=np.float64)
        _rasterio_reproject(
            source=ms_data[i],
            destination=dst,
            src_transform=ms_transform,
            dst_transform=pan_transform,
            src_crs=ms_src.crs,
            dst_crs=pan_crs,
            resampling=Resampling.bilinear
        )
        ms_resampled[i] = dst

    # Pan-sharpening
    if method == 'brovey':
        # Brovey: each_band_sharp = ms_band * (pan / sum_of_ms_bands)
        ms_sum = ms_resampled.sum(axis=0)
        ms_sum[ms_sum == 0] = 1  # avoid division by zero
        ratio = pan / ms_sum
        sharpened = ms_resampled * ratio[np.newaxis, :, :]

    elif method == 'ihs':
        # IHS transform for 3-band (RGB) or more
        # Convert RGB to IHS
        if n_bands >= 3:
            R, G, B = ms_resampled[0], ms_resampled[1], ms_resampled[2]
            # RGB -> IHS
            I = (R + G + B) / 3.0
            # Min and max for H calculation
            min_rgb = np.minimum(np.minimum(R, G), B)
            max_rgb = np.maximum(np.maximum(R, G), B)
            S = np.where(max_rgb > 0, 1.0 - min_rgb / max_rgb, 0)
            # Replace intensity with pan
            I_new = pan
            # IHS -> RGB
            # Simplified: scale each channel by pan/intensity ratio
            ratio = np.where(I > 0, I_new / I, 1.0)
            sharpened = ms_resampled.copy()
            sharpened[0] = R * ratio
            sharpened[1] = G * ratio
            sharpened[2] = B * ratio
            # Keep extra bands (NIR etc.) with simple ratio
            for i in range(3, n_bands):
                sharpened[i] = ms_resampled[i] * ratio
        else:
            # Fallback for < 3 bands
            I = ms_resampled.mean(axis=0)
            I[I == 0] = 1
            ratio = pan / I
            sharpened = ms_resampled * ratio[np.newaxis, :, :]

    elif method == 'gram-schmidt':
        # Gram-Schmidt orthogonalization
        # 1. Low-pass filter pan to simulate MS-like pan
        from scipy.ndimage import uniform_filter
        pan_low = uniform_filter(pan, size=int(scale_x))
        # 2. Compute mean of MS bands
        ms_mean = ms_resampled.mean(axis=0)
        # 3. Compute covariance-based weights
        # Simulate synthetic pan from MS bands
        weights = np.zeros(n_bands)
        for i in range(n_bands):
            cov = np.cov(ms_resampled[i].flatten(), pan_low.flatten())[0, 1]
            var = np.var(ms_resampled[i])
            weights[i] = cov / var if var > 0 else 1.0 / n_bands
        # 4. Synthetic low-res pan
        synth_pan = np.zeros_like(pan_low)
        for i in range(n_bands):
            synth_pan += weights[i] * ms_resampled[i]
        # 5. Inject high-frequency detail from pan
        detail = pan - pan_low
        # 6. Apply to each band
        sharpened = ms_resampled.copy()
        for i in range(n_bands):
            sharpened[i] = ms_resampled[i] + detail * weights[i]

    elif method == 'simple_mean':
        # Simple average of upsampled MS and pan
        sharpened = ms_resampled.copy()
        for i in range(n_bands):
            sharpened[i] = (ms_resampled[i] + pan) / 2.0

    # Clip negative values
    sharpened = np.clip(sharpened, 0, None)

    # Save output
    out_profile = pan_profile.copy()
    out_profile.update({
        'count': n_bands,
        'dtype': 'float64',
    })

    with rasterio.open(output_raster, 'w', **out_profile) as dst:
        for i in range(n_bands):
            dst.write(sharpened[i], i + 1)

    return output_raster
