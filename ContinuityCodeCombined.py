import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import scipy.io
from scipy import interpolate
from scipy.interpolate import interp1d
from PIL import Image
import os
#import pandas as pd

# interpolating points > findDarkestPoints -> cont

#Input: Two CSVs (one with surface and one with bed picks), one TIF or Mat file

isUpsideDown = True

surface_data = "247_srf.csv"    # Assumes that it has 2 columns (X, Y) and that X column is sorted in increasing order
bed_data = "247_bed.csv"        # Same assumptions as above
radar_img_path = "014_0008247_0008272.tiff"     #enter TIFF file here


radar_img = Image.open(radar_img_path)
img_width, img_height = radar_img.size

# Step 1: Load Data from CSV
data = np.loadtxt(surface_data, delimiter=',', skiprows=0)  # Assuming the first row contains headers
x = data[:, 0]
y = data[:, 1]
y = img_height - y

# Flip the image vertically using transpose
if isUpsideDown:
    radar_img = radar_img.transpose(Image.FLIP_TOP_BOTTOM)


# Interpolating the Line
# Extend the range of xnew to cover the image width while ensuring it's within the range of x data
x_start = max(x[0], 0.0)  # Starting x value for interpolation within the range of x data or 0 if x data starts below 0
x_end = min(x[-1], img_width)  # Ending x value for interpolation within the range of x data or the image width if x data extends beyond the image
x_interp = np.linspace(x_start, x_end, img_width)  # Increase the number of points for better interpolation
f = interpolate.interp1d(x, y, fill_value="extrapolate")  # Handle extrapolation
y_interp = f(x_interp)



# # Test plot (the lines should plot on top of each other)
# plt.imshow(radar_img, aspect='auto', cmap='gray')
# plt.plot(x_interp, y_interp, 'r-', lw=2)
# plt.plot(x, y, 'b--')
# plt.show()


# # Step 3: Overlay Points on the Image
# plt.imshow(radar_img, aspect='auto', cmap='gray', origin='upper')
# plt.scatter(x_interp, y_interp, color='red', marker='o', s=1)
# # Set X and Y-Axis Range
# plt.ylim(0, img_height)  # Set the y-axis range from 0 to the image height

# # Label the Axes
# plt.xlabel('X (pixels)')
# plt.ylabel('Y (pixels)')
# plt.show()

# # Step 4: Process Each Point and Find lightest Point in Each Column
lightest_points = np.zeros_like(y_interp)
row_range = 20
img_array = np.array(radar_img)

for i in range(len(x_interp)):
    cur_y = y_interp[i]
    row_start = max(0, int(cur_y) - row_range)
    row_end = min(int(cur_y) + row_range + 1, img_height)  # Ensure row_end is within the image height
    row_pixels = img_array[row_start:row_end, i]

    # Find the lightest pixel in the column and its position relative to the entire image
    lightest_pixel_index = np.argmin(row_pixels)
    if row_pixels.ndim == 1:
        lightest_pixel_y, = np.unravel_index(lightest_pixel_index, row_pixels.shape)
    else:
        lightest_pixel_y, _ = np.unravel_index(lightest_pixel_index, row_pixels.shape)
    lightest_pixel_x = lightest_pixel_index + row_start
    lightest_points[i] = lightest_pixel_y + row_start


# Convert lightest_points to numpy array for saving to CSV
lightest_points = np.array(lightest_points)

index = np.arange(0, len(y_interp))
# Step 5: Save Results, change img_flip to img when image upsidedown
# plt.imshow(radar_img, aspect='auto', cmap='gray', origin='upper')
# #plt.scatter(x, save_y, color='red', marker='o', s=1)  # Overlay points on the image
# plt.scatter(index, lightest_points, color='blue', marker='x', s=1)  # Overlay the lightest points on the image
# plt.xlabel('X (pixels)')
# plt.ylabel('Y (pixels)')
# plt.title('Overlay of Points and Lightest Points on Image')
# #plt.savefig('/Users/reese/Desktop/important_img6,2.png')
# plt.show()




# Data for bedpickDTU and srfpickDTU are in csv files where the first column is the x coordinates of the picks and the second column is the y coordinates of the picks
bedpickDTU = np.loadtxt('247_bed.csv', delimiter=',', skiprows=1) # if bed picks are in csv files
srfpickDTU = np.loadtxt('247_srf.csv', delimiter=',', skiprows=1) # if surface picks are in csv files

srf_x, srf_y = srfpickDTU[:, 0], srfpickDTU[:, 1]
bed_x, bed_y = bedpickDTU[:, 0], bedpickDTU[:, 1]

radar_img = radar_img.transpose(Image.FLIP_TOP_BOTTOM) # Investigate why it is upside down for this part/why it had to be flipped in the first place


# Increase data values so all are >= 0
radar_img_shifted = radar_img - np.min(radar_img)

# Interpolate srfpickDTU and bedpickDTU to get values for all pixels
unx, idu = np.unique(srf_x, return_index=True)
srfpicki = interp1d(srf_x[idu], srf_y[idu], kind='linear', fill_value='extrapolate')(np.arange(1, img_width + 1))
bedpicki = interp1d(srf_x[idu], bed_y[idu], kind='linear', fill_value='extrapolate')(np.arange(1, img_width + 1))

# Simple smoothing of radar gram over a window of 10 pixels
RadarData = np.zeros_like(radar_img_shifted)

for kk in range(9, radar_img_shifted.shape[1] - 9):
    RadarData[:, kk] = np.mean(radar_img_shifted[:, kk-9:kk+10], axis=1)


# Just visualizes the original radargram
# plt.imshow(radar_img_shifted, aspect='auto', cmap='gray', origin='lower')
# plt.show()

# Create a NumPy array filled with zeros and the same length as srfpicki
cont_index = np.zeros_like(srfpicki)

for kk in range(img_width):
    pick_or = RadarData[:, kk]
    spick=int(np.round(srfpicki[kk]))
    bpick = int(np.round(bedpicki[kk]))
    #discard upper and lower 20 % of ice column
    #spick = int(np.round(spick+(bpick-spick)*0.2))
    #bpick = int(np.round(bpick-(bpick-spick)*0.2))
    if np.isnan(spick).any() or np.isnan(bpick).any() or np.isinf(bpick).any() or np.isinf(spick).any():
        cont_index[kk] == np.nan
        print('Quant NaN')
    else:
        #Switch to bpick: spick when image upsidedown
        pick_or_ext = pick_or[spick: bpick]
        cut = int(np.round(len(pick_or_ext) / 5))
        #
        if cut > 0:
            #cut = cut + 9
            pick_or_ext = pick_or_ext[cut:-cut]
            cont_index[kk] = np.mean(np.abs(np.gradient(pick_or_ext)))
            #print(cont_index[kk])
        else:
            cont_index[kk] == np.nan
 

# Create a new figure with two subplots arranged in a 2x1 grid
plt.figure()
plt.subplot(2, 1, 1)


#plt.imshow(radargramDTU, cmap='gray', aspect='auto')  # Display the image in grayscale
plt.imshow(radar_img, aspect='auto', cmap='gray', origin='upper')

plt.plot(bed_x, bed_y, 'b')  # Bed line is plotted Blue
plt.plot(srf_x, srf_y, 'r')  # Surface line is plotted Red

#plt.gca().invert_yaxis()
plt.xlim([1, img_width])

plt.xlabel('Pixels')
plt.ylabel('Pixels')

# Create a 2-row, 1-column subplot arrangement and select the second subplot (bottom plot)
plt.subplot(2, 1, 2)
# Plot the cont_index vector as a line plot in the selected subplot (bottom plot)
plt.plot(cont_index, 'black',  linewidth=1)

# Smooth the cont_index vector using a moving average window of 100 points
smoothed_cont_index = np.convolve(cont_index, np.ones(100)/100, mode='same')
# Plot the smoothed version of cont_index as a red line with increased line width
plt.plot(smoothed_cont_index, 'hotpink', linewidth=2)
# Set the x-axis limits of the current subplot to cover the range from 1 to the number of columns in radargramDTU
plt.xlim([1, img_width])
# Set the y-axis limits of the current subplot to cover the range from 8 to 15 (Nanna's code does this... change range to fit values well)
plt.ylim([0, 5])
#plt.savefig('Continuity_Indexing_Tiff299.png')
plt.show()