"""
Name: YOUR NAME
Roll No: YOUR ROLL NO
Course: Image Processing & Computer Vision
Unit: 1
Assignment Title: Compression and Segmentation of Medical Images using Python
Date:
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

print("=== Medical Image Compression & Segmentation System ===")

# Create output folder
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# -------------------------------
# Load Image
# -------------------------------
image_path = "medical.jpg"   # change this
img = cv2.imread(image_path, 0)

if img is None:
    print("Error: Image not found!")
    exit()

img = cv2.resize(img, (512, 512))
cv2.imwrite("outputs/original.jpg", img)

# -------------------------------
# Task 1: RLE Compression
# -------------------------------

def rle_encode(image):
    pixels = image.flatten()
    encoding = []
    prev = pixels[0]
    count = 1

    for pixel in pixels[1:]:
        if pixel == prev:
            count += 1
        else:
            encoding.append((prev, count))
            prev = pixel
            count = 1

    encoding.append((prev, count))
    return encoding

rle = rle_encode(img)

original_size = img.size
compressed_size = len(rle) * 2

compression_ratio = original_size / compressed_size
savings = (1 - compressed_size / original_size) * 100

print("\n=== Compression Results ===")
print("Original Size:", original_size)
print("Compressed Size:", compressed_size)
print("Compression Ratio:", compression_ratio)
print("Storage Savings (%):", savings)

# Save RLE as text
with open("outputs/rle.txt", "w") as f:
    f.write(str(rle[:100]))  # partial save

# -------------------------------
# Task 2: Segmentation
# -------------------------------

# Global Threshold
_, global_thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

# Otsu Threshold
_, otsu_thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

cv2.imwrite("outputs/global_thresh.jpg", global_thresh)
cv2.imwrite("outputs/otsu_thresh.jpg", otsu_thresh)

# -------------------------------
# Task 3: Morphology
# -------------------------------

kernel = np.ones((3,3), np.uint8)

# Apply on Otsu result
dilation = cv2.dilate(otsu_thresh, kernel, iterations=1)
erosion = cv2.erode(otsu_thresh, kernel, iterations=1)

cv2.imwrite("outputs/dilation.jpg", dilation)
cv2.imwrite("outputs/erosion.jpg", erosion)

# -------------------------------
# Display
# -------------------------------

titles = [
    "Original", "Global Threshold", "Otsu Threshold",
    "Dilation", "Erosion"
]

images = [
    img, global_thresh, otsu_thresh,
    dilation, erosion
]

plt.figure(figsize=(10,6))

for i in range(len(images)):
    plt.subplot(2,3,i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')

plt.tight_layout()
plt.savefig("outputs/comparison.png")
plt.show()

# -------------------------------
# Analysis
# -------------------------------

print("\n=== Analysis ===")
print("Otsu thresholding gives better segmentation automatically.")
print("Dilation expands regions and fills gaps.")
print("Erosion removes noise and shrinks regions.")