import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

BLOCKSIZE = 4

def is_symmetric(block):
    for i in range(block.shape[0]):
        for j in range(block.shape[1]):
            if block[i, j] != block[j, i]:
                return False
    return True

def count_symmetric_blocks(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return 0, 0
    symmetric_count = 0
    total_blocks = 0
    for y in range(0, img.shape[0], BLOCKSIZE):
        for x in range(0, img.shape[1], BLOCKSIZE):
            block = img[y:y+BLOCKSIZE, x:x+BLOCKSIZE]
            if block.shape[0] == BLOCKSIZE and block.shape[1] == BLOCKSIZE:
                total_blocks += 1
                if is_symmetric(block):
                    symmetric_count += 1
    return symmetric_count, total_blocks

def process_folder_grid(folder_path):
    bmp_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.bmp')]
    n = len(bmp_files)
    nrows, ncols = 3, 3 
    plt.figure(figsize=(ncols*6, nrows*5))
    for idx, filename in enumerate(bmp_files):
        image_path = os.path.join(folder_path, filename)
        symmetric_count, total_blocks = count_symmetric_blocks(image_path)
        counts = [symmetric_count, total_blocks - symmetric_count]
        labels = [f"Symmetric\n{100 * symmetric_count / total_blocks:.1f}%", f"Non-symmetric\n{100 * (total_blocks - symmetric_count) / total_blocks:.1f}%"]
        colors = [plt.cm.Paired.colors[0], plt.cm.Paired.colors[1]]
        ax = plt.subplot(nrows, ncols, idx+1)
        wedges, _ = ax.pie(counts, startangle=140, colors=colors)
        ax.legend(wedges, labels, loc="upper right", fontsize=10)
        ax.set_title(f"{filename}", fontsize=12)
    plt.tight_layout()
    plt.show()

folder_path = "Image512"  # Change to your folder containing bmp images
process_folder_grid(folder_path)