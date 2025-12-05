import cv2
import math
import time
import numpy as np
import os
from PIL import Image
from scipy.linalg import lu
from numpy.linalg import qr

# Configuration parameters
BLOCKSIZE = 4  # Block size
WM_SIZE = 32   # Watermark size
q = 10         # Arnold transform iterations


def Qcalculation(a, r):
    qc = np.zeros_like(a)
    n = 4
    for i in range(n):
        qc[i][0] = a[i, 0] / r[0, 0]
        temp1 = a[i, 1] - (r[0, 1] * qc[i][0])
        qc[i][1] = temp1 / r[1, 1]
        temp2 = a[i, 2] - (r[0, 2] * qc[i][0]) - (r[1, 2] * qc[i][1])
        qc[i][2] = temp2 / r[2, 2]
        temp3 = a[i, 3] - (r[0, 3] * qc[i][0]) - (r[1, 3] * qc[i][1]) - (r[2, 3] * qc[i][2])
        qc[i][3] = temp3 / r[3, 3]
    return np.array(qc)


def IQRD(A):
    A_T = np.transpose(A)
    M = np.dot(A_T, A)
    R = np.zeros_like(A)
    r00 = np.sqrt(M[0, 0])
    R[0, 0] = r00
    r01 = M[0, 1] / r00
    R[0, 1] = r01
    r02 = M[0, 2] / r00
    R[0, 2] = r02
    r03 = M[0, 3] / r00
    R[0, 3] = r03
    r11 = M[1, 1] - r01 ** 2
    r11 = 1 if r11 <= 0 else np.sqrt(r11)
    R[1, 1] = r11
    r12 = (M[1, 2] - r01 * r02) / r11
    R[1, 2] = r12
    r13 = (M[1, 3] - r01 * r03) / r11
    R[1, 3] = r13
    r22 = M[2, 2] - r02 ** 2 - r12 ** 2
    r22 = 1 if r22 <= 0 else np.sqrt(r22)
    R[2, 2] = r22
    r23 = (M[2, 3] - r02 * r03 - r12 * r13) / r22
    R[2, 3] = r23
    r33 = M[3, 3] - r03 ** 2 - r13 ** 2 - r23 ** 2
    r33 = 1 if r33 <= 0 else np.sqrt(r33)
    R[3, 3] = r33
    Q = Qcalculation(A, R)
    return Q, R


def arnold_transform(matrix, iterations):
    height, width = matrix.shape
    new_matrix = np.zeros((height, width), dtype=matrix.dtype)
    for _ in range(iterations):
        for x in range(height):
            for y in range(width):
                s = (x + y) % height
                t = (x + 2*y) % width
                new_matrix[s, t] = matrix[x, y]
        matrix = new_matrix.copy()
    return new_matrix


def invert_arnold_transform(matrix, iterations):
    height, width = matrix.shape
    new_matrix = np.zeros((height, width), dtype=matrix.dtype)
    for _ in range(iterations):
        for s in range(height):
            for t in range(width):
                x = (2*s - t) % height
                y = (t - s) % width
                new_matrix[x, y] = matrix[s, t]
        matrix = new_matrix.copy()
    return new_matrix


def embed(filename, watermarkname, outfilename):
    img = cv2.imread(filename)
    if img is None:
        print(f"Error: Could not read image from {filename}")
        return None
    watermark = cv2.imread(watermarkname, cv2.IMREAD_GRAYSCALE)
    if watermark is None:
        print(f"Error: Could not read watermark from {watermarkname}")
        return None
    out_img = img.copy()
    arnold_watermark = arnold_transform(watermark, q)
    w = arnold_watermark.flatten()
    w = np.array(w/w.max(), dtype=np.uint8)
    cv2.imwrite("arnold_watermark.png", arnold_watermark)
    i = 0
    for y in range(0, img.shape[0], BLOCKSIZE):
        for x in range(0, img.shape[1], BLOCKSIZE):
            block = img[y:y+BLOCKSIZE, x:x+BLOCKSIZE, 0].astype(np.float64)
            Q, R = IQRD(block)
            if i == len(w):
                i = 0
            z = int(R[0, 0]) % q
            value = w[i]
            if value == 0:
                if z < (3 * q) / 4:
                    temp = R[0, 0] + (q / 4) - z
                else:
                    temp = R[0, 0] + ((5 * q) / 4) - z
            else:
                if z < (q / 4):
                    temp = R[0, 0] - (q / 4) - z
                else:
                    temp = R[0, 0] + ((3 * q) / 4) - z
            i += 1
            R[0, 0] = temp
            A = np.dot(Q, R)
            out_img[y:y+BLOCKSIZE, x:x+BLOCKSIZE, 0] = A.astype(np.uint8)
    cv2.imwrite(outfilename, out_img)
    return out_img


def extract(filename, outfilename):
    img = cv2.imread(filename)
    if img is None:
        print(f"Error: Could not read image from {filename}")
        return None
    w = np.zeros(WM_SIZE**2, dtype=np.uint8)
    i = 0
    for y in range(0, img.shape[0], BLOCKSIZE):
        for x in range(0, img.shape[1], BLOCKSIZE):
            block = img[y:y+BLOCKSIZE, x:x+BLOCKSIZE, 0].astype(np.float64)
            temp = block[0][0]**2 + block[1][0]**2 + block[2][0]**2 + block[3][0]**2
            R = math.sqrt(temp)
            if i < WM_SIZE**2:
                z = int(R % q)
                if z < (q / 2):
                    w[i] = 0
                else:
                    w[i] = 255
                i += 1
    arnold_watermark = w.reshape(WM_SIZE, WM_SIZE)
    watermark = invert_arnold_transform(arnold_watermark, q)
    cv2.imwrite(outfilename, watermark)
    return watermark


def psnr(img1, img2):
    mse = np.mean((img1 - img2)**2)
    if mse == 0:
        return 100
    PIXEL_MAX = 255.0
    return 20*math.log10(PIXEL_MAX/math.sqrt(mse))

def ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def nc(img1, img2):
    image1 = img1.astype(np.float64)
    image2 = img2.astype(np.float64)
    mean_image1 = np.mean(image1)
    mean_image2 = np.mean(image2)
    norm_image1 = image1 - mean_image1
    norm_image2 = image2 - mean_image2
    numerator = np.sum(norm_image1 * norm_image2)
    denominator = np.sqrt(np.sum(norm_image1**2) * np.sum(norm_image2**2))
    if denominator == 0:
        return 0
    nc_index = numerator / denominator
    return nc_index

def calculate_metrics(original, watermarked, extracted_watermark, original_watermark):
    psnr_value = psnr(original, watermarked)
    ssim_value = ssim(original, watermarked)
    nc_value = nc(original_watermark, extracted_watermark)
    return psnr_value, ssim_value, nc_value


def process_images():
    input_folder = "Image512"
    watermark_path = "Image512/w_binary.png"
    watermark = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)
    if watermark is None:
        print(f"Error: Could not read watermark from {watermark_path}")
        return
    
    os.makedirs("output_IQRD", exist_ok=True)
    os.makedirs("watermark_output_IQRD", exist_ok=True)
    
    # Biến để tính trung bình
    total_psnr = 0
    total_ssim = 0
    total_nc = 0
    total_embed_time = 0
    total_extract_time = 0
    successful_images = 0
    
    for filename in os.listdir(input_folder):
        if filename.lower().endswith('.bmp') and not filename.startswith(('watermarked', 'extracted')):
            image_path = os.path.join(input_folder, filename)
            host_image = cv2.imread(image_path)
            if host_image is None:
                print(f"Error: Could not read image {filename}")
                continue
            
            print(f"\nProcessing {filename}...")
            
            # Đo thời gian nhúng
            start_time = time.time()
            watermarked_img = embed(image_path, watermark_path, os.path.join("output_IQRD", f"watermarked_{filename}"))
            embed_time = time.time() - start_time
            
            if watermarked_img is None:
                continue
            
            # Đo thời gian trích xuất
            start_time = time.time()
            extracted_watermark = extract(os.path.join("output_IQRD", f"watermarked_{filename}"), os.path.join("watermark_output_IQRD", f"extracted_{os.path.splitext(filename)[0]}.png"))
            extract_time = time.time() - start_time
            
            if extracted_watermark is not None:
                psnr_val, ssim_val, nc_val = calculate_metrics(host_image, watermarked_img, extracted_watermark, watermark)
                print(f"Results for {filename}:")
                print(f"PSNR: {psnr_val:.2f}")
                print(f"SSIM: {ssim_val:.4f}")
                print(f"NC: {nc_val:.4f}")
                print(f"Embed time: {embed_time:.4f}s")
                print(f"Extract time: {extract_time:.4f}s")
                
                # Cộng dồn để tính trung bình
                total_psnr += psnr_val
                total_ssim += ssim_val
                total_nc += nc_val
                total_embed_time += embed_time
                total_extract_time += extract_time
                successful_images += 1
    
    # In kết quả trung bình
    if successful_images > 0:
        print("\n" + "="*60)
        print("=== KẾT QUẢ TRUNG BÌNH IQRD ===")
        print(f"Tổng số ảnh đã xử lý thành công: {successful_images}")
        print(f"PSNR trung bình: {total_psnr/successful_images:.4f}")
        print(f"SSIM trung bình: {total_ssim/successful_images:.4f}")
        print(f"NC trung bình: {total_nc/successful_images:.4f}")
        print(f"Thời gian nhúng trung bình: {total_embed_time/successful_images:.4f}s")
        print(f"Thời gian trích xuất trung bình: {total_extract_time/successful_images:.4f}s")
        print("="*60)
    else:
        print("\n❌ Không có ảnh nào được xử lý thành công!")

if __name__ == "__main__":
    process_images()