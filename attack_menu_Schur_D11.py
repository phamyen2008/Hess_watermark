import cv2
import numpy as np
import os
import time
from msvcrt import getch
from Schur_no_redun import embed, extract, calculate_metrics
from scipy.fftpack import dct, idct

def clear_screen():
    os.system('cls')

def scale_attack(image, scale_factor):
    h, w = image.shape[:2]
    scaled = cv2.resize(image, (int(w*scale_factor), int(h*scale_factor)))
    return cv2.resize(scaled, (w, h))

def salt_pepper_attack(image, noise_density):
    noisy_img = image.copy()
    salt_pepper_noise = np.zeros_like(image)
    salt_pepper_pixels = np.random.rand(image.shape[0], image.shape[1])
    
    salt_pepper_noise[salt_pepper_pixels < noise_density/2] = 0
    salt_pepper_noise[salt_pepper_pixels > 1 - noise_density/2] = 255
    
    noisy_img = cv2.add(image, salt_pepper_noise)
    return noisy_img

def rotation_attack(image, angle):
    center = tuple(np.array(image.shape[0:2])/2)
    
    # xoay một góc = angle
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, rot_mat, image.shape[0:2], flags=cv2.INTER_LINEAR)
    
    # trả về góc ban đầu
    rot_mat = cv2.getRotationMatrix2D(center, -angle, 1.0)
    rotated_image = cv2.warpAffine(rotated_image, rot_mat, image.shape[:2], flags=cv2.INTER_LINEAR)
    
    return rotated_image

def gaussian_noise_attack(image, mean, std):
    noise = np.random.normal(mean, std, image.shape).astype(np.uint8)
    noisy_img = cv2.add(image, noise)
    return noisy_img

def blur_attack(image, const):
    return cv2.GaussianBlur(image, (0, 0), const)

def median_filter_attack(image, kernel_size):
    """
    Apply median filter attack with any kernel size (odd or even)
    Args:
        image: Input image
        kernel_size: Size of the kernel (can be odd or even)
    Returns:
        Filtered image
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    filtered = cv2.medianBlur(image, kernel_size)
    return filtered

def histogram_attack(image):
    """
    Apply histogram equalization attack on the image
    Args:
        image: Input image (grayscale or color)
    Returns:
        Equalized image in the same format as input
    """
    if len(image.shape) == 3:  # Color image
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
    else:  # Already grayscale
        return cv2.equalizeHist(image)

def lowpass_filter_attack(image, sigma):
    kernel_size = int(6 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

def jp2_attack(image, compression_ratio):
    """
    Nén ảnh thành định dạng JPEG2000 bằng OpenCV.
    """
    quality_layer = int(max(1, 100 - compression_ratio))
    params = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), int(quality_layer * 1000)]
    result, encimg = cv2.imencode('.jp2', image, params)
    
    if len(image.shape) == 3:
        attacked_img = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
    else:
        attacked_img = cv2.imdecode(encimg, cv2.IMREAD_GRAYSCALE)
    
    return attacked_img

def sharpen_attack(image, const):
    alpha = 1.5
    beta = -0.5
    gamma = 0
    blurred_image = cv2.GaussianBlur(image, (0, 0), const)
    sharpened_image = cv2.addWeighted(image, alpha, blurred_image, beta, gamma)
    return sharpened_image

def crop_attack(image, crop_percent, direction=None, corner=None):
    height, width = image.shape[:2]
    img_cropped = image.copy()

    if crop_percent < 50:
        crop_height = int(height * crop_percent / 100)
        crop_width = int(width * crop_percent / 100)

        if corner:  # Corner cropping
            crop_solid = np.zeros((crop_height, crop_width, 3), dtype=np.uint8)
            if corner == 'top-left':
                img_cropped[:crop_height, :crop_width] = crop_solid
            elif corner == 'top-right':
                img_cropped[:crop_height, -crop_width:] = crop_solid
            elif corner == 'bottom-left':
                img_cropped[-crop_height:, :crop_width] = crop_solid
            elif corner == 'bottom-right':
                img_cropped[-crop_height:, -crop_width:] = crop_solid
        else:  # Direction cropping
            if direction in ['left', 'right']:
                crop_solid = np.zeros((height, crop_width, 3), dtype=np.uint8)
                if direction == 'left':
                    img_cropped[:, :crop_width] = crop_solid
                else:  # right
                    img_cropped[:, -crop_width:] = crop_solid
            else:  # top or bottom
                crop_solid = np.zeros((crop_height, width, 3), dtype=np.uint8)
                if direction == 'top':
                    img_cropped[:crop_height, :] = crop_solid
                else:  # bottom
                    img_cropped[-crop_height:, :] = crop_solid
    else:
        # For percentages 50% and above, only direction cropping
        crop_height = int(height * crop_percent / 100)
        crop_width = int(width * crop_percent / 100)

        if direction in ['left', 'right']:
            crop_solid = np.zeros((height, crop_width, 3), dtype=np.uint8)
            if direction == 'left':
                img_cropped[:, :crop_width] = crop_solid
            else:  # right
                img_cropped[:, -crop_width:] = crop_solid
        else:  # top or bottom
            crop_solid = np.zeros((crop_height, width, 3), dtype=np.uint8)
            if direction == 'top':
                img_cropped[:crop_height, :] = crop_solid
            else:  # bottom
                img_cropped[-crop_height:, :] = crop_solid

    return img_cropped

def dct2(block):
    return dct(dct(block.T, norm='ortho').T, norm='ortho')

def idct2(block):
    return idct(idct(block.T, norm='ortho').T, norm='ortho')

def compress_jpeg_attack(image, block_size, quality_factor):
    """
    Apply JPEG-like compression using DCT
    Args:
        image: Input image
        block_size: Size of DCT blocks (8 or 16)
        quality_factor: Quality factor (50, 70, or 90)
    """
    if len(image.shape) == 3:
        img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        img = image.copy()
    
    height, width = img.shape
    h_pad = block_size - (height % block_size) if height % block_size != 0 else 0
    w_pad = block_size - (width % block_size) if width % block_size != 0 else 0
    img_padded = np.pad(img, ((0, h_pad), (0, w_pad)), mode='constant')
    
    # Standard JPEG quantization matrix for 8x8
    Q = np.array([
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99]
    ])
    
    # For 16x16, extend the matrix
    if block_size == 16:
        Q = np.tile(Q, (2, 2))
    
    # Scale quantization matrix based on quality factor
    scale = 5000 / quality_factor if quality_factor < 50 else 200 - 2 * quality_factor
    Q = np.floor((Q * scale + 50) / 100)
    Q = np.maximum(Q, 1)
    
    compressed = np.zeros_like(img_padded, dtype=float)
    
    # Process each block
    for i in range(0, img_padded.shape[0], block_size):
        for j in range(0, img_padded.shape[1], block_size):
            block = img_padded[i:i+block_size, j:j+block_size].astype(float) - 128
            dct_block = dct2(block)
            quantized = np.round(dct_block / Q)
            dequantized = quantized * Q
            idct_block = idct2(dequantized)
            compressed[i:i+block_size, j:j+block_size] = idct_block + 128
    
    # Clip values and remove padding
    compressed = np.clip(compressed, 0, 255)
    compressed = compressed[:height, :width]
    
    if len(image.shape) == 3:
        compressed = cv2.cvtColor(compressed.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    else:
        compressed = compressed.astype(np.uint8)
    
    return compressed

def blur_attack(image, sigma):
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    return blurred

def crop_attack(image, crop_percent, direction=None, corner=None):
    height, width = image.shape[:2]
    img_cropped = image.copy()
    
    if crop_percent < 50:
        crop_height = int(height * crop_percent / 100)
        crop_width = int(width * crop_percent / 100)
        
        if corner:  # Corner cropping
            crop_solid = np.zeros((crop_height, crop_width, 3), dtype=np.uint8)  
            if corner == 'top-left':
                img_cropped[:crop_height, :crop_width] = crop_solid
            elif corner == 'top-right':
                img_cropped[:crop_height, -crop_width:] = crop_solid
            elif corner == 'bottom-left':
                img_cropped[-crop_height:, :crop_width] = crop_solid
            elif corner == 'bottom-right':
                img_cropped[-crop_height:, -crop_width:] = crop_solid
        else:  # Direction cropping for < 50%
            if direction in ['left', 'right']:
                crop_solid = np.zeros((height, crop_width, 3), dtype=np.uint8)
                if direction == 'left':
                    img_cropped[:, :crop_width] = crop_solid
                else:  # right
                    img_cropped[:, -crop_width:] = crop_solid
            else:  # top or bottom
                crop_solid = np.zeros((crop_height, width, 3), dtype=np.uint8)
                if direction == 'top':
                    img_cropped[:crop_height, :] = crop_solid
                else:  # bottom
                    img_cropped[-crop_height:, :] = crop_solid
    else:
        # For percentages 50% and above, only direction cropping
        crop_height = int(height * crop_percent / 100)
        crop_width = int(width * crop_percent / 100)
        
        if direction in ['left', 'right']:
            crop_solid = np.zeros((height, crop_width, 3), dtype=np.uint8)
            if direction == 'left':
                img_cropped[:, :crop_width] = crop_solid
            else:  # right
                img_cropped[:, -crop_width:] = crop_solid
        else:  # top or bottom
            crop_solid = np.zeros((crop_height, width, 3), dtype=np.uint8)
            if direction == 'top':
                img_cropped[:crop_height, :] = crop_solid
            else:  # bottom
                img_cropped[-crop_height:, :] = crop_solid

    return img_cropped

def translation_attack(image, shift_x, shift_y):
    height, width = image.shape[:2]
    translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    translated = cv2.warpAffine(image, translation_matrix, (width, height))
    return translated

def histogram_attack(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    equalized = cv2.equalizeHist(gray)
    if len(image.shape) == 3:
        equalized = cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
    return equalized

def lowpass_filter_attack(image, sigma):
    kernel_size = int(6 * sigma + 1)  # Ensure odd kernel size
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

def jp2_attack(image, compression_ratio):
    quality_layer = int(max(1, 100 - compression_ratio))
    params = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), quality_layer]
    result, encimg = cv2.imencode('.jp2', image, params)
    attacked_img = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
    return attacked_img

def sharpen_attack(image, const):
    # điều chỉnh const lớn hơn 1 để thấy độ sắc nét tăng rõ rệt
    alpha = 1.5  # img chiếm 150% trong kết quả
    beta = -0.5  # blurred_image chiếm âm 50% trong kết quả
    gamma = 0    # không cộng thêm giá trị nào vào kết quả
    blurred_image = cv2.GaussianBlur(image, (0, 0), const)
    sharpened_image = cv2.addWeighted(image, alpha, blurred_image, beta, gamma)
    return sharpened_image

def get_image_list(folder_path):
    return [f for f in os.listdir(folder_path) if f.lower().endswith('.bmp') and not f.startswith(('watermarked', 'extracted'))]

def print_menu(images, current_image, attack_types, current_attack):
    clear_screen()
    print("\n=== Watermark Attack System (QRGS) ===")
    print("\nAvailable Images:")
    for i, img in enumerate(images):
        prefix = ">" if i == current_image else " "
        print(f"{prefix} {i+1}. {img}")
    
    print("\nAttack Types:")
    for i, attack in enumerate(attack_types):
        prefix = ">" if i == current_attack else " "
        print(f"{prefix} {i+1}. {attack}")
    
    print("\nControls:")
    print("↑/↓: Navigate")
    print("Tab: Switch between Images/Attacks")
    print("Enter: Select")
    print("Esc: Exit")

def gaussian_noise_attack(image, mean, stddev):
    noise = np.random.normal(mean, stddev, image.shape).astype(np.uint8)
    noisy_img = cv2.add(image, noise)
    return noisy_img

def process_attack(input_folder, watermark_path, image_name, attack_type):
    attack_folder = os.path.join("D:\\PROJECT\\attacks_schur", f"{attack_type.lower().replace(' ', '_')}")
    os.makedirs(attack_folder, exist_ok=True)

    img_path = os.path.join(input_folder, image_name)
    host_image = cv2.imread(img_path)
    if host_image is None:
        print(f"Error: Could not read image {image_name}")
        return

    print(f"\nProcessing {image_name} with {attack_type}...")
    start_time = time.time()
    
    watermarked_path = os.path.join(attack_folder, f"watermarked_{image_name}")
    watermarked_img = embed(img_path, watermark_path, watermarked_path)
    if watermarked_img is None:
        return

    # Process attack based on type
    if attack_type == "Scale":
        scale = float(input("Enter scale factor (e.g., 0.5, 2.0): "))
        attacked_img = scale_attack(watermarked_img, scale)
        param_str = f"_scale{scale}"
    
    elif attack_type == "Salt & Pepper":
        density = float(input("Enter noise density (0-1): "))
        attacked_img = salt_pepper_attack(watermarked_img, density)
        param_str = f"_density{density}"
    
    elif attack_type == "Gaussian Noise":
        mean = float(input("Enter mean (0-255): "))
        std = float(input("Enter standard deviation: "))
        attacked_img = gaussian_noise_attack(watermarked_img, mean, std)
        param_str = f"_mean{mean}_std{std}"
    
    elif attack_type == "Blur":
        const = float(input("Enter blur constant (e.g., 0.4): "))
        attacked_img = blur_attack(watermarked_img, const)
        param_str = f"_const{const}"
    
    elif attack_type == "JPEG":
        print("\nSelect block size:")
        print("1. 8x8")
        print("2. 16x16")
        block_choice = int(input("Enter choice (1-2): "))
        block_size = 8 if block_choice == 1 else 16
        
        print("\nSelect quality factor:")
        print("1. QF = 50")
        print("2. QF = 70")
        print("3. QF = 90")
        qf_choice = int(input("Enter choice (1-3): "))
        quality_factors = [50, 70, 90]
        quality_factor = quality_factors[qf_choice - 1]
        
        attacked_img = compress_jpeg_attack(watermarked_img, block_size, quality_factor)
        param_str = f"_block{block_size}_qf{quality_factor}"
    
    elif attack_type == "Rotation":
        angle = float(input("Enter rotation angle (degrees): "))
        attacked_img = rotation_attack(watermarked_img, angle)
        param_str = f"_angle{angle}"
    
    elif attack_type == "Median":
        kernel = int(input("Enter kernel size: "))
        attacked_img = median_filter_attack(watermarked_img, kernel)
        param_str = f"_kernel{kernel}"

    elif attack_type == "Translation":
        shift_x = int(input("Enter horizontal shift (pixels): "))
        shift_y = int(input("Enter vertical shift (pixels): "))
        attacked_img = translation_attack(watermarked_img, shift_x, shift_y)
        param_str = f"_x{shift_x}y{shift_y}"
    
    elif attack_type == "Histogram":
        attacked_img = histogram_attack(watermarked_img)
        param_str = "_hist"
    
    elif attack_type == "Lowpass Filter":
        sigma = float(input("Enter sigma value (recommended 1-5): "))
        attacked_img = lowpass_filter_attack(watermarked_img, sigma)
        param_str = f"_sigma{sigma}"
    
    elif attack_type == "JPEG2000":
        compression_ratio = float(input("Enter compression ratio (1-100): "))
        attacked_img = jp2_attack(watermarked_img, compression_ratio)
        param_str = f"_cr{compression_ratio}"
    
    elif attack_type == "Sharpen":
        const = float(input("Enter sharpening constant (recommended > 1): "))
        attacked_img = sharpen_attack(watermarked_img, const)
        param_str = f"_const{const}"
    
    elif attack_type == "Crop":
        crop_percent = float(input("Enter crop percentage (0-100): "))
        if crop_percent < 50:
            print("\nSelect cropping type:")
            print("1. Corner cropping")
            print("2. Direction cropping")
            crop_type = int(input("Enter choice (1-2): "))
            
            if crop_type == 1:
                print("\nSelect corner to crop from:")
                print("1. Top-Left")
                print("2. Top-Right")
                print("3. Bottom-Left")
                print("4. Bottom-Right")
                corner_choice = int(input("Enter choice (1-4): "))
                corners = ['top-left', 'top-right', 'bottom-left', 'bottom-right']
                corner = corners[corner_choice - 1]
                attacked_img = crop_attack(watermarked_img, crop_percent, corner=corner)
                param_str = f"_crop{crop_percent}_{corner}"
            else:
                print("\nSelect cropping direction:")
                print("1. Top")
                print("2. Bottom")
                print("3. Left")
                print("4. Right")
                direction_choice = int(input("Enter choice (1-4): "))
                directions = ['top', 'bottom', 'left', 'right']
                direction = directions[direction_choice - 1]
                attacked_img = crop_attack(watermarked_img, crop_percent, direction=direction)
                param_str = f"_crop{crop_percent}_{direction}"
        else:
            print("\nSelect cropping direction:")
            print("1. Top")
            print("2. Bottom")
            print("3. Left")
            print("4. Right")
            direction_choice = int(input("Enter choice (1-4): "))
            directions = ['top', 'bottom', 'left', 'right']
            direction = directions[direction_choice - 1]
            attacked_img = crop_attack(watermarked_img, crop_percent, direction=direction)
            param_str = f"_crop{crop_percent}_{direction}"

    else:
        print(f"Unknown attack type: {attack_type}")
        return

    attack_name = attack_type.lower().replace(' ', '_').replace('&', 'and')
    attacked_folder = os.path.join(attack_folder, f"{attack_name}_images")
    extracted_folder = os.path.join(attack_folder, "extracted_watermarks")
    os.makedirs(attacked_folder, exist_ok=True)
    os.makedirs(extracted_folder, exist_ok=True)

    base_name = os.path.splitext(image_name)[0]
    attacked_path = os.path.join(attacked_folder, f"{attack_name}_{base_name}{param_str}.bmp")
    cv2.imwrite(attacked_path, attacked_img)

    watermark = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)
    original_extracted = extract(watermarked_path,
                               os.path.join(extracted_folder, f"original_{image_name}"))
    extracted_watermark = extract(attacked_path,
                                os.path.join(extracted_folder, f"extracted_{base_name}{param_str}.png"))

    if original_extracted is not None and extracted_watermark is not None:
        psnr_orig, ssim_orig, nc_orig = calculate_metrics(
            host_image, watermarked_img, original_extracted, watermark
        )
        psnr_val, ssim_val, nc_val = calculate_metrics(
            host_image, attacked_img, extracted_watermark, watermark
        )

        print("\nOriginal Metrics:")
        print("---------------------------")
        print(f"PSNR: {psnr_orig:.4f}")
        print(f"SSIM: {ssim_orig:.4f}")
        print(f"NC: {nc_orig:.4f}")

        print(f"\n{attack_type} Results:")
        print("---------------------------")
        print(f"PSNR: {psnr_val:.4f}")
        print(f"SSIM: {ssim_val:.4f}")
        print(f"NC: {nc_val:.4f}")
        print(f"NC degradation: {nc_orig - nc_val:.4f}")

    total_time = time.time() - start_time
    print(f"\nTotal Processing Time: {total_time:.4f} seconds")
    input("\nPress Enter to continue...")

def main():
    input_folder = "Image512"
    watermark_path = "Image512\w_binary.png"

    images = [f for f in os.listdir(input_folder) if f.lower().endswith('.bmp')]
    
    attacks = [
        "Scale",
        "Salt & Pepper",
        "Gaussian Noise",
        "Blur",
        "JPEG",
        "Rotation",
        "Median",
        "Translation",
        "Histogram",
        "Lowpass Filter",
        "JPEG2000",
        "Sharpen",
        "Crop"
    ]
    
    while True:
        clear_screen()
        print("\n=== Schur Watermark Attack System ===\n")
        
        # Display images
        print("Available Images:")
        for i, img in enumerate(images, 1):
            print(f"{i}. {img}")
            
        # Display attacks
        print("\nAvailable Attacks:")
        for i, attack in enumerate(attacks, 1):
            print(f"{i}. {attack}")
            
        print("\nEnter 0 to exit")
        
        # Get user choice
        try:
            img_choice = int(input("\nSelect image (number): ")) - 1
            if img_choice == -1:
                break
            if not 0 <= img_choice < len(images):
                raise ValueError
                
            attack_choice = int(input("Select attack (number): ")) - 1
            if not 0 <= attack_choice < len(attacks):
                raise ValueError
                
            # Process attack
            input_path = os.path.join(input_folder, images[img_choice])
            process_attack(input_folder, watermark_path, images[img_choice], attacks[attack_choice])
            
            input("\nPress Enter to continue...")
            
        except ValueError:
            print("\nInvalid input! Press Enter to continue...")
            input()

if __name__ == "__main__":
    main()