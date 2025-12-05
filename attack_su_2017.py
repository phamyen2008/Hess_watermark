import cv2
import numpy as np
import os
import time
from msvcrt import getch
from Schur_Su2017 import embed, extract, calculate_metrics
from scipy.fftpack import dct, idct
from wand.image import Image
from scipy.ndimage import median_filter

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
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, rot_mat, image.shape[0:2], flags=cv2.INTER_LINEAR)
    rot_mat = cv2.getRotationMatrix2D(center, -angle, 1.0)
    rotated_image = cv2.warpAffine(rotated_image, rot_mat, image.shape[:2], flags=cv2.INTER_LINEAR)
    return rotated_image

def gaussian_noise_attack(image, mean, std):
    noise = np.random.normal(mean, std, image.shape).astype(np.uint8)
    noisy_img = cv2.add(image, noise)
    return noisy_img

def blur_attack(image, const):
    return cv2.GaussianBlur(image, (0, 0), const)

# def median_filter_attack(image, kernel_size):
#     if kernel_size % 2 == 0:
#         kernel_size += 1
#     filtered = cv2.medianBlur(image, kernel_size)
#     return filtered

def median_filter_attack(image, kernel_size):
    if image.ndim == 2:
        # Grayscale
        return median_filter(image, size=(kernel_size, kernel_size), mode='reflect')
    elif image.ndim == 3:
        # RGB
        return np.stack([
            median_filter(image[:, :, c], size=(kernel_size, kernel_size), mode='reflect')
            for c in range(image.shape[2])
        ], axis=2)
    else:
        raise ValueError("Unsupported image dimensions")

def histogram_attack(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
    else:
        return cv2.equalizeHist(image)


def compress_jpeg_attack(image, quality_factor):
    """Apply JPEG compression with specified quality factor (0-100) using ImageMagick"""
    # Save the input image temporarily
    temp_input = 'temp_input.bmp'
    temp_output = 'temp_output.jpg'
    cv2.imwrite(temp_input, image)
    
    # Use ImageMagick to compress
    with Image(filename=temp_input) as img:
        img.compression_quality = quality_factor
        img.save(filename=temp_output)
    
    # Read back the compressed image
    attacked_img = cv2.imread(temp_output)
    
    # Clean up temporary files
    os.remove(temp_input)
    os.remove(temp_output)
    
    return attacked_img

def lowpass_filter_attack(image, sigma):
    kernel_size = int(6 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

def jp2_attack(image, compression_ratio):
    """
    # Nén ảnh thành định dạng JPEG2000 với tỷ lệ nén cụ thể (ví dụ: 10:1 hoặc 5:1)
    #
    # Parameters:
    # - image: Ảnh đầu vào
    # - compression_ratio: Tỷ lệ nén mong muốn (ví dụ 10 tương ứng 10:1)
    # """
    # # Chuyển đổi tỷ lệ nén sang tham số nén OpenCV (x1000)
    # compression_x1000 = int(compression_ratio * 1000)
    #
    # # Thiết lập tham số nén
    # params = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), compression_x1000]
    #
    # # Nén ảnh
    # result, encimg = cv2.imencode('.jp2', image, params)
    #
    # # Đọc lại ảnh đã nén
    # if len(image.shape) == 3:  # Màu
    #     attacked_img = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
    # else:  # Xám
    #     attacked_img = cv2.imdecode(encimg, cv2.IMREAD_GRAYSCALE)
    #
    # return attacked_img

    # Ensure compression_ratio is at least 1
    compression_ratio = max(1.0, float(compression_ratio))

    # Map compression ratio → OpenCV's "rate_x1000" parameter
    # Bigger compression_ratio → smaller param_x1000 → more compression
    rate_x1000 = int(round(1000.0 / compression_ratio))
    rate_x1000 = max(1, min(rate_x1000, 1000))  # clamp to [1, 1000]

    params = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), rate_x1000]

    # Encode to JPEG2000 in memory
    ok, encimg = cv2.imencode(".jp2", image, params)
    if not ok:
        raise ValueError(f"Failed to encode JPEG2000 with rate_x1000={rate_x1000}")

    # Decode back to simulate attack
    read_flag = cv2.IMREAD_COLOR if image.ndim == 3 else cv2.IMREAD_GRAYSCALE
    attacked_img = cv2.imdecode(encimg, read_flag)
    if attacked_img is None:
        raise ValueError("Failed to decode JPEG2000 buffer")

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
        half_height = height // 2
        half_width = width // 2
        
        if corner:  # Corner cropping
            crop_solid = np.zeros((half_height, half_width, 3), dtype=np.uint8)  
            if corner == 'top-left':
                img_cropped[:half_height, :half_width] = crop_solid
            elif corner == 'top-right':
                img_cropped[:half_height, half_width:] = crop_solid
            elif corner == 'bottom-left':
                img_cropped[half_height:, :half_width] = crop_solid
            elif corner == 'bottom-right':
                img_cropped[half_height:, half_width:] = crop_solid
        else:  # Direction cropping
            if direction in ['left', 'right']:
                crop_width = int(width * crop_percent / 100)
                crop_solid = np.zeros((height, crop_width, 3), dtype=np.uint8)
                if direction == 'left':
                    img_cropped[:, :crop_width] = crop_solid
                else:  # right
                    img_cropped[:, -crop_width:] = crop_solid
            else:  # top or bottom
                crop_height = int(height * crop_percent / 100)
                crop_solid = np.zeros((crop_height, width, 3), dtype=np.uint8)
                if direction == 'top':
                    img_cropped[:crop_height, :] = crop_solid
                else:  # bottom
                    img_cropped[-crop_height:, :] = crop_solid
    else:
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

def process_attack(input_folder, watermark_path, image_name, attack_type):
    base_dir = "attacks_su_2017"
    attack_folder = os.path.join(base_dir, attack_type.lower().replace(' ', '_'))
    os.makedirs(attack_folder, exist_ok=True)

    img_path = os.path.join(input_folder, image_name)
    host_image = cv2.imread(img_path)
    wm_image = cv2.imread(watermark_path)
    if host_image is None or wm_image is None:
        print(f"Error: Could not read image {image_name} or watermark")
        return

    print(f"\nProcessing {image_name} with {attack_type}...")
    start_time = time.time()
    
    watermarked_img = embed(host_image, wm_image)
    if watermarked_img is None or not isinstance(watermarked_img, np.ndarray):
        print("Error: Watermarked image is invalid.")
        return

    try:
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
            print("\nSelect quality factor:")
            print("1. QF = 50 ")
            print("2. QF = 70 ")
            print("3. QF = 90 ")
            qf_choice = int(input("Enter choice (1-3): "))
            qf_map = {1: 50, 2: 70, 3: 90}
            qf = qf_map.get(qf_choice, 70)
            attacked_img = compress_jpeg_attack(watermarked_img, qf)
            param_str = f"_qf{qf}"
        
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
            compression_ratio = float(input("Enter compression ratio (e.g., 10 for 10:1): "))
            attacked_img = jp2_attack(watermarked_img, compression_ratio)
            param_str = f"_cr{compression_ratio}to1"
        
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

        # Trích xuất watermark từ ảnh đã nhúng và ảnh bị tấn công
        extracted_wm_orig = extract(watermarked_img)
        extracted_wm_attack = extract(attacked_img)

        # Lưu watermark đã trích xuất
        orig_wm_path = os.path.join(extracted_folder, f"original_{base_name}.png")
        attack_wm_path = os.path.join(extracted_folder, f"extracted_{base_name}{param_str}.png")
        cv2.imwrite(orig_wm_path, extracted_wm_orig)
        cv2.imwrite(attack_wm_path, extracted_wm_attack)

        # Tính toán các chỉ số đánh giá
        psnr_orig, ssim_orig, nc_orig = calculate_metrics(
            cv2.cvtColor(host_image, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(watermarked_img, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(wm_image, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(extracted_wm_orig, cv2.COLOR_BGR2GRAY)
        )
        psnr_val, ssim_val, nc_val = calculate_metrics(
            cv2.cvtColor(host_image, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(attacked_img, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(wm_image, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(extracted_wm_attack, cv2.COLOR_BGR2GRAY)
        )

        print("\nOriginal Metrics:")
        print("---------------------------")
        print(f"PSNR: {psnr_orig:.4f}")
        print(f"SSIM: {ssim_orig:.4f}")
        print(f"NC: {nc_orig:.4f}")

        print(f"\n{attack_type} Results:")
        print("---------------------------")
        print(f"PSNR: {psnr_val:.2f}")
        print(f"SSIM: {ssim_val:.4f}")
        print(f"NC: {nc_val:.4f}")
        print(f"NC degradation: {nc_orig - nc_val:.4f}")

        total_time = time.time() - start_time
        print(f"\nTotal Processing Time: {total_time:.4f} seconds")

    except ValueError as e:
        print(f"\nError: Invalid input - {str(e)}")
    except Exception as e:
        print(f"\nError: {str(e)}")
    
    input("\nPress Enter to continue...")

def main():
    input_folder = "Image512"
    watermark_path = os.path.join(input_folder, "w_binary.png")
    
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
        print("\n=== 2017 Schur Watermark Attack System ===\n")
        
        print("Available Images:")
        for i, img in enumerate(images, 1):
            print(f"{i}. {img}")
            
        print("\nAvailable Attacks:")
        for i, attack in enumerate(attacks, 1):
            print(f"{i}. {attack}")
            
        print("\nEnter 0 to exit")
        
        try:
            img_choice = int(input("\nSelect image (number): ")) - 1
            if img_choice == -1:
                break
            if not 0 <= img_choice < len(images):
                raise ValueError("Invalid image selection")
                
            attack_choice = int(input("Select attack (number): ")) - 1
            if not 0 <= attack_choice < len(attacks):
                raise ValueError("Invalid attack selection")
                
            process_attack(input_folder, watermark_path, images[img_choice], attacks[attack_choice])
            
        except ValueError as e:
            print(f"\nError: {str(e)}")
            input("\nPress Enter to continue...")
        except Exception as e:
            print(f"\nUnexpected error: {str(e)}")
            input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()