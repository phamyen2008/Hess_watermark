# Hess_new/Schur_new - ATTACK SCRIPT ADAPTED FOR 32x32 BINARY WATERMARK

import cv2
import numpy as np
import os
import time
from PIL import Image
import io

from scipy.ndimage import median_filter
from scipy.fftpack import dct, idct

# ==== NEW: we assume psnr, ssim, nc, calculate_metrics, embed, extract
# are ALREADY DEFINED in a previous cell (your new Hess binary pipeline).
# If they are in the same notebook, just run that cell first. ====


def clear_screen():
    os.system('cls')
# === ADAPTER LAYER: CONNECT IWTHDSVDWatermarking TO ATTACK MENU ===

# Global instance of your Hess/IWT-HD-SVD binary watermark algorithm.
# Adjust strength_factor here if you want to match your main() experiments.
wm_algo = IWTHDSVDWatermarking(strength_factor=0.027)

# Store embedding_info per host image (keyed by filename)
_EMBED_INFO = {}


def embed(host_image, wm_image, image_name):
    """
    Wrapper around IWTHDSVDWatermarking.embed_watermark().

    host_image : HxW or HxWx3 (color host)
    wm_image   : watermark (color or gray); we convert to gray 32x32
    image_name : original filename, used as key for embedding_info
    """
    # Ensure watermark is grayscale (32x32 binary)
    if wm_image.ndim == 3:
        wm_gray = cv2.cvtColor(wm_image, cv2.COLOR_BGR2GRAY)
    else:
        wm_gray = wm_image

    watermarked, embedding_info = wm_algo.embed_watermark(host_image, wm_gray)

    # Save embedding info under original filename
    _EMBED_INFO[image_name] = embedding_info
    return watermarked


def extract(image, name_key):
    """
    Wrapper around IWTHDSVDWatermarking.extract_watermark().

    name_key: the name passed by the attack script.
              For the non-attacked case it is the original image_name.
              For attacked images it is like 'lenna_angle3.0.bmp'.
    We map that back to the correct embedding_info.
    """
    # 1) direct key
    if name_key in _EMBED_INFO:
        emb = _EMBED_INFO[name_key]
    else:
        # 2) try to match by base name prefix
        base = os.path.splitext(name_key)[0]      # e.g. 'lenna_angle3.0'
        emb = None
        for k, v in _EMBED_INFO.items():
            base_k = os.path.splitext(k)[0]       # e.g. 'lenna'
            if base.startswith(base_k):
                emb = v
                break

        if emb is None:
            raise KeyError(f"No embedding_info stored for key '{name_key}'")

    return wm_algo.extract_watermark(image, emb)


def calculate_metrics(orig_host, test_image, orig_wm, extracted_wm):
    """
    Wrapper returning (PSNR, SSIM, NC) instead of a dict,
    so it matches the attack script's expectations.
    """
    m = wm_algo.calculate_metrics(orig_host, test_image, orig_wm, extracted_wm)
    return m["PSNR"], m["SSIM"], m["NC"]

def to_gray_safe(img):
    """Convert to grayscale without crashing if already 1-channel."""
    if img is None:
        return None
    # Already grayscale (H, W)
    if img.ndim == 2:
        return img
    # Single-channel 3D, e.g. (H, W, 1)
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    # Proper color image
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def scale_attack(image, scale_factor):
    h, w = image.shape[:2]
    scaled = cv2.resize(image, (int(w * scale_factor), int(h * scale_factor)))
    return cv2.resize(scaled, (w, h))


def salt_pepper_attack(image, noise_density):
    noisy_img = image.copy()
    salt_pepper_noise = np.zeros_like(image)
    salt_pepper_pixels = np.random.rand(image.shape[0], image.shape[1])

    salt_pepper_noise[salt_pepper_pixels < noise_density / 2] = 0
    salt_pepper_noise[salt_pepper_pixels > 1 - noise_density / 2] = 255

    noisy_img = cv2.add(image, salt_pepper_noise)
    return noisy_img


def rotation_attack(image, angle):
    center = tuple(np.array(image.shape[0:2]) / 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, rot_mat, image.shape[0:2], flags=cv2.INTER_LINEAR)
    rot_mat = cv2.getRotationMatrix2D(center, -angle, 1.0)
    rotated_image = cv2.warpAffine(rotated_image, rot_mat, image.shape[:2], flags=cv2.INTER_LINEAR)
    return rotated_image


def gaussian_noise_attack(image, mean, variance):
    """
    Thêm nhiễu Gaussian vào ảnh.
    """
    sigma = variance ** 0.5
    gauss = np.random.normal(0, sigma, image.shape).astype(np.float32)
    noisy_image = image.astype(np.float32) / 255.0
    noisy_image += gauss
    noisy_image = np.clip(noisy_image, 0, 1)
    noisy_image = (noisy_image * 255).astype(np.uint8)
    return noisy_image


def blur_attack(image, const):
    return cv2.GaussianBlur(image, (0, 0), const)


def compress_jpeg_attack(image, quality_factor):
    """
    Nén JPEG bằng OpenCV với quality_factor (1–100)
    rồi giải nén lại để mô phỏng tấn công JPEG.
    """
    quality_factor = int(max(1, min(quality_factor, 100)))
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality_factor]
    ok, enc = cv2.imencode(".jpg", image, encode_param)
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg, ...) failed")
    attacked = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if attacked is None:
        raise RuntimeError("cv2.imdecode() failed to decode JPEG buffer")
    return attacked


def median_filter_attack(image, kernel_size):
    if image.ndim == 2:
        return median_filter(image, size=(kernel_size, kernel_size), mode='reflect')
    elif image.ndim == 3:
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


def lowpass_filter_attack(image, kernel_size_x, kernel_size_y):
    if kernel_size_x % 2 == 0:
        kernel_size_x += 1
    if kernel_size_y % 2 == 0:
        kernel_size_y += 1
    return cv2.GaussianBlur(image, (kernel_size_x, kernel_size_y), 0)


def jp2_attack(image, compression_ratio):
    """
    JPEG2000 attack using a *compression ratio* parameter.
    """
    compression_ratio = max(1.0, float(compression_ratio))
    rate_x1000 = int(round(1000.0 / compression_ratio))
    rate_x1000 = max(1, min(rate_x1000, 1000))
    params = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), rate_x1000]

    ok, encimg = cv2.imencode(".jp2", image, params)
    if not ok:
        raise ValueError(f"Failed to encode JPEG2000 with rate_x1000={rate_x1000}")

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

        if corner:
            crop_solid = np.zeros((half_height, half_width, 3), dtype=np.uint8)
            if corner == 'top-left':
                img_cropped[:half_height, :half_width] = crop_solid
            elif corner == 'top-right':
                img_cropped[:half_height, half_width:] = crop_solid
            elif corner == 'bottom-left':
                img_cropped[half_height:, :half_width] = crop_solid
            elif corner == 'bottom-right':
                img_cropped[half_height:, half_width:] = crop_solid
        else:
            if direction in ['left', 'right']:
                crop_width = int(width * crop_percent / 100)
                crop_solid = np.zeros((height, crop_width, 3), dtype=np.uint8)
                if direction == 'left':
                    img_cropped[:, :crop_width] = crop_solid
                else:
                    img_cropped[:, -crop_width:] = crop_solid
            else:
                crop_height = int(height * crop_percent / 100)
                crop_solid = np.zeros((crop_height, width, 3), dtype=np.uint8)
                if direction == 'top':
                    img_cropped[:crop_height, :] = crop_solid
                else:
                    img_cropped[-crop_height:, :] = crop_solid
    else:
        crop_height = int(height * crop_percent / 100)
        crop_width = int(width * crop_percent / 100)

        if direction in ['left', 'right']:
            crop_solid = np.zeros((height, crop_width, 3), dtype=np.uint8)
            if direction == 'left':
                img_cropped[:, :crop_width] = crop_solid
            else:
                img_cropped[:, -crop_width:] = crop_solid
        else:
            crop_solid = np.zeros((crop_height, width, 3), dtype=np.uint8)
            if direction == 'top':
                img_cropped[:crop_height, :] = crop_solid
            else:
                img_cropped[-crop_height:, :] = crop_solid

    return img_cropped


def average_filter_attack(image, param):
    return cv2.blur(image, (param, param))


def translation_attack(image, shift_x, shift_y):
    height, width = image.shape[:2]
    translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    translated_image = cv2.warpAffine(image, translation_matrix, (width, height))
    return translated_image


# ===================== MAIN ATTACK PROCESS (ADAPTED) =====================

def process_attack(input_folder, watermark_path, image_name, attack_type, attack_params=None):
    base_dir = "Hess_new_attacks"
    attack_folder = os.path.join(base_dir, attack_type.lower().replace(' ', '_'))
    os.makedirs(attack_folder, exist_ok=True)

    img_path = os.path.join(input_folder, image_name)
    host_image = cv2.imread(img_path)
    if host_image is None:
        print(f"Error: Could not read image {image_name}")
        return

    # ==== CHANGED: load watermark image (color) for new embed() ====
    wm_orig = cv2.imread(watermark_path)
    if wm_orig is None:
        print(f"Error: Could not read watermark {watermark_path}")
        return

    print(f"\nProcessing {image_name} with {attack_type}...")
    start_time = time.time()

    # ==== CHANGED: no flag file, embed() now works on arrays ====
    watermarked_path = os.path.join(attack_folder, f"watermarked_{image_name}")
    # Embed using new Hess binary pipeline (32x32 bits total)
    watermarked_img = embed(host_image, wm_orig, image_name)
    cv2.imwrite(watermarked_path, watermarked_img)

    try:
        # -------- apply selected attack on watermarked image --------
        if attack_type == "Scale":
            if attack_params is None:
                scale_input = input("Enter scale factor (e.g., 0.5, 2.0): ")
                scale = float(scale_input)
            else:
                scale = attack_params
            attacked_img = scale_attack(watermarked_img, scale)
            param_str = f"_scale{scale}"

        elif attack_type == "Salt & Pepper":
            if attack_params is None:
                density_input = input("Enter noise density (0-1): ")
                density = float(density_input)
            else:
                density = attack_params
            attacked_img = salt_pepper_attack(watermarked_img, density)
            param_str = f"_density{density}"

        elif attack_type == "Gaussian Noise":
            if attack_params is None:
                mean_input = input("Enter mean (0-255): ")
                mean = float(mean_input)
                std_input = input("Enter standard deviation: ")
                std = float(std_input)
            else:
                mean, std = attack_params
            attacked_img = gaussian_noise_attack(watermarked_img, mean, std)
            param_str = f"_mean{mean}_std{std}"

        elif attack_type == "Blur":
            if attack_params is None:
                const_input = input("Enter blur constant (e.g., 0.4): ")
                const = float(const_input)
            else:
                const = attack_params
            attacked_img = blur_attack(watermarked_img, const)
            param_str = f"_const{const}"

        elif attack_type == "JPEG":
            if attack_params is None:
                print("\nSelect quality factor:")
                print("1. QF = 50 ")
                print("2. QF = 70 ")
                print("3. QF = 90 ")
                qf_choice_input = input("Enter choice (1-3): ")
                qf_choice = int(qf_choice_input)
                quality_factors = [50, 70, 90]
                quality_factor = quality_factors[qf_choice - 1]
            else:
                quality_factor = attack_params
            attacked_img = compress_jpeg_attack(watermarked_img, quality_factor)
            param_str = f"_qf{quality_factor}"

        elif attack_type == "Rotation":
            if attack_params is None:
                angle_input = input("Enter rotation angle (degrees): ")
                angle = float(angle_input)
            else:
                angle = attack_params
            attacked_img = rotation_attack(watermarked_img, angle)
            param_str = f"_angle{angle}"

        elif attack_type == "Median":
            if attack_params is None:
                kernel_input = input("Enter kernel size: ")
                kernel = int(kernel_input)
            else:
                kernel = attack_params
            attacked_img = median_filter_attack(watermarked_img, kernel)
            param_str = f"_kernel{kernel}"

        elif attack_type == "Translation":
            if attack_params is None:
                shift_x_input = input("Enter horizontal shift (pixels): ")
                shift_x = int(shift_x_input)
                shift_y_input = input("Enter vertical shift (pixels): ")
                shift_y = int(shift_y_input)
            else:
                shift_x, shift_y = attack_params
            attacked_img = translation_attack(watermarked_img, shift_x, shift_y)
            param_str = f"_x{shift_x}y{shift_y}"

        elif attack_type == "Histogram":
            attacked_img = histogram_attack(watermarked_img)
            param_str = "_hist"

        elif attack_type == "Lowpass Filter":
            if attack_params is None:
                print("Enter kernel size (e.g., 100 1 or 100 3):")
                kernel_x_input = input("Kernel size X: ")
                kernel_y_input = input("Kernel size Y: ")
                kernel_x = int(kernel_x_input)
                kernel_y = int(kernel_y_input)
            else:
                kernel_x, kernel_y = attack_params
            attacked_img = lowpass_filter_attack(watermarked_img, kernel_x, kernel_y)
            param_str = f"_kernel{kernel_x}x{kernel_y}"

        elif attack_type == "JPEG2000":
            if attack_params is None:
                compression_ratio_input = input("Enter compression ratio (1-100): ")
                compression_ratio = float(compression_ratio_input)
            else:
                compression_ratio = attack_params
            attacked_img = jp2_attack(watermarked_img, compression_ratio)
            param_str = f"_cr{compression_ratio}"

        elif attack_type == "Sharpen":
            if attack_params is None:
                const_input = input("Enter sharpening constant (recommended > 1): ")
                const = float(const_input)
            else:
                const = attack_params
            attacked_img = sharpen_attack(watermarked_img, const)
            param_str = f"_const{const}"

        elif attack_type == "Crop":
            if attack_params is None:
                crop_percent_input = input("Enter crop percentage (0-100): ")
                crop_percent = float(crop_percent_input)
                if crop_percent < 50:
                    print("\nSelect cropping type:")
                    print("1. Corner cropping")
                    print("2. Direction cropping")
                    crop_type_input = input("Enter choice (1-2): ")
                    crop_type = int(crop_type_input)

                    if crop_type == 1:
                        print("\nSelect corner to crop from:")
                        print("1. Top-Left")
                        print("2. Top-Right")
                        print("3. Bottom-Left")
                        print("4. Bottom-Right")
                        corner_choice_input = input("Enter choice (1-4): ")
                        corner_choice = int(corner_choice_input)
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
                        direction_choice_input = input("Enter choice (1-4): ")
                        direction_choice = int(direction_choice_input)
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
                    direction_choice_input = input("Enter choice (1-4): ")
                    direction_choice = int(direction_choice_input)
                    directions = ['top', 'bottom', 'left', 'right']
                    direction = directions[direction_choice - 1]
                    attacked_img = crop_attack(watermarked_img, crop_percent, direction=direction)
                    param_str = f"_crop{crop_percent}_{direction}"
            else:
                crop_percent, direction = attack_params
                attacked_img = crop_attack(watermarked_img, crop_percent, direction=direction)
                param_str = f"_crop{crop_percent}_{direction}"

        elif attack_type == "Average Filter":
            if attack_params is None:
                param_input = input("Enter kernel size (e.g., 7): ")
                param = int(param_input)
            else:
                param = attack_params
            attacked_img = average_filter_attack(watermarked_img, param)
            param_str = f"_avg{param}"

        # ---------- save attacked image and extract watermarks ----------
        attack_name = attack_type.lower().replace(' ', '_').replace('&', 'and')
        attacked_folder = os.path.join(attack_folder, f"{attack_name}_images")
        extracted_folder = os.path.join(attack_folder, "extracted_watermarks")
        os.makedirs(attacked_folder, exist_ok=True)
        os.makedirs(extracted_folder, exist_ok=True)

        base_name = os.path.splitext(image_name)[0]
        attacked_path = os.path.join(attacked_folder, f"{attack_name}_{base_name}{param_str}.bmp")
        cv2.imwrite(attacked_path, attacked_img)

        # ==== CHANGED: extraction now uses new extract(wm_img, fname) ====
        # original (no attack):
        original_extracted = extract(watermarked_img, image_name)
        cv2.imwrite(
            os.path.join(extracted_folder, f"original_{image_name}"),
            original_extracted
        )

        # attacked:
        extracted_watermark = extract(attacked_img, f"{base_name}{param_str}.bmp")
        cv2.imwrite(
            os.path.join(extracted_folder, f"extracted_{base_name}{param_str}.png"),
            extracted_watermark
        )

        # ==== CHANGED: metrics consistent with new calculate_metrics ====
        watermark_color = cv2.imread(watermark_path)
        if (original_extracted is not None and
                extracted_watermark is not None and
                watermark_color is not None):

            # use safe conversion
            gray_host         = to_gray_safe(host_image)
            gray_wm           = to_gray_safe(watermarked_img)
            gray_attacked     = to_gray_safe(attacked_img)

            gray_wm_orig      = to_gray_safe(watermark_color)
            gray_orig_extracted = to_gray_safe(original_extracted)
            gray_att_extracted  = to_gray_safe(extracted_watermark)

            # original (no attack)
            psnr_orig, ssim_orig, nc_orig = calculate_metrics(
                gray_host, gray_wm, gray_wm_orig, gray_orig_extracted
            )
            # after attack
            psnr_val, ssim_val, nc_val = calculate_metrics(
                gray_host, gray_attacked, gray_wm_orig, gray_att_extracted
            )


            print(f"\n{image_name} - Original Metrics:")
            print("---------------------------")
            print(f"PSNR: {psnr_orig:.2f}")
            print(f"SSIM: {ssim_orig:.4f}")
            print(f"NC: {nc_orig:.4f}")

            print(f"\n{image_name} - {attack_type} Results:")
            print("---------------------------")
            print(f"PSNR: {psnr_val:.2f}")
            print(f"SSIM: {ssim_val:.4f}")
            print(f"NC: {nc_val:.4f}")
            print(f"NC degradation: {nc_orig - nc_val:.4f}")

        total_time = time.time() - start_time
        print(f"\nTotal Processing Time for {image_name}: {total_time:.4f} seconds")

        return {
            'image_name': image_name,
            'psnr_orig': psnr_orig,
            'ssim_orig': ssim_orig,
            'nc_orig': nc_orig,
            'psnr_attacked': psnr_val,
            'ssim_attacked': ssim_val,
            'nc_attacked': nc_val,
            'nc_degradation': nc_orig - nc_val,
            'processing_time': total_time
        }

    except ValueError as e:
        print(f"\nError: Invalid input - {str(e)}")
        return None
    except Exception as e:
        print(f"\nError: {str(e)}")
        return None


def process_batch_attack(input_folder, watermark_path, images, attack_type, attack_params):
    results = []
    total_start_time = time.time()

    print(f"\n=== Bắt đầu tấn công hàng loạt: {attack_type} ===")
    print(f"Số lượng ảnh: {len(images)}")
    print(f"Tham số tấn công: {attack_params}")

    for i, image_name in enumerate(images, 1):
        print(f"\n[{i}/{len(images)}] Đang xử lý: {image_name}")
        result = process_attack(input_folder, watermark_path, image_name, attack_type, attack_params)
        if result:
            results.append(result)

    total_time = time.time() - total_start_time

    print(f"\n=== BÁO CÁO TỔNG HỢP ===")
    print(f"Loại tấn công: {attack_type}")
    print(f"Tham số: {attack_params}")
    print(f"Tổng số ảnh xử lý: {len(results)}")
    print(f"Tổng thời gian: {total_time:.2f} giây")
    print(f"Thời gian trung bình mỗi ảnh: {total_time / len(results):.2f} giây")

    if results:
        avg_nc_degradation = sum(r['nc_degradation'] for r in results) / len(results)
        min_nc_degradation = min(r['nc_degradation'] for r in results)
        max_nc_degradation = max(r['nc_degradation'] for r in results)

        print(f"\nThống kê NC degradation:")
        print(f"Trung bình: {avg_nc_degradation:.4f}")
        print(f"Tối thiểu: {min_nc_degradation:.4f}")
        print(f"Tối đa: {max_nc_degradation:.4f}")

    print(f"\n" + "=" * 60)
    print("🎯 TẤN CÔNG HOÀN THÀNH!")
    print(" Kết quả đã được lưu trong thư mục Hess_new_attacks/")
    print(" Các file ảnh đã tấn công và watermark đã trích xuất đã được lưu")
    print("=" * 60)

    return results


def get_attack_parameters(attack_type):
    # unchanged helper, same as your code
    if attack_type == "Scale":
        scale_input = input("Nhập hệ số scale (ví dụ: 0.5, 2.0): ")
        return float(scale_input)
    elif attack_type == "Salt & Pepper":
        density_input = input("Nhập mật độ nhiễu (0-1): ")
        return float(density_input)
    elif attack_type == "Gaussian Noise":
        mean_input = input("Nhập mean (0-255): ")
        std_input = input("Nhập standard deviation: ")
        return (float(mean_input), float(std_input))
    elif attack_type == "Blur":
        const_input = input("Nhập hằng số blur (ví dụ: 0.4): ")
        return float(const_input)
    elif attack_type == "JPEG":
        print("\nChọn quality factor:")
        print("1. QF = 50")
        print("2. QF = 70")
        print("3. QF = 90")
        qf_choice = int(input("Nhập lựa chọn (1-3): "))
        quality_factors = [50, 70, 90]
        return quality_factors[qf_choice - 1]
    elif attack_type == "Rotation":
        angle_input = input("Nhập góc xoay (độ): ")
        return float(angle_input)
    elif attack_type == "Median":
        kernel_input = input("Nhập kích thước kernel: ")
        return int(kernel_input)
    elif attack_type == "Translation":
        shift_x_input = input("Nhập dịch chuyển ngang (pixels): ")
        shift_y_input = input("Nhập dịch chuyển dọc (pixels): ")
        return (int(shift_x_input), int(shift_y_input))
    elif attack_type == "Histogram":
        return None
    elif attack_type == "Lowpass Filter":
        print("Nhập kích thước kernel (ví dụ: 100 1 hoặc 100 3):")
        kernel_x = int(input("Kernel size X: "))
        kernel_y = int(input("Kernel size Y: "))
        return (kernel_x, kernel_y)
    elif attack_type == "JPEG2000":
        compression_ratio_input = input("Nhập tỷ lệ nén (1-100): ")
        return float(compression_ratio_input)
    elif attack_type == "Sharpen":
        const_input = input("Nhập hằng số sharpening (khuyến nghị > 1): ")
        return float(const_input)
    elif attack_type == "Crop":
        crop_percent_input = input("Nhập phần trăm crop (0-100): ")
        crop_percent = float(crop_percent_input)
        if crop_percent < 50:
            print("\nChọn loại crop:")
            print("1. Corner cropping")
            print("2. Direction cropping")
            crop_type = int(input("Nhập lựa chọn (1-2): "))
            if crop_type == 1:
                print("\nChọn góc để crop:")
                print("1. Top-Left")
                print("2. Top-Right")
                print("3. Bottom-Left")
                print("4. Bottom-Right")
                corner_choice = int(input("Nhập lựa chọn (1-4): "))
                corners = ['top-left', 'top-right', 'bottom-left', 'bottom-right']
                corner = corners[corner_choice - 1]
                return (crop_percent, corner)
            else:
                print("\nChọn hướng crop:")
                print("1. Top")
                print("2. Bottom")
                print("3. Left")
                print("4. Right")
                direction_choice = int(input("Nhập lựa chọn (1-4): "))
                directions = ['top', 'bottom', 'left', 'right']
                direction = directions[direction_choice - 1]
                return (crop_percent, direction)
        else:
            print("\nChọn hướng crop:")
            print("1. Top")
            print("2. Bottom")
            print("3. Left")
            print("4. Right")
            direction_choice = int(input("Nhập lựa chọn (1-4): "))
            directions = ['top', 'bottom', 'left', 'right']
            direction = directions[direction_choice - 1]
            return (crop_percent, direction)
    elif attack_type == "Average Filter":
        param_input = input("Nhập kích thước kernel (ví dụ: 7): ")
        return int(param_input)


def main():
    input_folder = "/content"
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
        "Crop",
        "Average Filter"
    ]

    while True:
        clear_screen()
        print("\n=== Su New Watermark Attack System (Hess 32x32 binary) ===\n")

        print("Chọn chế độ tấn công:")
        print("1. Tấn công một ảnh")
        print("2. Tấn công hàng loạt ảnh")
        print("0. Thoát")

        try:
            mode_choice = int(input("\nNhập lựa chọn (0-2): "))

            if mode_choice == 0:
                break
            elif mode_choice == 1:
                print("\nDanh sách ảnh có sẵn:")
                for i, img in enumerate(images, 1):
                    print(f"{i}. {img}")

                print("\nDanh sách tấn công có sẵn:")
                for i, attack in enumerate(attacks, 1):
                    print(f"{i}. {attack}")

                img_choice = int(input("\nChọn ảnh (số): ")) - 1
                if not 0 <= img_choice < len(images):
                    raise ValueError("Lựa chọn ảnh không hợp lệ")

                attack_choice = int(input("Chọn tấn công (số): ")) - 1
                if not 0 <= attack_choice < len(attacks):
                    raise ValueError("Lựa chọn tấn công không hợp lệ")

                process_attack(input_folder, watermark_path, images[img_choice], attacks[attack_choice])

                print(f"\n" + "=" * 60)
                print("🎯 TẤN CÔNG HOÀN THÀNH!")
                print(" Kết quả đã được hiển thị ở trên")
                print("💾 File ảnh đã tấn công và watermark đã trích xuất đã được lưu")
                print("=" * 60)
                input("\n⏸️  Nhấn Enter để quay lại menu chính...")

            elif mode_choice == 2:
                print("\nDanh sách tấn công có sẵn:")
                for i, attack in enumerate(attacks, 1):
                    print(f"{i}. {attack}")

                attack_choice = int(input("\nChọn tấn công (số): ")) - 1
                if not 0 <= attack_choice < len(attacks):
                    raise ValueError("Lựa chọn tấn công không hợp lệ")

                attack_type = attacks[attack_choice]
                attack_params = get_attack_parameters(attack_type)

                print(f"\n🚀 Bắt đầu tấn công hàng loạt: {attack_type}")
                print(f"Tham số: {attack_params}")
                print(f"Số lượng ảnh: {len(images)}")
                print("=" * 50)

                process_batch_attack(input_folder, watermark_path, images, attack_type, attack_params)

                input("\n⏸️  Nhấn Enter để quay lại menu chính...")

            else:
                raise ValueError("Lựa chọn không hợp lệ")

        except ValueError as e:
            print(f"\nLỗi: {str(e)}")
            input("\nNhấn Enter để tiếp tục...")
        except Exception as e:
            print(f"\nLỗi không mong muốn: {str(e)}")
            input("\nNhấn Enter để tiếp tục...")


if __name__ == "__main__":
    main()
