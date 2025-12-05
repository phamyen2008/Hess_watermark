
import cv2
import numpy as np
import os
import time
from HessB_Nha2023 import embed, extract, calculate_metrics
from scipy.fftpack import dct, idct
from wand.image import Image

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

# def gaussian_noise_attack(image, mean, std):
#     noise = np.random.normal(mean, std, image.shape).astype(np.uint8)
#     noisy_img = cv2.add(image, noise)
#     return noisy_img


# def gaussian_noise_attack(image, mean, std):
#     # Chuẩn hóa về [0,1]
#     img_float = image.astype(np.float32) / 255.0
#     noise = np.random.normal(mean, std, image.shape).astype(np.float32)
#     noisy_img = np.clip(img_float + noise, 0.0, 1.0)
#     return (noisy_img * 255).astype(np.uint8)



def gaussian_noise_attack(image, mean, variance):
    """
    Thêm nhiễu Gaussian vào ảnh.

    Parameters:
    - image: Ảnh đầu vào (numpy array).
    - variance: Phương sai của nhiễu (giá trị càng lớn thì nhiễu càng nhiều).

    Returns:
    - Ảnh đã bị nhiễu Gaussian.
    """
    # Tính độ lệch chuẩn từ phương sai
    sigma = variance ** 0.5

    # Tạo Gaussian noise với trung bình 0 và độ lệch chuẩn sigma
    gauss = np.random.normal(0, sigma, image.shape).astype(np.float32)

    # Chuyển ảnh sang kiểu float32 để cộng noise
    noisy_image = image.astype(np.float32) / 255.0

    # Thêm nhiễu vào ảnh
    noisy_image += gauss

    # Giới hạn giá trị trong khoảng [0,1]
    noisy_image = np.clip(noisy_image, 0, 1)

    # Chuyển về định dạng uint8 (0-255)
    noisy_image = (noisy_image * 255).astype(np.uint8)

    return noisy_image



def blur_attack(image, const):
    return cv2.GaussianBlur(image, (0, 0), const)

def compress_jpeg_attack(image, quality_factor):
    temp_input = 'temp_input.bmp'
    temp_output = 'temp_output.jpg'
    cv2.imwrite(temp_input, image)
    with Image(filename=temp_input) as img:
        img.compression_quality = quality_factor
        img.save(filename=temp_output)
    attacked_img = cv2.imread(temp_output)
    os.remove(temp_input)
    os.remove(temp_output)
    return attacked_img

def median_filter_attack(image, kernel_size):
    if kernel_size % 2 == 0:
        kernel_size += 1
    image = np.clip(image, 0, 255).astype(np.uint8)
    filtered = cv2.medianBlur(image, kernel_size)
    return filtered

def histogram_attack(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
    else:
        return cv2.equalizeHist(image)

def lowpass_filter_attack(image, sigma):
    kernel_size = int(6 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

# def jp2_attack(image, compression_ratio):
#     quality_layer = int(max(1, 100 - compression_ratio))
#     params = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), quality_layer]
#     result, encimg = cv2.imencode('.jp2', image, params)
#     attacked_img = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
#     return attacked_img

def jp2_attack(image, compression_ratio):
    """
    Tấn công JPEG2000 với compression_ratio ∈ [1, 100]
    - compression_ratio = 10 → compression_x1000 = 100
    - compression_ratio = 80 → compression_x1000 = 800
    """
    compression_ratio = max(1, min(compression_ratio, 100))  # Giới hạn [1, 100]
    compression_x1000 = int(compression_ratio * 10)  # chuyển về [10, 1000]

    params = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), compression_x1000]
    result, encimg = cv2.imencode('.jp2', image, params)

    if not result:
        raise ValueError("Không thể mã hóa ảnh JPEG2000")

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

def process_attack(input_folder, watermark_path, image_name, attack_type):
    base_dir = "attacks_HessB_Nha2023"
    attack_folder = os.path.join(base_dir, attack_type.lower().replace(' ', '_'))
    os.makedirs(attack_folder, exist_ok=True)

    img_path = os.path.join(input_folder, image_name)
    host_image = cv2.imread(img_path)
    if host_image is None:
        print(f"Lỗi: Không đọc được ảnh {image_name}")
        return

    print(f"\nĐang xử lý {image_name} với tấn công {attack_type}...")
    start_time = time.time()
    watermarked_path = os.path.join(attack_folder, f"watermarked_{image_name}")
    watermarked_img = embed(img_path, watermark_path, watermarked_path)
    if watermarked_img is None:
        return

    try:
        if attack_type == "Scale":
            scale_input = input("Nhập hệ số scale (ví dụ: 0.5, 2.0): ")
            scale = float(scale_input)
            attacked_img = scale_attack(watermarked_img, scale)
            param_str = f"_scale{scale}"
        elif attack_type == "Salt & Pepper":
            density_input = input("Nhập mật độ nhiễu (0-1): ")
            density = float(density_input)
            attacked_img = salt_pepper_attack(watermarked_img, density)
            param_str = f"_density{density}"
        elif attack_type == "Gaussian Noise":
            mean_input = input("Nhập mean (0-255): ")
            mean = float(mean_input)
            std_input = input("Nhập độ lệch chuẩn: ")
            std = float(std_input)
            attacked_img = gaussian_noise_attack(watermarked_img, mean, std)
            param_str = f"_mean{mean}_std{std}"
        elif attack_type == "Blur":
            const_input = input("Nhập hằng số blur (ví dụ: 0.4): ")
            const = float(const_input)
            attacked_img = blur_attack(watermarked_img, const)
            param_str = f"_const{const}"
        elif attack_type == "JPEG":
            print("\nChọn quality factor:")
            print("1. QF = 50 ")
            print("2. QF = 70 ")
            print("3. QF = 90 ")
            qf_choice_input = input("Nhập lựa chọn (1-3): ")
            qf_choice = int(qf_choice_input)
            quality_factors = [50, 70, 90]
            quality_factor = quality_factors[qf_choice - 1]
            attacked_img = compress_jpeg_attack(watermarked_img, quality_factor)
            param_str = f"_qf{quality_factor}"
        elif attack_type == "Rotation":
            angle_input = input("Nhập góc xoay (độ): ")
            angle = float(angle_input)
            attacked_img = rotation_attack(watermarked_img, angle)
            param_str = f"_angle{angle}"
        elif attack_type == "Median":
            kernel_input = input("Nhập kích thước kernel: ")
            kernel = int(kernel_input)
            attacked_img = median_filter_attack(watermarked_img, kernel)
            param_str = f"_kernel{kernel}"
        elif attack_type == "Translation":
            shift_x_input = input("Nhập dịch chuyển ngang (pixel): ")
            shift_x = int(shift_x_input)
            shift_y_input = input("Nhập dịch chuyển dọc (pixel): ")
            shift_y = int(shift_y_input)
            attacked_img = np.roll(watermarked_img, shift=(shift_y, shift_x), axis=(0, 1))
            param_str = f"_x{shift_x}y{shift_y}"
        elif attack_type == "Histogram":
            attacked_img = histogram_attack(watermarked_img)
            param_str = "_hist"
        elif attack_type == "Lowpass Filter":
            sigma_input = input("Nhập sigma (khuyến nghị 1-5): ")
            sigma = float(sigma_input)
            attacked_img = lowpass_filter_attack(watermarked_img, sigma)
            param_str = f"_sigma{sigma}"
        elif attack_type == "JPEG2000":
            compression_ratio_input = input("Nhập tỷ lệ nén (1-100): ")
            compression_ratio = float(compression_ratio_input)
            attacked_img = jp2_attack(watermarked_img, compression_ratio)
            param_str = f"_cr{compression_ratio}"
        elif attack_type == "Sharpen":
            const_input = input("Nhập hằng số sharpen (khuyến nghị > 1): ")
            const = float(const_input)
            attacked_img = sharpen_attack(watermarked_img, const)
            param_str = f"_const{const}"
        elif attack_type == "Crop":
            crop_percent_input = input("Nhập phần trăm crop (0-100): ")
            crop_percent = float(crop_percent_input)
            if crop_percent < 50:
                print("\nChọn kiểu crop:")
                print("1. Crop góc")
                print("2. Crop theo hướng")
                crop_type_input = input("Nhập lựa chọn (1-2): ")
                crop_type = int(crop_type_input)
                if crop_type == 1:
                    print("\nChọn góc crop:")
                    print("1. Trên-Trái")
                    print("2. Trên-Phải")
                    print("3. Dưới-Trái")
                    print("4. Dưới-Phải")
                    corner_choice_input = input("Nhập lựa chọn (1-4): ")
                    corner_choice = int(corner_choice_input)
                    corners = ['top-left', 'top-right', 'bottom-left', 'bottom-right']
                    corner = corners[corner_choice - 1]
                    attacked_img = crop_attack(watermarked_img, crop_percent, corner=corner)
                    param_str = f"_crop{crop_percent}_{corner}"
                else:
                    print("\nChọn hướng crop:")
                    print("1. Trên")
                    print("2. Dưới")
                    print("3. Trái")
                    print("4. Phải")
                    direction_choice_input = input("Nhập lựa chọn (1-4): ")
                    direction_choice = int(direction_choice_input)
                    directions = ['top', 'bottom', 'left', 'right']
                    direction = directions[direction_choice - 1]
                    attacked_img = crop_attack(watermarked_img, crop_percent, direction=direction)
                    param_str = f"_crop{crop_percent}_{direction}"
            else:
                print("\nChọn hướng crop:")
                print("1. Trên")
                print("2. Dưới")
                print("3. Trái")
                print("4. Phải")
                direction_choice_input = input("Nhập lựa chọn (1-4): ")
                direction_choice = int(direction_choice_input)
                directions = ['top', 'bottom', 'left', 'right']
                direction = directions[direction_choice - 1]
                attacked_img = crop_attack(watermarked_img, crop_percent, direction=direction)
                param_str = f"_crop{crop_percent}_{direction}"
        else:
            print(f"Không nhận diện được loại tấn công: {attack_type}")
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
        original_extracted = extract(watermarked_path, os.path.join(extracted_folder, f"original_{image_name}"))
        extracted_watermark = extract(attacked_path, os.path.join(extracted_folder, f"extracted_{base_name}{param_str}.png"))

        if original_extracted is not None and extracted_watermark is not None:
            psnr_orig, ssim_orig, nc_orig = calculate_metrics(host_image, watermarked_img, original_extracted, watermark)
            psnr_val, ssim_val, nc_val = calculate_metrics(host_image, attacked_img, extracted_watermark, watermark)
            print("\nChỉ số gốc:")
            print("---------------------------")
            print(f"PSNR: {psnr_orig:.2f}")
            print(f"SSIM: {ssim_orig:.4f}")
            print(f"NC: {nc_orig:.4f}")
            print(f"\nKết quả sau tấn công {attack_type}:")
            print("---------------------------")
            print(f"PSNR: {psnr_val:.4f}")
            print(f"SSIM: {ssim_val:.4f}")
            print(f"NC: {nc_val:.4f}")
            print(f"NC giảm: {nc_orig - nc_val:.4f}")

        total_time = time.time() - start_time
        print(f"\nThời gian xử lý: {total_time:.4f} giây")

    except ValueError as e:
        print(f"\nLỗi: Dữ liệu nhập không hợp lệ - {str(e)}")
    except Exception as e:
        print(f"\nLỗi: {str(e)}")
    input("\nNhấn Enter để tiếp tục...")

def main():
    input_folder = "Image512"
    watermark_path = os.path.join(input_folder, "w0_binary.png")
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
        print("\n=== IQRD Watermark Attack System ===\n")
        print("Danh sách ảnh:")
        for i, img in enumerate(images, 1):
            print(f"{i}. {img}")
        print("\nCác loại tấn công:")
        for i, attack in enumerate(attacks, 1):
            print(f"{i}. {attack}")
        print("\nNhập 0 để thoát")
        try:
            img_choice = int(input("\nChọn ảnh (số thứ tự): ")) - 1
            if img_choice == -1:
                break
            if not 0 <= img_choice < len(images):
                raise ValueError("Chọn ảnh không hợp lệ")
            attack_choice = int(input("Chọn loại tấn công (số thứ tự): ")) - 1
            if not 0 <= attack_choice < len(attacks):
                raise ValueError("Chọn loại tấn công không hợp lệ")
            process_attack(input_folder, watermark_path, images[img_choice], attacks[attack_choice])
        except ValueError as e:
            print(f"\nLỗi: {str(e)}")
            input("\nNhấn Enter để tiếp tục...")
        except Exception as e:
            print(f"\nLỗi không xác định: {str(e)}")
            input("\nNhấn Enter để tiếp tục...")

if __name__ == "__main__":
    main()