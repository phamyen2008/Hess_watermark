import cv2
import numpy as np
import os
import time
from msvcrt import getch
from Schur_Su2019_new import embed, extract, calculate_metrics
from scipy.fftpack import dct, idct
from wand.image import Image
from scipy.ndimage import median_filter
def clear_screen():
    os.system('cls')

def scale_attack(image, scale_factor):
    """Tấn công thay đổi kích thước"""
    h, w = image.shape[:2]
    scaled = cv2.resize(image, (int(w*scale_factor), int(h*scale_factor)))
    return cv2.resize(scaled, (w, h))

def salt_pepper_attack(image, noise_density):
    """Tấn công nhiễu muối tiêu"""
    noisy_img = image.copy()
    salt_pepper_noise = np.zeros_like(image)
    salt_pepper_pixels = np.random.rand(image.shape[0], image.shape[1])
    
    salt_pepper_noise[salt_pepper_pixels < noise_density/2] = 0
    salt_pepper_noise[salt_pepper_pixels > 1 - noise_density/2] = 255
    
    noisy_img = cv2.add(image, salt_pepper_noise)
    return noisy_img

def rotation_attack(image, angle):
    """Tấn công xoay ảnh"""
    center = tuple(np.array(image.shape[0:2])/2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated_image = cv2.warpAffine(image, rot_mat, image.shape[0:2], flags=cv2.INTER_LINEAR)
    rot_mat = cv2.getRotationMatrix2D(center, -angle, 1.0)
    rotated_image = cv2.warpAffine(rotated_image, rot_mat, image.shape[:2], flags=cv2.INTER_LINEAR)
    return rotated_image

def gaussian_noise_attack(image, mean, variance):

    sigma = variance ** 0.5
    gauss = np.random.normal(0, sigma, image.shape).astype(np.float32)
    noisy_image = image.astype(np.float32) / 255.0
    noisy_image += gauss
    noisy_image = np.clip(noisy_image, 0, 1)
    noisy_image = (noisy_image * 255).astype(np.uint8)
    return noisy_image

# def gaussian_noise_attack(image, mean, std):
#     # Chuẩn hóa về [0,1]
#     img_float = image.astype(np.float32) / 255.0
#     noise = np.random.normal(mean, std, image.shape).astype(np.float32)
#     noisy_img = np.clip(img_float + noise, 0.0, 1.0)
#     return (noisy_img * 255).astype(np.uint8)

def blur_attack(image, const):
    """Tấn công làm mờ"""
    return cv2.GaussianBlur(image, (0, 0), const)

# def median_filter_attack(image, kernel_size):
#     """Tấn công lọc trung vị"""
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
    """Tấn công cân bằng histogram"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)
    else:
        return cv2.equalizeHist(image)

def compress_jpeg_attack(image, quality_factor):
    """Tấn công nén JPEG với chất lượng cụ thể (0-100) sử dụng ImageMagick"""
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

def lowpass_filter_attack(image, sigma):
    """Tấn công lọc thông thấp"""
    kernel_size = int(6 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def jp2_attack(image, compression_ratio):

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
    """Tấn công làm sắc nét"""
    alpha = 1.5
    beta = -0.5
    gamma = 0
    blurred_image = cv2.GaussianBlur(image, (0, 0), const)
    sharpened_image = cv2.addWeighted(image, alpha, blurred_image, beta, gamma)
    return sharpened_image

def crop_attack(image, crop_percent, direction=None, corner=None):
    """Tấn công cắt ảnh"""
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

def get_attack_params(attack_type):
    """Lấy tham số cho loại tấn công cụ thể"""
    params = {}
    
    if attack_type == "Scale":
        params['scale'] = float(input("Nhập hệ số tỷ lệ (ví dụ: 0.5, 2.0): "))
    
    elif attack_type == "Salt & Pepper":
        params['density'] = float(input("Nhập mật độ nhiễu (0-1): "))
    
    elif attack_type == "Rotation":
        params['angle'] = float(input("Nhập góc xoay (độ): "))
    
    elif attack_type == "Gaussian Noise":
        params['mean'] = float(input("Nhập giá trị trung bình: "))
        params['std'] = float(input("Nhập độ lệch chuẩn: "))
    
    elif attack_type == "Blur":
        params['const'] = float(input("Nhập hằng số blur: "))
    
    elif attack_type == "Median":
        params['kernel_size'] = int(input("Nhập kích thước kernel: "))
    
    elif attack_type == "JPEG":
        print("\nChọn chất lượng JPEG:")
        print("1. QF = 50")
        print("2. QF = 70")
        print("3. QF = 90")
        qf_choice = int(input("Nhập lựa chọn (1-3): "))
        qf_map = {1: 50, 2: 70, 3: 90}
        params['quality'] = qf_map.get(qf_choice, 70)
    
    elif attack_type == "Histogram":
        # Không cần tham số cho histogram
        pass
    
    elif attack_type == "Lowpass Filter":
        params['sigma'] = float(input("Nhập giá trị sigma (khuyến nghị 1-5): "))
    
    elif attack_type == "JPEG2000":
        params['ratio'] = float(input("Nhập tỷ lệ nén (ví dụ: 10 cho 10:1): "))
    
    elif attack_type == "Sharpen":
        params['const'] = float(input("Nhập hằng số sharpen (khuyến nghị > 1): "))
    
    elif attack_type == "Crop":
        params['crop_percent'] = float(input("Nhập phần trăm cắt (0-100): "))
        if params['crop_percent'] < 50:
            print("\nChọn loại cắt:")
            print("1. Cắt góc")
            print("2. Cắt hướng")
            crop_type = int(input("Nhập lựa chọn (1-2): "))
            
            if crop_type == 1:
                print("\nChọn góc để cắt:")
                print("1. Góc trên-trái")
                print("2. Góc trên-phải")
                print("3. Góc dưới-trái")
                print("4. Góc dưới-phải")
                corner_choice = int(input("Nhập lựa chọn (1-4): "))
                corners = ['top-left', 'top-right', 'bottom-left', 'bottom-right']
                params['corner'] = corners[corner_choice - 1]
            else:
                print("\nChọn hướng cắt:")
                print("1. Trên")
                print("2. Dưới")
                print("3. Trái")
                print("4. Phải")
                direction_choice = int(input("Nhập lựa chọn (1-4): "))
                directions = ['top', 'bottom', 'left', 'right']
                params['direction'] = directions[direction_choice - 1]
        else:
            print("\nChọn hướng cắt:")
            print("1. Trên")
            print("2. Dưới")
            print("3. Trái")
            print("4. Phải")
            direction_choice = int(input("Nhập lựa chọn (1-4): "))
            directions = ['top', 'bottom', 'left', 'right']
            params['direction'] = directions[direction_choice - 1]
    
    return params

def apply_attack(watermarked_img, attack_type, params):
    """Áp dụng tấn công với tham số đã cho"""
    attacked_img = None
    param_str = ""
    
    if attack_type == "Scale":
        attacked_img = scale_attack(watermarked_img, params['scale'])
        param_str = f"_scale{params['scale']}"
    
    elif attack_type == "Salt & Pepper":
        attacked_img = salt_pepper_attack(watermarked_img, params['density'])
        param_str = f"_density{params['density']}"
    
    elif attack_type == "Rotation":
        attacked_img = rotation_attack(watermarked_img, params['angle'])
        param_str = f"_angle{params['angle']}"
    
    elif attack_type == "Gaussian Noise":
        attacked_img = gaussian_noise_attack(watermarked_img, params['mean'], params['std'])
        param_str = f"_mean{params['mean']}_std{params['std']}"
    
    elif attack_type == "Blur":
        attacked_img = blur_attack(watermarked_img, params['const'])
        param_str = f"_const{params['const']}"
    
    elif attack_type == "Median":
        attacked_img = median_filter_attack(watermarked_img, params['kernel_size'])
        param_str = f"_kernel{params['kernel_size']}"
    
    elif attack_type == "JPEG":
        attacked_img = compress_jpeg_attack(watermarked_img, params['quality'])
        param_str = f"_qf{params['quality']}"
    
    elif attack_type == "Histogram":
        attacked_img = histogram_attack(watermarked_img)
        param_str = "_hist"
    
    elif attack_type == "Lowpass Filter":
        attacked_img = lowpass_filter_attack(watermarked_img, params['sigma'])
        param_str = f"_sigma{params['sigma']}"
    
    elif attack_type == "JPEG2000":
        attacked_img = jp2_attack(watermarked_img, params['ratio'])
        param_str = f"_cr{params['ratio']}to1"
    
    elif attack_type == "Sharpen":
        attacked_img = sharpen_attack(watermarked_img, params['const'])
        param_str = f"_const{params['const']}"
    
    elif attack_type == "Crop":
        attacked_img = crop_attack(watermarked_img, params['crop_percent'], 
                                 params.get('direction'), params.get('corner'))
        if 'corner' in params:
            param_str = f"_crop{params['crop_percent']}_{params['corner']}"
        else:
            param_str = f"_crop{params['crop_percent']}_{params['direction']}"
    
    return attacked_img, param_str

def process_single_attack(input_folder, watermark_path, image_name, attack_type):
    """Xử lý tấn công một ảnh"""
    base_dir = "attacks_su_2020"
    attack_folder = os.path.join(base_dir, attack_type.lower().replace(' ', '_'))
    os.makedirs(attack_folder, exist_ok=True)

    img_path = os.path.join(input_folder, image_name)
    host_image = cv2.imread(img_path)
    wm_image = cv2.imread(watermark_path)
    
    if host_image is None or wm_image is None:
        print(f"Lỗi: Không thể đọc ảnh {image_name} hoặc watermark")
        return

    print(f"\nĐang xử lý {image_name} với tấn công {attack_type}...")
    start_time = time.time()
    
    # Nhúng watermark
    watermarked_img = embed(host_image, wm_image, image_name)
    if watermarked_img is None:
        print("Lỗi: Không thể nhúng watermark.")
        return

    # Lấy tham số tấn công
    params = get_attack_params(attack_type)
    
    # Áp dụng tấn công
    attacked_img, param_str = apply_attack(watermarked_img, attack_type, params)
    
    if attacked_img is None:
        print("Lỗi: Không thể áp dụng tấn công.")
        return

    # Lưu ảnh bị tấn công
    attack_name = attack_type.lower().replace(' ', '_').replace('&', 'and')
    attacked_folder = os.path.join(attack_folder, f"{attack_name}_images")
    extracted_folder = os.path.join(attack_folder, "extracted_watermarks")
    os.makedirs(attacked_folder, exist_ok=True)
    os.makedirs(extracted_folder, exist_ok=True)

    base_name = os.path.splitext(image_name)[0]
    attacked_path = os.path.join(attacked_folder, f"{attack_name}_{base_name}{param_str}.bmp")
    cv2.imwrite(attacked_path, attacked_img)

    # Trích xuất watermark - SỬ DỤNG TÊN ẢNH GỐC ĐỂ TÌM FLAG
    extracted_wm_orig = extract(watermarked_img, image_name)
    extracted_wm_attack = extract(attacked_img, image_name)  # Sử dụng tên ảnh gốc

    # Lưu watermark đã trích xuất
    orig_wm_path = os.path.join(extracted_folder, f"original_{base_name}.png")
    attack_wm_path = os.path.join(extracted_folder, f"extracted_{base_name}{param_str}.png")
    cv2.imwrite(orig_wm_path, extracted_wm_orig)
    cv2.imwrite(attack_wm_path, extracted_wm_attack)

    # Tính toán metrics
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

    print("\nKết quả gốc:")
    print("---------------------------")
    print(f"PSNR: {psnr_orig:.2f}")
    print(f"SSIM: {ssim_orig:.4f}")
    print(f"NC: {nc_orig:.4f}")

    print(f"\nKết quả sau tấn công {attack_type}:")
    print("---------------------------")
    print(f"PSNR: {psnr_val:.2f}")
    print(f"SSIM: {ssim_val:.4f}")
    print(f"NC: {nc_val:.4f}")
    print(f"Độ suy giảm NC: {nc_orig - nc_val:.4f}")

    total_time = time.time() - start_time
    print(f"\nTổng thời gian xử lý: {total_time:.4f} giây")

def process_batch_attack(input_folder, watermark_path, attack_type):
    """Xử lý tấn công hàng loạt cho tất cả ảnh"""
    base_dir = "su_2019_attacks"
    attack_folder = os.path.join(base_dir, attack_type.lower().replace(' ', '_'))
    os.makedirs(attack_folder, exist_ok=True)
    
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.bmp')]
    if not image_files:
        print("Không tìm thấy file ảnh .bmp trong thư mục Image512")
        return
    
    wm_image = cv2.imread(watermark_path)
    if wm_image is None:
        print(f"Lỗi: Không thể đọc watermark từ {watermark_path}")
        return
    
    # Lấy tham số tấn công một lần cho tất cả ảnh
    print(f"\nNhập tham số cho tấn công {attack_type} (sẽ áp dụng cho tất cả ảnh):")
    params = get_attack_params(attack_type)
    
    results = []
    total_start_time = time.time()
    
    print(f"\nBắt đầu tấn công hàng loạt: {attack_type}")
    print(f"Tổng số ảnh: {len(image_files)}")
    print("-" * 60)
    
    for i, image_name in enumerate(image_files, 1):
        print(f"Đang xử lý {i}/{len(image_files)}: {image_name}")
        
        img_path = os.path.join(input_folder, image_name)
        host_image = cv2.imread(img_path)
        if host_image is None:
            print(f"  Lỗi: Không thể đọc ảnh {image_name}")
            continue
        
        start_time = time.time()
        
        # Nhúng watermark
        watermarked_img = embed(host_image, wm_image, image_name)
        if watermarked_img is None:
            print(f"  Lỗi: Không thể nhúng watermark vào {image_name}")
            continue
        
        # Áp dụng tấn công
        try:
            attacked_img, param_str = apply_attack(watermarked_img, attack_type, params)
            
            if attacked_img is None:
                print(f"  Lỗi: Không thể áp dụng tấn công cho {image_name}")
                continue
            
            # Trích xuất watermark - SỬ DỤNG TÊN ẢNH GỐC ĐỂ TÌM FLAG
            extracted_wm = extract(attacked_img, image_name)  # Sử dụng tên ảnh gốc
            
            # Tính toán metrics
            psnr_v, ssim_v, nc_v = calculate_metrics(
                cv2.cvtColor(host_image, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(watermarked_img, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(wm_image, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(extracted_wm, cv2.COLOR_BGR2GRAY)
            )
            
            # Lưu ảnh bị tấn công
            attack_name = attack_type.lower().replace(' ', '_').replace('&', 'and')
            attacked_folder = os.path.join(attack_folder, f"{attack_name}_images")
            extracted_folder = os.path.join(attack_folder, "extracted_watermarks")
            os.makedirs(attacked_folder, exist_ok=True)
            os.makedirs(extracted_folder, exist_ok=True)
            
            attacked_filename = f"attacked_{os.path.splitext(image_name)[0]}{param_str}.bmp"
            cv2.imwrite(os.path.join(attacked_folder, attacked_filename), attacked_img)
            
            # Lưu watermark được trích xuất
            extracted_filename = f"extracted_{os.path.splitext(image_name)[0]}{param_str}.png"
            cv2.imwrite(os.path.join(extracted_folder, extracted_filename), extracted_wm)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            result = {
                'image_name': image_name,
                'psnr': psnr_v,
                'ssim': ssim_v,
                'nc': nc_v,
                'processing_time': processing_time
            }
            results.append(result)
            
            print(f"  Hoàn thành - PSNR: {psnr_v:.2f} dB, SSIM: {ssim_v:.4f}, NC: {nc_v:.4f}, Thời gian: {processing_time:.2f}s")
            
        except Exception as e:
            print(f"  Lỗi trong quá trình xử lý {image_name}: {str(e)}")
    
    total_end_time = time.time()
    total_time = total_end_time - total_start_time
    
    # In kết quả tổng hợp
    print("\n" + "=" * 60)
    print("KẾT QUẢ TỔNG HỢP")
    print("=" * 60)
    print(f"Tổng thời gian xử lý: {total_time:.2f}s")
    print(f"Số ảnh xử lý thành công: {len(results)}/{len(image_files)}")
    
    if results:
        avg_psnr = np.mean([r['psnr'] for r in results])
        avg_ssim = np.mean([r['ssim'] for r in results])
        avg_nc = np.mean([r['nc'] for r in results])
        avg_time = np.mean([r['processing_time'] for r in results])
        
        print(f"PSNR trung bình: {avg_psnr:.2f} dB")
        print(f"SSIM trung bình: {avg_ssim:.4f}")
        print(f"NC trung bình: {avg_nc:.4f}")
        print(f"Thời gian trung bình/ảnh: {avg_time:.2f}s")
        
        # Lưu kết quả vào file
        result_file = os.path.join(attack_folder, f"results_{attack_type.lower().replace(' ', '_')}.txt")
        with open(result_file, 'w', encoding='utf-8') as f:
            f.write(f"KẾT QUẢ TẤN CÔNG: {attack_type}\n")
            f.write("=" * 50 + "\n")
            f.write(f"Tổng thời gian: {total_time:.2f}s\n")
            f.write(f"Số ảnh xử lý: {len(results)}/{len(image_files)}\n")
            f.write(f"PSNR trung bình: {avg_psnr:.2f} dB\n")
            f.write(f"SSIM trung bình: {avg_ssim:.4f}\n")
            f.write(f"NC trung bình: {avg_nc:.4f}\n\n")
            
            f.write("Chi tiết từng ảnh:\n")
            f.write("-" * 50 + "\n")
            for result in results:
                f.write(f"{result['image_name']}: PSNR={result['psnr']:.2f}, SSIM={result['ssim']:.4f}, NC={result['nc']:.4f}\n")
        
        print(f"\nKết quả chi tiết đã lưu vào: {result_file}")

def main():
    """Hàm chính với menu cải tiến"""
    input_folder = "Image512"
    watermark_path = os.path.join(input_folder, "w0_binary.png")
    
    # Kiểm tra watermark tồn tại
    if not os.path.exists(watermark_path):
        print(f"Lỗi: Không tìm thấy file watermark tại {watermark_path}")
        print("Vui lòng kiểm tra lại đường dẫn watermark!")
        input("Nhấn Enter để thoát...")
        return
    
    images = [f for f in os.listdir(input_folder) if f.lower().endswith('.bmp')]
    if not images:
        print("Không tìm thấy file ảnh .bmp trong thư mục Image512")
        input("Nhấn Enter để thoát...")
        return
    
    attacks = [
        "Scale",
        "Salt & Pepper", 
        "Gaussian Noise",
        "Blur",
        "JPEG",
        "Rotation",
        "Median",
        "Histogram",
        "Lowpass Filter",
        "JPEG2000",
        "Sharpen",
        "Crop"
    ]
    
    while True:
        clear_screen()
        print("\n" + "=" * 70)
        print("HỆ THỐNG TẤN CÔNG WATERMARK SU 2020")
        print("=" * 70)
        print(f"Thư mục ảnh: {input_folder}")
        print(f"Watermark: {os.path.basename(watermark_path)}")
        print(f"Số ảnh có sẵn: {len(images)}")
        print("-" * 70)
        
        print("Chọn chế độ tấn công:")
        print("1. Tấn công một ảnh")
        print("2. Tấn công hàng loạt (tất cả ảnh)")
        print("0. Thoát")
        
        try:
            mode_choice = int(input("\nChọn chế độ (0-2): "))
            
            if mode_choice == 0:
                print("\nTạm biệt!")
                break
            elif mode_choice == 1:
                # Chế độ tấn công một ảnh
                print(f"\nCác ảnh có sẵn trong {input_folder}:")
                for i, img in enumerate(images, 1):
                    print(f"{i:2d}. {img}")
                print(" 0. Quay lại")
                
                img_choice = int(input(f"\nChọn ảnh (0-{len(images)}): "))
                if img_choice == 0:
                    continue
                if not 1 <= img_choice <= len(images):
                    print("Lựa chọn ảnh không hợp lệ!")
                    input("Nhấn Enter để tiếp tục...")
                    continue
                
                print(f"\nCác loại tấn công có sẵn:")
                for i, attack in enumerate(attacks, 1):
                    print(f"{i:2d}. {attack}")
                print(" 0. Quay lại")
                
                attack_choice = int(input(f"\nChọn tấn công (0-{len(attacks)}): "))
                if attack_choice == 0:
                    continue
                if not 1 <= attack_choice <= len(attacks):
                    print("Lựa chọn tấn công không hợp lệ!")
                    input("Nhấn Enter để tiếp tục...")
                    continue
                
                selected_image = images[img_choice - 1]
                selected_attack = attacks[attack_choice - 1]
                
                print(f"\nBạn đã chọn:")
                print(f"Ảnh: {selected_image}")
                print(f"Tấn công: {selected_attack}")
                
                confirm = input("\nXác nhận thực hiện? (y/n): ").lower()
                if confirm == 'y':
                    process_single_attack(input_folder, watermark_path, selected_image, selected_attack)
                else:
                    print("Đã hủy tấn công.")
                
                input("\nNhấn Enter để tiếp tục...")
                
            elif mode_choice == 2:
                # Chế độ tấn công hàng loạt
                print(f"\nCác loại tấn công có sẵn:")
                for i, attack in enumerate(attacks, 1):
                    print(f"{i:2d}. {attack}")
                print(" 0. Quay lại")
                
                attack_choice = int(input(f"\nChọn tấn công (0-{len(attacks)}): "))
                if attack_choice == 0:
                    continue
                if not 1 <= attack_choice <= len(attacks):
                    print("Lựa chọn tấn công không hợp lệ!")
                    input("Nhấn Enter để tiếp tục...")
                    continue
                
                selected_attack = attacks[attack_choice - 1]
                
                print(f"\nBạn đã chọn tấn công: {selected_attack}")
                print(f"Sẽ áp dụng cho {len(images)} ảnh")
                
                confirm = input("\nXác nhận thực hiện tấn công hàng loạt? (y/n): ").lower()
                if confirm == 'y':
                    process_batch_attack(input_folder, watermark_path, selected_attack)
                else:
                    print("Đã hủy tấn công hàng loạt.")
                
                input("\nNhấn Enter để tiếp tục...")
                
            else:
                print("Lựa chọn không hợp lệ!")
                input("Nhấn Enter để tiếp tục...")
                
        except ValueError:
            print("Vui lòng nhập số!")
            input("Nhấn Enter để tiếp tục...")
        except KeyboardInterrupt:
            print("\n\nTạm biệt!")
            break
        except Exception as e:
            print(f"Lỗi không mong muốn: {str(e)}")
            input("Nhấn Enter để tiếp tục...")

if __name__ == "__main__":
    main()