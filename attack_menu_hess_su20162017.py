# Code chuẩn chạy hess2016 và 2017
import cv2
import numpy as np
import os
import time
from msvcrt import getch
from hess_su_2016_new import embed, extract, calculate_metrics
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

# def gaussian_noise_attack(image, mean, std):
#     """Tấn công nhiễu Gaussian"""
#     noise = np.random.normal(mean, std, image.shape).astype(np.uint8)
#     noisy_img = cv2.add(image, noise)
#     return noisy_img

# # code đang lấy kết quả thí nghiệm
# def gaussian_noise_attack(image, mean, std):
#     # Chuẩn hóa về [0,1]
#     img_float = image.astype(np.float32) / 255.0
#     noise = np.random.normal(mean, std, image.shape).astype(np.float32)
#     noisy_img = np.clip(img_float + noise, 0.0, 1.0)
#     return (noisy_img * 255).astype(np.uint8)

def gaussian_noise_attack(image, mean, variance):
    """
    # Thêm nhiễu Gaussian vào ảnh.
    #
    # Parameters:
    # - image: Ảnh đầu vào (numpy array).
    # - variance: Phương sai của nhiễu (giá trị càng lớn thì nhiễu càng nhiều).
    #
    # Returns:
    # - Ảnh đã bị nhiễu Gaussian.
    # """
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
    """Tấn công làm mờ"""
    return cv2.GaussianBlur(image, (0, 0), const)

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
    """Tấn công nén JPEG"""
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

# def jp2_attack(image, compression_ratio):
#     """Tấn công nén JPEG2000"""
#     compression_x1000 = int(compression_ratio * 1000)
#     params = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), compression_x1000]
#     result, encimg = cv2.imencode('.jp2', image, params)
#
#     if len(image.shape) == 3:
#         attacked_img = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
#     else:
#         attacked_img = cv2.imdecode(encimg, cv2.IMREAD_GRAYSCALE)
#
#     return attacked_img

# def jp2_attack(image, compression_ratio):
#     """
#     Tấn công JPEG2000 với compression_ratio ∈ [1, 100]
#     - compression_ratio = 10 → compression_x1000 = 100
#     - compression_ratio = 80 → compression_x1000 = 800
#     """
#     compression_ratio = max(1, min(compression_ratio, 100))  # Giới hạn [1, 100]
#     compression_x1000 = int(compression_ratio * 10)  # chuyển về [10, 1000]
#
#     params = [int(cv2.IMWRITE_JPEG2000_COMPRESSION_X1000), compression_x1000]
#     result, encimg = cv2.imencode('.jp2', image, params)
#
#     if not result:
#         raise ValueError("Không thể mã hóa ảnh JPEG2000")
#
#     if len(image.shape) == 3:
#         attacked_img = cv2.imdecode(encimg, cv2.IMREAD_COLOR)
#     else:
#         attacked_img = cv2.imdecode(encimg, cv2.IMREAD_GRAYSCALE)
#
#     return attacked_img


# Ensure compression_ratio is at least 1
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

def brightness_attack(image, factor):
    """Tấn công thay đổi độ sáng"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:,:,2] = np.clip(hsv[:,:,2] * factor, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def contrast_attack(image, factor):
    """Tấn công thay đổi độ tương phản"""
    return cv2.convertScaleAbs(image, alpha=factor, beta=0)

def process_batch_attack(input_folder, watermark_path, attack_type, attack_params):
    """Xử lý tấn công hàng loạt cho tất cả ảnh"""
    base_dir = "hess_su2017_attacks"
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
            if attack_type == "Scale":
                attacked_img = scale_attack(watermarked_img, attack_params['scale'])
                param_str = f"_scale{attack_params['scale']}"
            
            elif attack_type == "Salt & Pepper":
                attacked_img = salt_pepper_attack(watermarked_img, attack_params['density'])
                param_str = f"_density{attack_params['density']}"
            
            elif attack_type == "Rotation":
                attacked_img = rotation_attack(watermarked_img, attack_params['angle'])
                param_str = f"_angle{attack_params['angle']}"
            
            elif attack_type == "Gaussian Noise":
                attacked_img = gaussian_noise_attack(watermarked_img, attack_params['mean'], attack_params['std'])
                param_str = f"_mean{attack_params['mean']}_std{attack_params['std']}"
            
            elif attack_type == "Blur":
                attacked_img = blur_attack(watermarked_img, attack_params['const'])
                param_str = f"_const{attack_params['const']}"
            
            elif attack_type == "Median_filter":
                attacked_img = median_filter_attack(watermarked_img, attack_params['kernel_size'])
                param_str = f"_kernel{attack_params['kernel_size']}"
            
            elif attack_type == "Histogram":
                attacked_img = histogram_attack(watermarked_img)
                param_str = "_histogram"
            
            elif attack_type == "JPEG Compression":
                attacked_img = compress_jpeg_attack(watermarked_img, attack_params['quality'])
                param_str = f"_quality{attack_params['quality']}"
            
            elif attack_type == "JPEG2000":
                attacked_img = jp2_attack(watermarked_img, attack_params['ratio'])
                param_str = f"_ratio{attack_params['ratio']}"
            
            elif attack_type == "Sharpen":
                attacked_img = sharpen_attack(watermarked_img, attack_params['const'])
                param_str = f"_const{attack_params['const']}"
            
            elif attack_type == "Crop":
                attacked_img = crop_attack(watermarked_img, attack_params['crop_percent'], 
                                        attack_params.get('direction'), attack_params.get('corner'))
                param_str = f"_crop{attack_params['crop_percent']}_{attack_params.get('direction', '')}"
            
            elif attack_type == "Brightness":
                attacked_img = brightness_attack(watermarked_img, attack_params['factor'])
                param_str = f"_factor{attack_params['factor']}"
            
            elif attack_type == "Contrast":
                attacked_img = contrast_attack(watermarked_img, attack_params['factor'])
                param_str = f"_factor{attack_params['factor']}"
            
            else:
                print(f"  Lỗi: Loại tấn công không được hỗ trợ: {attack_type}")
                continue
            
            # Trích xuất watermark
            extracted_wm = extract(attacked_img, f"{os.path.splitext(image_name)[0]}{param_str}.bmp")
            
            # Tính toán metrics
            psnr_v, ssim_v, nc_v = calculate_metrics(
                cv2.cvtColor(host_image, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(watermarked_img, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(wm_image, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(extracted_wm, cv2.COLOR_BGR2GRAY)
            )
            
            # Lưu ảnh bị tấn công
            attacked_filename = f"attacked_{os.path.splitext(image_name)[0]}{param_str}.bmp"
            cv2.imwrite(os.path.join(attack_folder, attacked_filename), attacked_img)
            
            # Lưu watermark được trích xuất
            extracted_filename = f"extracted_{os.path.splitext(image_name)[0]}{param_str}.png"
            cv2.imwrite(os.path.join(attack_folder, extracted_filename), extracted_wm)
            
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
    
    elif attack_type == "Median_filter":
        params['kernel_size'] = int(input("Nhập kích thước kernel: "))
    
    elif attack_type == "JPEG Compression":
        params['quality'] = int(input("Nhập chất lượng JPEG (0-100): "))
    
    elif attack_type == "JPEG2000":
        params['ratio'] = float(input("Nhập tỷ lệ nén (ví dụ: 10): "))
    
    elif attack_type == "Sharpen":
        params['const'] = float(input("Nhập hằng số sharpen: "))
    
    elif attack_type == "Crop":
        params['crop_percent'] = float(input("Nhập phần trăm cắt (0-100): "))
        crop_type = input("Chọn loại cắt (1: direction, 2: corner): ")
        if crop_type == "1":
            params['direction'] = input("Nhập hướng (left/right/top/bottom): ")
        else:
            params['corner'] = input("Nhập góc (top-left/top-right/bottom-left/bottom-right): ")
    
    elif attack_type == "Brightness":
        params['factor'] = float(input("Nhập hệ số độ sáng: "))
    
    elif attack_type == "Contrast":
        params['factor'] = float(input("Nhập hệ số độ tương phản: "))
    
    return params

def main():
    """Hàm chính"""
    input_folder = "Image512"
    watermark_path = os.path.join(input_folder, "w_binary.png")
    
    if not os.path.exists(watermark_path):
        print(f"Lỗi: Không tìm thấy file watermark tại {watermark_path}")
        return
    
    attack_types = [
        "Scale", "Salt & Pepper", "Rotation", "Gaussian Noise",
        "Blur", "Median_filter", "Histogram", "JPEG Compression",
        "JPEG2000", "Sharpen", "Crop", "Brightness", "Contrast"
    ]
    
    while True:
        clear_screen()
        print("=" * 70)
        print("CHƯƠNG TRÌNH TẤN CÔNG WATERMARK HESSENBERG - MENU")
        print("=" * 70)
        print("\nCác loại tấn công có sẵn:")
        for i, attack in enumerate(attack_types, 1):
            print(f"{i:2d}. {attack}")
        print(" 0. Thoát")
        
        try:
            choice = int(input("\nChọn loại tấn công (0-13): "))
            
            if choice == 0:
                print("Tạm biệt!")
                break
            elif 1 <= choice <= len(attack_types):
                selected_attack = attack_types[choice - 1]
                
                print(f"\nBạn đã chọn: {selected_attack}")
                print("Chọn chế độ:")
                print("1. Tấn công một ảnh")
                print("2. Tấn công hàng loạt (tất cả ảnh)")
                
                mode_choice = input("Chọn chế độ (1-2): ")
                
                if mode_choice == "1":
                    # Chế độ tấn công một ảnh
                    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.bmp')]
                    if not image_files:
                        print("Không tìm thấy file ảnh .bmp trong thư mục Image512")
                        input("Nhấn Enter để tiếp tục...")
                        continue
                    
                    print(f"\nCác ảnh có sẵn trong {input_folder}:")
                    for i, img_file in enumerate(image_files, 1):
                        print(f"{i}. {img_file}")
                    print("0. Quay lại")
                    
                    img_choice = int(input(f"\nChọn ảnh (0-{len(image_files)}): "))
                    
                    if img_choice == 0:
                        continue
                    elif 1 <= img_choice <= len(image_files):
                        selected_image = image_files[img_choice - 1]
                        attack_params = get_attack_params(selected_attack)
                        
                        # Xử lý tấn công một ảnh
                        base_dir = "hess_su2017_attacks"
                        attack_folder = os.path.join(base_dir, selected_attack.lower().replace(' ', '_'))
                        os.makedirs(attack_folder, exist_ok=True)
                        
                        img_path = os.path.join(input_folder, selected_image)
                        host_image = cv2.imread(img_path)
                        wm_image = cv2.imread(watermark_path)
                        
                        if host_image is None or wm_image is None:
                            print(f"Lỗi: Không thể đọc ảnh {selected_image} hoặc watermark")
                            input("Nhấn Enter để tiếp tục...")
                            continue
                        
                        print(f"\nĐang xử lý {selected_image} với tấn công {selected_attack}...")
                        start_time = time.time()
                        
                        watermarked_img = embed(host_image, wm_image, selected_image)
                        
                        # Áp dụng tấn công (tương tự như trong process_batch_attack)
                        # ... (code tương tự như trên)
                        
                        print("Hoàn thành!")
                        input("Nhấn Enter để tiếp tục...")
                    else:
                        print("Lựa chọn không hợp lệ!")
                        input("Nhấn Enter để tiếp tục...")
                
                elif mode_choice == "2":
                    # Chế độ tấn công hàng loạt
                    attack_params = get_attack_params(selected_attack)
                    process_batch_attack(input_folder, watermark_path, selected_attack, attack_params)
                    input("\nNhấn Enter để tiếp tục...")
                
                else:
                    print("Lựa chọn không hợp lệ!")
                    input("Nhấn Enter để tiếp tục...")
            else:
                print("Lựa chọn không hợp lệ!")
                input("Nhấn Enter để tiếp tục...")
                
        except ValueError:
            print("Vui lòng nhập số!")
            input("Nhấn Enter để tiếp tục...")
        except KeyboardInterrupt:
            print("\n\nTạm biệt!")
            break

if __name__ == "__main__":
    main() 