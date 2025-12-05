
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import random
from typing import Tuple, Optional
import warnings
import os
from pathlib import Path
import time

# Bỏ qua các cảnh báo không quan trọng
warnings.filterwarnings('ignore')

class SVDIWTWatermarking:
    """
    Thuật toán watermarking dựa trên SVD và IWT 2 mức.
    Phiên bản này được tối ưu để xử lý ảnh màu, nhúng và trích xuất trên kênh Blue (B).
    Nhúng watermark vào 50% khối được chọn ngẫu nhiên.
    """
    
    def __init__(self, block_size: int = 8, quantization_step: float = 20.0):
        """
        Khởi tạo thuật toán
        
        Args:
            block_size: Kích thước khối (mặc định 8x8)
            quantization_step: Bước lượng tử hóa
        """
        self.block_size = block_size
        self.quantization_step = quantization_step
        
    def optimize_quantization_step(self, host_image: np.ndarray, watermark: np.ndarray, 
                                     test_steps: list = None) -> float:
        """
        Tối ưu hóa bước lượng tử để cân bằng PSNR và NC.
        Hoạt động trên kênh Blue của ảnh.
        """
        if test_steps is None:
            test_steps = [10, 15, 20, 25, 30, 35, 40]
            
        best_step = self.quantization_step
        best_score = 0
        
        for step in test_steps:
            self.quantization_step = step
            
            # Thực hiện nhúng và trích xuất thử
            watermarked_image, embedding_info = self.embed_watermark(host_image, watermark)
            extracted_watermark = self.extract_watermark(watermarked_image, embedding_info)
            
            # Tính toán các chỉ số
            metrics = self.calculate_metrics(host_image, watermarked_image, watermark, extracted_watermark)
            
            # Điểm số kết hợp để đánh giá (trọng số có thể điều chỉnh)
            score = metrics['PSNR'] * 0.4 + metrics['NC'] * 100 * 0.6
            
            if score > best_score:
                best_score = score
                best_step = step
                
        self.quantization_step = best_step
        return best_step
    
    def integer_wavelet_transform(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Thực hiện Integer Wavelet Transform (IWT) 1 mức"""
        if len(signal.shape) == 1:
            # Xử lý tín hiệu 1D (không dùng trong mã này nhưng để lại cho đầy đủ)
            return self._iwt_1d(signal)
        else:
            # Xử lý ảnh 2D
            return self._iwt_2d(signal)
    
    def _iwt_1d(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """IWT 1D - Sử dụng Haar wavelet với phép biến đổi nâng."""
        n = len(signal)
        if n % 2 != 0:
            signal = np.append(signal, signal[-1]) # Đệm nếu chiều dài lẻ
        
        even = signal[::2].astype(np.float64)
        odd = signal[1::2].astype(np.float64)
        
        high_freq = odd - even
        low_freq = even + np.floor(high_freq / 2) # Sử dụng floor để đảm bảo là số nguyên
        
        return low_freq, high_freq
    
    def _iwt_2d(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """IWT 2D - Áp dụng IWT 1D theo hàng và cột."""
        rows, cols = image.shape
        
        # Biến đổi theo hàng
        LL_rows = np.zeros((rows, cols // 2))
        LH_rows = np.zeros((rows, cols // 2))
        for i in range(rows):
            LL_rows[i, :], LH_rows[i, :] = self._iwt_1d(image[i, :])
        
        # Biến đổi theo cột
        LL = np.zeros((rows // 2, cols // 2))
        HL = np.zeros((rows // 2, cols // 2))
        for j in range(cols // 2):
            LL[:, j], HL[:, j] = self._iwt_1d(LL_rows[:, j])
            
        LH = np.zeros((rows // 2, cols // 2))
        HH = np.zeros((rows // 2, cols // 2))
        for j in range(cols // 2):
            LH[:, j], HH[:, j] = self._iwt_1d(LH_rows[:, j])
            
        return LL, LH, HL, HH
        
    def inverse_integer_wavelet_transform(self, LL: np.ndarray, LH: np.ndarray, HL: np.ndarray, HH: np.ndarray) -> np.ndarray:
        """IWT ngược 1 mức để khôi phục ảnh."""
        rows_half, cols_half = LL.shape
        full_rows, full_cols = rows_half * 2, cols_half * 2

        # Khôi phục theo cột
        LL_rows = np.zeros((full_rows, cols_half))
        LH_rows = np.zeros((full_rows, cols_half))
        for j in range(cols_half):
            LL_rows[:, j] = self._iiwt_1d(LL[:, j], HL[:, j])
            LH_rows[:, j] = self._iiwt_1d(LH[:, j], HH[:, j])

        # Khôi phục theo hàng
        reconstructed = np.zeros((full_rows, full_cols))
        for i in range(full_rows):
            reconstructed[i, :] = self._iiwt_1d(LL_rows[i, :], LH_rows[i, :])
            
        return reconstructed
    
    def _iiwt_1d(self, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        """IWT ngược 1D."""
        even = low - np.floor(high / 2)
        odd = high + even
        
        signal = np.zeros(len(low) * 2, dtype=np.float64)
        signal[::2] = even
        signal[1::2] = odd
        
        return signal

    def integer_wavelet_transform_2level(self, signal: np.ndarray):
        """Thực hiện IWT 2 mức."""
        LL1, LH1, HL1, HH1 = self.integer_wavelet_transform(signal)
        LL2, LH2, HL2, HH2 = self.integer_wavelet_transform(LL1)
        return LL2, LH2, HL2, HH2, LH1, HL1, HH1

    def inverse_integer_wavelet_transform_2level(self, LL2, LH2, HL2, HH2, LH1, HL1, HH1):
        """Thực hiện IWT ngược 2 mức."""
        LL1_reconstructed = self.inverse_integer_wavelet_transform(LL2, LH2, HL2, HH2)
        original_signal = self.inverse_integer_wavelet_transform(LL1_reconstructed, LH1, HL1, HH1)
        return original_signal

    def embed_watermark(self, host_image: np.ndarray, watermark: np.ndarray, key: int = 42) -> Tuple[np.ndarray, dict]:
        """
        Nhúng watermark vào KÊNH BLUE của ảnh chủ màu.
        Chỉ nhúng vào 50% khối được chọn ngẫu nhiên.
        """
        # Tách kênh màu và chọn kênh Blue (B) để nhúng
        is_color = len(host_image.shape) == 3
        if is_color:
            b_channel, g_channel, r_channel = cv2.split(host_image)
            host_to_embed = b_channel
        else:
            host_to_embed = host_image

        adaptive_step = self.adaptive_quantization_step(host_to_embed)
        self.quantization_step = adaptive_step
        
        rows, cols = host_to_embed.shape
        pad_rows = (self.block_size - rows % self.block_size) % self.block_size
        pad_cols = (self.block_size - cols % self.block_size) % self.block_size
        
        if pad_rows > 0 or pad_cols > 0:
            host_padded = np.pad(host_to_embed, ((0, pad_rows), (0, pad_cols)), mode='reflect')
        else:
            host_padded = host_to_embed.copy()

        rows_padded, cols_padded = host_padded.shape
        block_rows = rows_padded // self.block_size
        block_cols = cols_padded // self.block_size
        
        # Tạo danh sách tất cả các khối
        total_blocks = block_rows * block_cols
        all_blocks = [(i, j) for i in range(block_rows) for j in range(block_cols)]
        
        # Chọn 50% khối để nhúng watermark
        np.random.seed(key)
        selected_blocks = np.random.choice(len(all_blocks), size=len(all_blocks)//2, replace=False)
        selected_block_indices = [all_blocks[idx] for idx in selected_blocks]
        
        watermarked_channel = host_padded.copy().astype(np.float64)
        
        watermark_idx = 0
        embedded_bits = 0
        
        for i, j in selected_block_indices:
            if watermark_idx >= len(watermark):
                watermark_idx = 0  # Lặp lại watermark nếu cần
            
            block = host_padded[i*self.block_size:(i+1)*self.block_size, 
                                  j*self.block_size:(j+1)*self.block_size].astype(np.float64)
            
            LL2, LH2, HL2, HH2, LH1, HL1, HH1 = self.integer_wavelet_transform_2level(block)
            U, S, Vt = np.linalg.svd(LL2, full_matrices=False)
            
            s1 = S[0]
            w_bit = watermark[watermark_idx]
            s1_modified = self._quantize_singular_value(s1, w_bit)
            S[0] = s1_modified
            
            LL2_modified = U @ np.diag(S) @ Vt
            
            block_modified = self.inverse_integer_wavelet_transform_2level(
                LL2_modified, LH2, HL2, HH2, LH1, HL1, HH1
            )
            
            watermarked_channel[i*self.block_size:(i+1)*self.block_size, 
                                 j*self.block_size:(j+1)*self.block_size] = block_modified
            
            watermark_idx += 1
            embedded_bits += 1
        
        if pad_rows > 0 or pad_cols > 0:
            watermarked_channel = watermarked_channel[:rows, :cols]
        
        watermarked_channel = np.clip(watermarked_channel, 0, 255)
        
        # Ghép kênh Blue đã thủy vân với các kênh còn lại
        if is_color:
            watermarked_image = cv2.merge([watermarked_channel.astype(np.uint8), g_channel, r_channel])
        else:
            watermarked_image = watermarked_channel.astype(np.uint8)

        embedding_info = {
            'key': key,
            'block_size': self.block_size,
            'quantization_step': self.quantization_step,
            'watermark_size': len(watermark),
            'embedded_bits': embedded_bits,
            'adaptive_step': adaptive_step,
            'original_shape': host_image.shape,
            'selected_blocks': selected_block_indices,
            'total_blocks': total_blocks
        }
        
        return watermarked_image, embedding_info
    
    def extract_watermark(self, watermarked_image: np.ndarray, embedding_info: dict) -> np.ndarray:
        """
        Trích xuất watermark từ KÊNH BLUE của ảnh.
        Chỉ trích xuất từ các khối đã được nhúng watermark.
        """
        block_size = embedding_info['block_size']
        quantization_step = embedding_info['quantization_step']
        selected_blocks = embedding_info['selected_blocks']
        watermark_size = embedding_info['watermark_size']
        
        # Tách kênh màu và chỉ lấy kênh Blue để trích xuất
        is_color = len(watermarked_image.shape) == 3
        if is_color:
            channel_to_extract, _, _ = cv2.split(watermarked_image)
        else:
            channel_to_extract = watermarked_image

        extracted_bits = []
        
        for i, j in selected_blocks:
            if len(extracted_bits) >= watermark_size:
                break
                
            block = channel_to_extract[i*block_size:(i+1)*block_size, 
                                        j*block_size:(j+1)*block_size]
            
            LL2, _, _, _, _, _, _ = self.integer_wavelet_transform_2level(block)
            U, S, Vt = np.linalg.svd(LL2, full_matrices=False)
            
            s1 = S[0]
            
            w_bit = self._extract_watermark_bit(s1, quantization_step)
            extracted_bits.append(w_bit)
        
        return np.array(extracted_bits)
    
    def _quantize_singular_value(self, s1: float, w_bit: int) -> float:
        """Lượng tử hóa giá trị suy biến dựa trên bit thủy vân."""
        delta = self.quantization_step
        q = np.floor(s1 / delta)
        if w_bit == 0:
            s1_modified = q * delta + (delta * 0.25)
        else: # w_bit == 1
            s1_modified = q * delta + (delta * 0.75)
        return s1_modified
    
    def _extract_watermark_bit(self, s1: float, quantization_step: float) -> int:
        """Trích xuất bit thủy vân từ giá trị suy biến."""
        delta = quantization_step
        D_prime = s1 % delta
        
        if D_prime > delta / 2:
            return 1
        else:
            return 0
    
    def calculate_metrics(self, original_image: np.ndarray, 
                          watermarked_image: np.ndarray,
                          original_watermark: np.ndarray,
                          extracted_watermark: np.ndarray) -> dict:
        """Tính các chỉ số đánh giá hiệu suất (cập nhật cho ảnh màu)."""
        
        try:
            is_color = len(original_image.shape) == 3
            
            # Đảm bảo kích thước ảnh khớp nhau
            if original_image.shape != watermarked_image.shape:
                # Resize watermarked_image để khớp với original_image
                watermarked_image = cv2.resize(watermarked_image, (original_image.shape[1], original_image.shape[0]))
            
            # PSNR tính trên ảnh xám để có giá trị nhất quán
            if is_color:
                original_gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
                watermarked_gray = cv2.cvtColor(watermarked_image, cv2.COLOR_BGR2GRAY)
                psnr_value = psnr(original_gray, watermarked_gray, data_range=255)
                # SSIM tính trên ảnh màu
                ssim_value = ssim(original_image, watermarked_image, channel_axis=-1, data_range=255)
            else:
                psnr_value = psnr(original_image, watermarked_image, data_range=255)
                ssim_value = ssim(original_image, watermarked_image, data_range=255)
                
            nc_value = self._calculate_nc(original_watermark, extracted_watermark)
            
            return {
                'PSNR': psnr_value,
                'SSIM': ssim_value,
                'NC': nc_value
            }
        except Exception as e:
            print(f"Lỗi trong calculate_metrics: {e}")
            # Trả về giá trị mặc định nếu có lỗi
            return {
                'PSNR': 0.0,
                'SSIM': 0.0,
                'NC': 0.0
            }
    
    def _calculate_nc(self, original: np.ndarray, extracted: np.ndarray) -> float:
        """Tính toán Hệ số Tương quan Chuẩn hóa (Normalized Correlation)."""
        min_len = min(len(original), len(extracted))
        original = original[:min_len]
        extracted = extracted[:min_len]
        
        numerator = np.sum(original * extracted)
        denominator = np.sqrt(np.sum(original**2) * np.sum(extracted**2))
        
        if denominator == 0:
            return 0.0
        
        return numerator / denominator
    
    def adaptive_quantization_step(self, host_channel: np.ndarray) -> float:
        """Tính bước lượng tử thích ứng dựa trên đặc tính của kênh ảnh."""
        mean_intensity = np.mean(host_channel)
        std_intensity = np.std(host_channel)
        
        # Các hệ số alpha và beta có thể được tinh chỉnh
        alpha = 0.1 
        beta = 0.5
        
        adaptive_step = alpha * (mean_intensity + beta * std_intensity)
        
        # Giới hạn giá trị của bước lượng tử trong một khoảng hợp lý
        adaptive_step = np.clip(adaptive_step, 10, 50) 
        return adaptive_step

def main():
    # --- CẤU HÌNH ---
    # Thay đổi các đường dẫn này cho phù hợp với máy của bạn
    INPUT_FOLDER = "Image512" 
    WATERMARK_PATH = os.path.join(INPUT_FOLDER, "w_binary.png")
    OUTPUT_FOLDER = "output_50percent_watermarked"
    EXTRACTED_FOLDER = "output_50percent_extracted"
    
    # Tạo các thư mục output nếu chúng chưa tồn tại
    for p in (OUTPUT_FOLDER, EXTRACTED_FOLDER):
        Path(p).mkdir(exist_ok=True)
    
    # Đọc ảnh thủy vân và chuyển thành chuỗi bit 0 và 1
    watermark_img = cv2.imread(WATERMARK_PATH, cv2.IMREAD_GRAYSCALE)
    if watermark_img is None:
        print(f"Lỗi: Không thể đọc ảnh thủy vân tại: {WATERMARK_PATH}")
        return
    
    watermark_bits = (watermark_img.flatten() > 127).astype(np.uint8)
    print(f"Đã đọc ảnh thủy vân. Kích thước: {len(watermark_bits)} bits")

    # Khởi tạo thuật toán
    algorithm = SVDIWTWatermarking(block_size=8, quantization_step=25.0)
    print(f"Nhúng watermark vào 50% khối được chọn ngẫu nhiên")
    
    # Biến để tính giá trị trung bình
    total_psnr = 0
    total_ssim = 0
    total_nc = 0
    total_embed_time = 0
    total_extract_time = 0
    image_count = 0
    
    # Duyệt qua tất cả các file ảnh trong thư mục input
    for fname in sorted(os.listdir(INPUT_FOLDER)):
        if not fname.lower().endswith((".bmp")):
            continue
            
        host_path = os.path.join(INPUT_FOLDER, fname)
        
        # Đọc ảnh chủ dưới dạng ảnh MÀU
        host_image = cv2.imread(host_path, cv2.IMREAD_COLOR) 
        
        if host_image is None:
            print(f"[CẢNH BÁO] Bỏ qua file không đọc được: {fname}")
            continue
        
        print(f"\n--- Đang xử lý: {fname} ---")
        print(f"Kích thước ảnh chủ: {host_image.shape}")
        
        # Nhúng thủy vân
        start_time = time.time()
        watermarked_image, embedding_info = algorithm.embed_watermark(host_image, watermark_bits)
        embed_time = time.time() - start_time
        
        # Trích xuất thủy vân
        start_time = time.time()
        extracted_watermark_bits = algorithm.extract_watermark(watermarked_image, embedding_info)
        extract_time = time.time() - start_time
        
        # Tính toán các chỉ số
        metrics = algorithm.calculate_metrics(host_image, watermarked_image, watermark_bits, extracted_watermark_bits)
        
        # Cộng dồn để tính trung bình
        total_psnr += metrics['PSNR']
        total_ssim += metrics['SSIM']
        total_nc += metrics['NC']
        total_embed_time += embed_time
        total_extract_time += extract_time
        image_count += 1
        
        # Lưu ảnh đã được nhúng thủy vân
        cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"watermarked_{fname}"), watermarked_image)
        
        # Lưu ảnh thủy vân đã trích xuất
        num_pixels_watermark = watermark_img.shape[0] * watermark_img.shape[1]
        if len(extracted_watermark_bits) >= num_pixels_watermark:
             extracted_img = (extracted_watermark_bits[:num_pixels_watermark].reshape(watermark_img.shape) * 255).astype(np.uint8)
             cv2.imwrite(os.path.join(EXTRACTED_FOLDER, f"extracted_{os.path.splitext(fname)[0]}.png"), extracted_img)

        print(f"Kết quả cho {fname}: PSNR={metrics['PSNR']:.2f} dB, SSIM={metrics['SSIM']:.4f}, NC={metrics['NC']:.4f}")
        print(f"Thời gian nhúng: {embed_time:.4f}s, Thời gian trích xuất: {extract_time:.4f}s")

    
    # In kết quả trung bình
    if image_count > 0:
        print("\n===================================")
        print("=== KẾT QUẢ TRUNG BÌNH ===")
        print(f"Tổng số ảnh đã xử lý: {image_count}")
        print(f"PSNR trung bình: {total_psnr/image_count:.2f} dB")
        print(f"SSIM trung bình: {total_ssim/image_count:.4f}")
        print(f"NC trung bình  : {total_nc/image_count:.4f}")
        print(f"Thời gian nhúng trung bình: {total_embed_time/image_count:.4f}s")
        print(f"Thời gian trích xuất trung bình: {total_extract_time/image_count:.4f}s")
        print("===================================")
    
    print(f"\n✅ Hoàn thành! Kết quả đã được lưu trong các thư mục:")
    print(f"   - Ảnh đã thủy vân: {OUTPUT_FOLDER}/")
    print(f"   - Thủy vân trích xuất: {EXTRACTED_FOLDER}/")

if __name__ == "__main__":
    main()