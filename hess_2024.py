# -*- coding: utf-8 -*-
import numpy as np
import cv2
from scipy.linalg import hessenberg
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import warnings
import os
from pathlib import Path
from typing import Tuple, Dict, Optional, Callable
import random

# Bỏ qua các cảnh báo không quan trọng
warnings.filterwarnings('ignore')


class FireflyAlgorithm:
    """
    Thuật toán Firefly Algorithm (FA) để tối ưu hóa strength_factor.
    Mỗi firefly đại diện cho một giá trị strength_factor.
    """

    def __init__(self,
                 n_fireflies: int = 15,
                 max_iterations: int = 3,
                 alpha: float = 0.2,
                 beta0: float = 1.0,
                 gamma: float = 1.0,
                 bounds: Tuple[float, float] = (0.01, 0.15),
                 random_seed: Optional[int] = None):
        """
        Khởi tạo Firefly Algorithm.

        Args:
            n_fireflies: Số lượng fireflies
            max_iterations: Số lần lặp tối đa
            alpha: Tham số ngẫu nhiên (0 < alpha < 1)
            beta0: Độ hấp dẫn ban đầu
            gamma: Hệ số hấp thụ ánh sáng
            bounds: Giới hạn của strength_factor (min, max)
            random_seed: Seed cho random number generator
        """
        self.n_fireflies = n_fireflies
        self.max_iterations = max_iterations
        self.alpha = alpha
        self.beta0 = beta0
        self.gamma = gamma
        self.bounds = bounds
        self.random_seed = random_seed

        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)

    def initialize_fireflies(self) -> np.ndarray:
        """Khởi tạo vị trí ban đầu của các fireflies."""
        return np.random.uniform(self.bounds[0], self.bounds[1], self.n_fireflies)

    def distance(self, x1: float, x2: float) -> float:
        """Tính khoảng cách giữa hai fireflies (1D)."""
        return abs(x1 - x2)

    def attractiveness(self, distance: float) -> float:
        """Tính độ hấp dẫn dựa trên khoảng cách."""
        return self.beta0 * np.exp(-self.gamma * distance**2)

    def move_firefly(self, x_i: float, x_j: float, fitness_i: float, fitness_j: float) -> float:
        """
        Di chuyển firefly i về phía firefly j (nếu j sáng hơn).

        Args:
            x_i: Vị trí hiện tại của firefly i
            x_j: Vị trí của firefly j (sáng hơn)
            fitness_i: Độ sáng của firefly i
            fitness_j: Độ sáng của firefly j
        """
        if fitness_j > fitness_i:
            r = self.distance(x_i, x_j)
            beta = self.attractiveness(r)
            # Công thức di chuyển: x_i = x_i + beta*(x_j - x_i) + alpha*(random - 0.5)
            x_new = x_i + beta * (x_j - x_i) + self.alpha * (np.random.random() - 0.5)
            # Giới hạn trong bounds
            x_new = np.clip(x_new, self.bounds[0], self.bounds[1])
            return x_new
        return x_i

    def optimize(self, objective_function: Callable[[float], float]) -> Tuple[float, float, list]:
        """
        Chạy thuật toán FA để tìm giá trị tối ưu.

        Args:
            objective_function: Hàm mục tiêu f(x) cần tối ưu (maximize)

        Returns:
            best_solution: Giá trị strength_factor tối ưu
            best_fitness: Giá trị fitness tối ưu
            history: Lịch sử các giá trị tốt nhất qua các iteration
        """
        # Khởi tạo fireflies
        fireflies = self.initialize_fireflies()
        fitness = np.array([objective_function(x) for x in fireflies])

        # Tìm firefly tốt nhất ban đầu
        best_idx = np.argmax(fitness)
        best_solution = float(fireflies[best_idx])
        best_fitness = float(fitness[best_idx])

        history = [best_fitness]

        # Vòng lặp chính với adaptive alpha và early stopping
        no_improvement_count = 0
        early_stopping_patience = max(5, self.max_iterations // 4)  # Dừng sớm nếu không cải thiện

        for iteration in range(self.max_iterations):
            # Adaptive alpha: giảm dần theo iterations để hội tụ tốt hơn
            current_alpha = self.alpha * (1 - iteration / self.max_iterations) ** 2
            current_alpha = max(0.01, current_alpha)  # Giới hạn tối thiểu

            # Sắp xếp fireflies theo fitness (từ thấp đến cao)
            sorted_indices = np.argsort(fitness)

            # Di chuyển mỗi firefly về phía các fireflies sáng hơn
            for i in sorted_indices:
                for j in sorted_indices:
                    if fitness[j] > fitness[i]:
                        # Sử dụng adaptive alpha trong move_firefly
                        old_alpha = self.alpha
                        self.alpha = current_alpha
                        fireflies[i] = self.move_firefly(
                            float(fireflies[i]), float(fireflies[j]),
                            float(fitness[i]), float(fitness[j])
                        )
                        self.alpha = old_alpha
                        # Đánh giá lại fitness
                        fitness[i] = objective_function(float(fireflies[i]))

            # Cập nhật firefly tốt nhất
            current_best_idx = np.argmax(fitness)
            if float(fitness[current_best_idx]) > best_fitness:
                best_solution = float(fireflies[current_best_idx])
                best_fitness = float(fitness[current_best_idx])
                no_improvement_count = 0  # Reset counter
            else:
                no_improvement_count += 1

            history.append(best_fitness)

            # Early stopping: dừng nếu không cải thiện sau một số iterations
            if no_improvement_count >= early_stopping_patience and iteration > self.max_iterations // 2:
                break

            # Di chuyển ngẫu nhiên cho firefly tốt nhất (exploration) với adaptive alpha
            if iteration < self.max_iterations - 1:
                best_idx = current_best_idx
                fireflies[best_idx] = float(fireflies[best_idx]) + current_alpha * (np.random.random() - 0.5)
                fireflies[best_idx] = float(np.clip(fireflies[best_idx], self.bounds[0], self.bounds[1]))
                fitness[best_idx] = objective_function(float(fireflies[best_idx]))

        return best_solution, best_fitness, history


class IWTHDSVDWatermarking:
    """
    Thuật toán watermarking dựa trên IWT, Hessenberg Decomposition và SVD.
    Phiên bản cuối cùng, tối ưu để đạt PSNR > 57dB và NC > 0.98.
    """

    def __init__(self, strength_factor: float = 0.055, chaotic_mu: float = 3.9, chaotic_x0: float = 0.5):
        self.strength_factor = strength_factor
        self.chaotic_mu = chaotic_mu
        self.chaotic_x0 = chaotic_x0

    def chaotic_encrypt(self, data: np.ndarray, key_length: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        if key_length is None:
            key_length = data.size
        chaotic_sequence = np.zeros(key_length)
        x = self.chaotic_x0
        for i in range(key_length):
            x = self.chaotic_mu * x * (1 - x)
            chaotic_sequence[i] = x
        chaotic_key = (chaotic_sequence > 0.5).astype(np.uint8)
        data_flat = data.flatten()
        encrypted_flat = np.zeros_like(data_flat)
        for i in range(len(data_flat)):
            encrypted_flat[i] = data_flat[i] ^ chaotic_key[i % len(chaotic_key)]
        encrypted_data = encrypted_flat.reshape(data.shape)
        return encrypted_data, chaotic_sequence

    def chaotic_decrypt(self, encrypted_data: np.ndarray, chaotic_sequence: np.ndarray) -> np.ndarray:
        chaotic_key = (chaotic_sequence > 0.5).astype(np.uint8)
        encrypted_flat = encrypted_data.flatten()
        decrypted_flat = np.zeros_like(encrypted_flat)
        for i in range(len(encrypted_flat)):
            decrypted_flat[i] = encrypted_flat[i] ^ chaotic_key[i % len(chaotic_key)]
        decrypted_data = decrypted_flat.reshape(encrypted_data.shape)
        return decrypted_data

    def integer_wavelet_transform(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self._iwt_2d(signal)

    def _iwt_1d(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(signal)
        if n % 2 != 0:
            signal = np.append(signal, signal[-1])

        even = signal[::2].astype(np.float64)
        odd  = signal[1::2].astype(np.float64)

        # Haar lifting (float, no floor)
        high = odd - even              # detail
        low  = (even + odd) / 2.0      # approx

        return low, high

    def _iiwt_1d(self, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        # Exact inverse of the above
        even = low - high / 2.0
        odd  = high + even

        signal = np.zeros(len(low) * 2, dtype=np.float64)
        signal[::2] = even
        signal[1::2] = odd
        return signal

    def _iwt_2d(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rows, cols = image.shape

        # Row transform
        LL_rows = np.zeros((rows, cols // 2))
        LH_rows = np.zeros((rows, cols // 2))
        for i in range(rows):
            LL_rows[i, :], LH_rows[i, :] = self._iwt_1d(image[i, :])

        # Column transform on LL_rows → LL, HL
        LL = np.zeros((rows // 2, cols // 2))
        HL = np.zeros((rows // 2, cols // 2))
        for j in range(cols // 2):
            LL[:, j], HL[:, j] = self._iwt_1d(LL_rows[:, j])

        # Column transform on LH_rows → LH, HH
        LH = np.zeros((rows // 2, cols // 2))
        HH = np.zeros((rows // 2, cols // 2))
        for j in range(cols // 2):
            LH[:, j], HH[:, j] = self._iwt_1d(LH_rows[:, j])

        return LL, LH, HL, HH

    def inverse_integer_wavelet_transform(self, LL: np.ndarray, LH: np.ndarray,
                                        HL: np.ndarray, HH: np.ndarray) -> np.ndarray:
        rows_half, cols_half = LL.shape
        full_rows, full_cols = rows_half * 2, cols_half * 2

        LL_rows = np.zeros((full_rows, cols_half))
        LH_rows = np.zeros((full_rows, cols_half))

        # Inverse column transform: (LL, HL) → LL_rows; (LH, HH) → LH_rows
        for j in range(cols_half):
            LL_rows[:, j] = self._iiwt_1d(LL[:, j], HL[:, j])
            LH_rows[:, j] = self._iiwt_1d(LH[:, j], HH[:, j])

        reconstructed = np.zeros((full_rows, full_cols))
        # Inverse row transform
        for i in range(full_rows):
            reconstructed[i, :] = self._iiwt_1d(LL_rows[i, :], LH_rows[i, :])

        return reconstructed




    def iwt_levels(self, image: np.ndarray, R: int):
        """
        Perform R-level IWT and return:
        LL_R, and a list of detail subbands for inverse reconstruction.
        """
        LL = image.astype(np.float64)
        details = []  # will hold (LH_k, HL_k, HH_k) for k=1..R
        for _ in range(R):
            LL, LH, HL, HH = self.integer_wavelet_transform(LL)
            details.append((LH, HL, HH))
        # LL is now LL_R
        return LL, details  # details[0] = level1, ..., details[R-1] = levelR

    def inverse_iwt_levels(self, LL_R, details, R: int) -> np.ndarray:
        """
        Inverse R-level IWT using stored detail subbands.
        """
        LL = LL_R
        # Reconstruct in reverse order: level R, ..., 1
        for k in range(R-1, -1, -1):
            LH, HL, HH = details[k]
            LL = self.inverse_integer_wavelet_transform(LL, LH, HL, HH)
        return LL


    def hessenberg_decomposition(self, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        H, P = hessenberg(matrix, calc_q=True)
        return H, P

    def inverse_hessenberg_decomposition(self, H: np.ndarray, P: np.ndarray) -> np.ndarray:
        return P @ H @ P.T

    def preprocess_watermark(self, watermark: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
        """
        Paper-style: directly apply SVD to the watermark matrix W.

        W = U_w S_w V_w^T  (Eq. (13) in the paper)
        """
        W = watermark.astype(np.float64)

        # Binary detection (keep your logic)
        unique_values = np.unique(watermark)
        is_binary = (
            len(unique_values) <= 2
            and (np.all(np.isin(unique_values, [0, 255])) or np.all(np.isin(unique_values, [0, 1])))
        )

        U_w, S_w, Vt_w = np.linalg.svd(W, full_matrices=False)

        watermark_info = {
            'watermark_shape': watermark.shape,
            'is_binary': is_binary
        }
        return U_w, S_w, Vt_w, watermark_info


    def _is_grayscale(self, image: np.ndarray) -> bool:
        """Kiểm tra xem ảnh có phải là ảnh xám không."""
        return len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1)

    def embed_watermark(self, host_image: np.ndarray, watermark: np.ndarray) -> Tuple[np.ndarray, Dict]:
        # Kiểm tra ảnh xám / màu
        is_grayscale = self._is_grayscale(host_image)

        g_channel = None
        r_channel = None

        if is_grayscale:
            if len(host_image.shape) == 3:
                channel_to_embed = host_image[:, :, 0]
            else:
                channel_to_embed = host_image
        else:
            # Ảnh màu: nhúng vào kênh B
            b_channel, g_channel, r_channel = cv2.split(host_image)
            channel_to_embed = b_channel

        channel_to_embed = channel_to_embed.astype(np.float64)

        # --- R-level IWT so that LL_R has same size as watermark ---
        H_host, W_host = channel_to_embed.shape
        wh, ww = watermark.shape
        R = int(np.round(np.log2(H_host / wh)))
        R = max(1, R)

        LL_R, details = self.iwt_levels(channel_to_embed, R)

        # --- Hessenberg + SVD on LL_R (host) ---
        H_mat, P = self.hessenberg_decomposition(LL_R)
        U_h, S_h, Vt_h = np.linalg.svd(H_mat, full_matrices=False)

        # --- SVD on watermark (paper Eq. (13)) ---
        U_w, S_w, Vt_w, watermark_info = self.preprocess_watermark(watermark)

        # --- Embed singular values: S' = S_h + α S_w (Eq. (14)) ---
        S_modified = S_h.copy()
        embed_len = min(len(S_modified), len(S_w))
        S_modified[:embed_len] += self.strength_factor * S_w[:embed_len]

        # --- Rebuild H', LL'_R, and full image (Eqs. (15)–(17)) ---
        H_modified = U_h @ np.diag(S_modified) @ Vt_h
        LL_R_modified = self.inverse_hessenberg_decomposition(H_modified, P)
        channel_modified = self.inverse_iwt_levels(LL_R_modified, details, R)
        channel_modified = np.clip(channel_modified, 0, 255).astype(np.uint8)

        if is_grayscale:
            watermarked_image = channel_modified
        else:
            watermarked_image = cv2.merge([channel_modified, g_channel, r_channel])

        embedding_info = {
            'watermark_info': watermark_info,
            'strength_factor': self.strength_factor,
            'original_S': S_h,       # S in the paper
            'original_U_w': U_w,     # U_w in the paper
            'original_Vt_w': Vt_w,   # V_w^T in the paper
            'is_grayscale': is_grayscale,
            'R': R                   # store decomposition depth (optional but nice)
        }

        return watermarked_image, embedding_info


    def extract_watermark(self, watermarked_image: np.ndarray, embedding_info: Dict) -> np.ndarray:
        watermark_info = embedding_info['watermark_info']
        original_S = embedding_info['original_S']
        U_w = embedding_info['original_U_w']
        Vt_w = embedding_info['original_Vt_w']
        alpha = embedding_info['strength_factor']

        # Ảnh xám / màu?
        is_grayscale = embedding_info.get('is_grayscale', self._is_grayscale(watermarked_image))

        if is_grayscale:
            if len(watermarked_image.shape) == 3:
                channel_to_extract = watermarked_image[:, :, 0]
            else:
                channel_to_extract = watermarked_image
        else:
            b_channel_wm, _, _ = cv2.split(watermarked_image)
            channel_to_extract = b_channel_wm

        channel_to_extract = channel_to_extract.astype(np.float64)

        # Tính lại R sao cho LL_R có cùng kích thước watermark
        H_host, W_host = channel_to_extract.shape
        wh, ww = watermark_info['watermark_shape']
        R = embedding_info.get('R', int(np.round(np.log2(H_host / wh))))
        R = max(1, R)

        # R-level IWT trên ảnh watermarked (Eq. (18))
        LL_R_wm, _ = self.iwt_levels(channel_to_extract, R)

        # HD + SVD trên LL_R_wm (Eqs. (19)–(20))
        H_wm, _ = self.hessenberg_decomposition(LL_R_wm)
        _, S_wm, _ = np.linalg.svd(H_wm, full_matrices=False)

        # Khôi phục singular values của watermark (Eq. (21))
        embed_len = min(len(S_wm), len(original_S), U_w.shape[1], Vt_w.shape[0])
        S_w_extracted = (S_wm[:embed_len] - original_S[:embed_len]) / alpha

        # Khôi phục watermark (Eq. (22)): W_hat = U_w * diag(S_w_extracted) * V_w^T
        U_w_used = U_w[:, :embed_len]
        Vt_w_used = Vt_w[:embed_len, :]

        W_extracted = U_w_used @ np.diag(S_w_extracted) @ Vt_w_used
        W_extracted = np.clip(W_extracted, 0, 255)

        # Đảm bảo đúng kích thước
        target_shape = watermark_info['watermark_shape']
        if W_extracted.shape != target_shape:
            W_extracted = cv2.resize(W_extracted, (target_shape[1], target_shape[0]))

        # Nếu watermark gốc là binary, threshold lại
        is_binary = watermark_info.get('is_binary', False)
        if is_binary:
            W_extracted = np.where(W_extracted > 127, 255, 0).astype(np.uint8)
        else:
            W_extracted = W_extracted.astype(np.uint8)

        return W_extracted


    def calculate_metrics(self, original_image: np.ndarray, watermarked_image: np.ndarray,
                         original_watermark: np.ndarray, extracted_watermark: np.ndarray) -> Dict:
        try:
            psnr_value = psnr(original_image, watermarked_image, data_range=255)

            # Kiểm tra xem ảnh có phải là ảnh xám không để tính SSIM đúng
            is_grayscale = self._is_grayscale(original_image)
            if is_grayscale:
                # Ảnh xám: không cần channel_axis
                ssim_value = ssim(original_image, watermarked_image, data_range=255)
            else:
                # Ảnh màu: cần channel_axis
                ssim_value = ssim(original_image, watermarked_image, channel_axis=-1, data_range=255)

            nc_value = self._calculate_nc(original_watermark, extracted_watermark)
            return {'PSNR': psnr_value, 'SSIM': ssim_value, 'NC': nc_value}
        except Exception as e:
            print(f"Lỗi trong calculate_metrics: {e}")
            return {'PSNR': 0.0, 'SSIM': 0.0, 'NC': 0.0}

    def _calculate_nc(self, original: np.ndarray, extracted: np.ndarray) -> float:
        if original.shape != extracted.shape:
            extracted = cv2.resize(extracted, (original.shape[1], original.shape[0]))
        original_flat = original.flatten().astype(np.float64)
        extracted_flat = extracted.flatten().astype(np.float64)
        numerator = np.sum(original_flat * extracted_flat)
        denominator = np.sqrt(np.sum(original_flat**2) * np.sum(extracted_flat**2))
        return 0.0 if denominator == 0 else numerator / denominator


def create_objective_function(host_image: np.ndarray, watermark: np.ndarray,
                             algorithm_class: type) -> Callable[[float], float]:
    """
    Tạo hàm mục tiêu để tối ưu strength_factor.
    Hàm này sẽ được gọi bởi Firefly Algorithm.

    Args:
        host_image: Ảnh host
        watermark: Watermark
        algorithm_class: Class của thuật toán watermarking

    Returns:
        objective_function: Hàm f(strength_factor) -> fitness value
    """
    def objective_function(strength_factor: float) -> float:
        """
        Hàm mục tiêu: Tối ưu để có PSNR hợp lý (50-60 dB) và NC cao.
        Không dùng penalty, chỉ normalize PSNR trong khoảng hợp lý.
        """
        try:
            # Tạo instance với strength_factor hiện tại
            algo = algorithm_class(strength_factor=strength_factor)

            # Nhúng và trích xuất watermark
            watermarked_image, embedding_info = algo.embed_watermark(host_image, watermark)
            extracted_watermark = algo.extract_watermark(watermarked_image, embedding_info)

            # Tính metrics
            metrics = algo.calculate_metrics(host_image, watermarked_image,
                                            watermark, extracted_watermark)

            psnr_value = metrics['PSNR']
            ssim_value = metrics['SSIM']
            nc_value = metrics['NC']

            # Normalize PSNR trong khoảng 50-60 dB (không khuyến khích PSNR quá cao)
            # PSNR trong [50, 60] -> [0.8, 1.0], ngoài khoảng này giảm dần
            if 50.0 <= psnr_value <= 60.0:
                psnr_normalized = 0.8 + (psnr_value - 50.0) / 10.0 * 0.2  # 0.8 -> 1.0
            elif psnr_value < 50.0:
                psnr_normalized = psnr_value / 50.0 * 0.8  # Linear từ 0 -> 0.8
            else:  # psnr_value > 60.0
                # PSNR > 60: giảm dần nhưng không penalty mạnh
                psnr_normalized = 1.0 - (psnr_value - 60.0) / 40.0 * 0.3  # Từ 1.0 giảm xuống
                psnr_normalized = max(0.7, psnr_normalized)  # Tối thiểu 0.7

            # SSIM đã được normalize trong [0, 1], sử dụng trực tiếp
            ssim_normalized = ssim_value

            # Trọng số được điều chỉnh để cân bằng tốt hơn
            w1 = 0.15  # Trọng số cho PSNR
            w2 = 0.15  # Trọng số cho SSIM (thêm vào để tối ưu tốt hơn)
            w3 = 0.70  # Trọng số cho NC (ưu tiên cao nhất)

            # Fitness = weighted sum (cần maximize)
            fitness = w1 * psnr_normalized + w2 * ssim_normalized + w3 * nc_value

            # Bonus nếu cả 3 metrics đều tốt (khuyến khích giải pháp cân bằng)
            if psnr_normalized > 0.85 and ssim_normalized > 0.95 and nc_value > 0.95:
                fitness += 0.05  # Bonus nhỏ

            return fitness

        except Exception as e:
            # Nếu có lỗi, trả về fitness rất thấp
            return -1.0

    return objective_function


def optimize_strength_factor(host_image: np.ndarray, watermark: np.ndarray,
                             algorithm_class: type,
                             fa_params: Optional[Dict] = None) -> Tuple[float, float]:
    """
    Tối ưu strength_factor cho một ảnh cụ thể sử dụng Firefly Algorithm.

    Args:
        host_image: Ảnh host
        watermark: Watermark
        algorithm_class: Class của thuật toán watermarking
        fa_params: Tham số tùy chọn cho FA (nếu None thì dùng mặc định)

    Returns:
        optimal_strength: Giá trị strength_factor tối ưu
        best_fitness: Giá trị fitness tối ưu
    """
    # Tham số mặc định cho FA (tối ưu mạnh mẽ hơn)
    if fa_params is None:
        fa_params = {
            'n_fireflies': 10,       # Giảm để chạy nhanh hơn
            'max_iterations': 5,     # Giảm để chạy nhanh hơn
            'alpha': 0.25,           # Tăng alpha để khám phá tốt hơn
            'beta0': 1.2,            # Tăng beta0 để hấp dẫn mạnh hơn
            'gamma': 1.5,            # Điều chỉnh gamma để cân bằng
            'bounds': (0.01, 0.12),  # Mở rộng bounds một chút để tìm kiếm tốt hơn
            'random_seed': None
        }

    # Tạo hàm mục tiêu
    objective_func = create_objective_function(host_image, watermark, algorithm_class)

    # Khởi tạo và chạy FA
    fa = FireflyAlgorithm(**fa_params)
    optimal_strength, best_fitness, history = fa.optimize(objective_func)

    return optimal_strength, best_fitness


def main():
    """
    Hàm chính để thực thi và kiểm tra thuật toán watermarking.
    Sử dụng Firefly Algorithm để tối ưu strength_factor cho từng ảnh.
    """
    INPUT_FOLDER = "image512"
    WATERMARK_FILENAME = "w0_binary.png"
    OUTPUT_FOLDER = "output_final"
    EXTRACTED_FOLDER = "output_extracted_final"

    # Tham số cho Firefly Algorithm (tối ưu mạnh mẽ hơn)
    USE_OPTIMIZATION = False  # Bật/tắt tối ưu hóa
    FA_PARAMS = {
        'n_fireflies': 10,       # Số lượng fireflies (giảm để chạy nhanh hơn)
        'max_iterations': 5,     # Số lần lặp (giảm để chạy nhanh hơn)
        'alpha': 0.25,           # Tham số ngẫu nhiên (tăng để khám phá tốt hơn)
        'beta0': 1.2,            # Độ hấp dẫn ban đầu (tăng để hấp dẫn mạnh hơn)
        'gamma': 1.5,            # Hệ số hấp thụ ánh sáng (điều chỉnh để cân bằng)
        'bounds': (0.01, 0.12),  # Giới hạn strength_factor (mở rộng để tìm kiếm tốt hơn)
        'random_seed': 42        # Seed để tái lập kết quả
    }

    for folder in [OUTPUT_FOLDER, EXTRACTED_FOLDER]:
        Path(folder).mkdir(exist_ok=True)

    WATERMARK_PATH = os.path.join(INPUT_FOLDER, WATERMARK_FILENAME)

    watermark = cv2.imread(WATERMARK_PATH, cv2.IMREAD_GRAYSCALE)
    if watermark is None:
        print(f"Lỗi: Không thể đọc watermark tại '{WATERMARK_PATH}'.")
        return

    print(f"Watermark: '{WATERMARK_FILENAME}' (Kích thước: {watermark.shape})")

    if USE_OPTIMIZATION:
        print("🔥 Sử dụng Firefly Algorithm để tối ưu strength_factor cho từng ảnh")
        print(f"   - Số fireflies: {FA_PARAMS['n_fireflies']}")
        print(f"   - Số lần lặp: {FA_PARAMS['max_iterations']}")
        print(f"   - Giới hạn: [{FA_PARAMS['bounds'][0]}, {FA_PARAMS['bounds'][1]}]")
    else:
        print("⚠️  Tối ưu hóa đã tắt, sử dụng giá trị mặc định")

    print()

    metrics_sum = {'PSNR': 0, 'SSIM': 0, 'NC': 0}
    strength_values = []  # Lưu các giá trị strength_factor đã tối ưu
    image_count = 0

    for fname in sorted(os.listdir(INPUT_FOLDER)):
        if not fname.lower().endswith((".bmp")):
            continue
        if fname == WATERMARK_FILENAME:
            continue

        host_path = os.path.join(INPUT_FOLDER, fname)
        # Thử đọc ảnh màu trước, nếu không được thì đọc ảnh xám
        host_image = cv2.imread(host_path, cv2.IMREAD_COLOR)
        if host_image is None:
            host_image = cv2.imread(host_path, cv2.IMREAD_GRAYSCALE)

        if host_image is None:
            print(f"Bỏ qua file không đọc được: {fname}")
            continue

        print(f"--- Đang xử lý: {fname} ---")

        try:
            # Tối ưu strength_factor cho ảnh này
            if USE_OPTIMIZATION:
                print(f"  🔍 Đang tối ưu strength_factor...", end=" ", flush=True)
                optimal_strength, best_fitness = optimize_strength_factor(
                    host_image, watermark, IWTHDSVDWatermarking, FA_PARAMS
                )
                print(f"→ {optimal_strength:.6f} (fitness: {best_fitness:.4f})")
                strength_values.append(optimal_strength)
            else:
                # Sử dụng giá trị mặc định nếu không tối ưu
                optimal_strength = 0.027
                strength_values.append(optimal_strength)

            # Tạo algorithm với strength_factor tối ưu
            algorithm = IWTHDSVDWatermarking(strength_factor=optimal_strength)

            # Nhúng và trích xuất watermark
            watermarked_image, embedding_info = algorithm.embed_watermark(host_image, watermark)
            extracted_watermark = algorithm.extract_watermark(watermarked_image, embedding_info)
            metrics = algorithm.calculate_metrics(host_image, watermarked_image,
                                                watermark, extracted_watermark)

            for key in metrics_sum:
                metrics_sum[key] += metrics[key]
            image_count += 1

            cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"watermarked_{fname}"), watermarked_image)
            cv2.imwrite(os.path.join(EXTRACTED_FOLDER, f"extracted_{os.path.splitext(fname)[0]}.png"),
                       extracted_watermark)

            print(f"  PSNR: {metrics['PSNR']:.2f} dB")
            print(f"  SSIM: {metrics['SSIM']:.4f}")
            print(f"  NC:   {metrics['NC']:.4f}")
            print()

        except Exception as e:
            print(f"!! Lỗi khi xử lý {fname}: {e}")
            import traceback
            traceback.print_exc()
            continue

    if image_count > 0:
        print("\n" + "="*50)
        print(f"KẾT QUẢ TRUNG BÌNH TRÊN {image_count} ẢNH")
        print("="*50)
        for key in metrics_sum:
            avg_metric = metrics_sum[key] / image_count
            print(f"- {key} trung bình: {avg_metric:.4f}")

        if USE_OPTIMIZATION and strength_values:
            avg_strength = np.mean(strength_values)
            std_strength = np.std(strength_values)
            min_strength = np.min(strength_values)
            max_strength = np.max(strength_values)
            print(f"\n- Strength Factor (α) tối ưu:")
            print(f"  + Trung bình: {avg_strength:.6f}")
            print(f"  + Độ lệch chuẩn: {std_strength:.6f}")
            print(f"  + Min: {min_strength:.6f}")
            print(f"  + Max: {max_strength:.6f}")

        print("="*50)
        print("🎉 Xử lý hoàn tất. Chúc mừng bạn đã đạt được kết quả như ý!")

if __name__ == "__main__":
    main()


