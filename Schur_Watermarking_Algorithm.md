# Thuật toán Watermarking Schur Decomposition

## 1. Tổng quan 

Thuật toán sử dụng **Schur Decomposition** để phân tích ma trận khối ảnh:

```
A = UDU^T
```

Trong đó:
- **A ∈ ℝ^(4×4)**: Ma trận khối ảnh 4×4
- **U ∈ ℝ^(4×4)**: Ma trận unitary (trực giao)
- **D ∈ ℝ^(4×4)**: Ma trận tam giác trên (eigenvalues)

## 2. Các tham số 

| Tham số | Ký hiệu | Giá trị | Ý nghĩa Toán học |
|---------|---------|---------|-------------------|
| Kích thước khối | n | 4 | Kích thước ma trận A |
| Kích thước watermark | m | 32 | Kích thước ảnh watermark |
| Ngưỡng nhúng | T | 0.035 | Ngưỡng cho phương pháp U |
| Tham số lượng tử | q | 15 | Bước lượng tử cho phương pháp D |
| Số lần Arnold | k | 10 | Số lần lặp Arnold Transform |
| Hệ số dự phòng | r | 5 | Số lần lặp mỗi bit |

## 3. Luồng Xử lý 

### 3.1. Quá trình Nhúng (Embedding)

#### Bước 1: Xử lý ảnh Host
**Input**: Ảnh host I ∈ ℝ^(H×W×3)
**Output**: Kênh Blue I_B ∈ ℝ^(H×W)

```
I_B = I[:,:,0]  // Chỉ lấy kênh Blue
```

#### Bước 2: Xử lý Watermark
**Input**: Watermark W ∈ ℝ^(32×32)
**Output**: Chuỗi bit nhị phân B ∈ {0,1}^(1024)

**Arnold Transform:**
```
[x']   [1 1] [x]   (mod n)
[y'] = [1 2] [y]
```

**Lặp k lần:**
```
W^(k) = A^k(W^(0))
```

**Chuyển đổi nhị phân:**
```
B[i] = {1 if W^(k)[i] > 127
       {0 otherwise
```

#### Bước 3: Áp dụng Redundancy
**Input**: B ∈ {0,1}^(1024)
**Output**: B_r ∈ {0,1}^(5120)

```
B_r = [B, B, B, B, B]  // Lặp 5 lần
```

#### Bước 4: Tạo Chỉ số Khối
**Hash Function:**
```
h(i) = MD5(KEY + i) mod N_blocks
```

Trong đó N_blocks = (H/4) × (W/4)

### 3.2. Hai Phương pháp Nhúng

#### 3.2.1. Phương pháp U (Schur New)

**Schur Decomposition:**
```
A = UDU^T
```

**Định nghĩa các biến:**
```
a = |U₂₁| = |U[1,0]|
b = |U₃₁| = |U[2,0]|
d = a - b
```

**Logic nhúng bit 1:**
```
Nếu d ≥ T:
    U' = U  // Giữ nguyên
Ngược lại:
    Δ = 2T - d
    U'[1,0] = U[1,0] + sign(U[1,0]) × Δ
    U'[2,0] = U[2,0]
```

**Logic nhúng bit 0:**
```
Nếu -d ≥ T (tức b - a ≥ T):
    U' = U  // Giữ nguyên
Ngược lại:
    Δ = 2T - (-d) = 2T + d
    U'[1,0] = U[1,0]
    U'[2,0] = U[2,0] + sign(U[2,0]) × Δ
```

**Ma trận kết quả:**
```
A' = U'DU'^T
```

**Tính chất Toán học:**
- U là ma trận unitary: U^T U = I
- Bảo toàn chuẩn: ||U|| = 1
- Ít ảnh hưởng đến chất lượng ảnh

#### 3.2.2. Phương pháp D (Quantization)

**Định nghĩa:**
```
d₀₀ = D[0,0]  // Phần tử chéo đầu tiên
z = d₀₀ mod q  // Phần dư khi chia cho q
```

**Các tâm lượng tử hóa:**
```
C₀ = q/4      // Tâm cho bit 0
C₁ = 3q/4     // Tâm cho bit 1
```

**Logic nhúng bit 0:**
```
Nếu z < 3q/4:
    D'[0,0] = d₀₀ + (q/4) - z
Ngược lại:
    D'[0,0] = d₀₀ + (5q/4) - z
```

**Logic nhúng bit 1:**
```
Nếu z < q/4:
    D'[0,0] = d₀₀ + (3q/4) - z
Ngược lại:
    D'[0,0] = d₀₀ + (3q/4) - z
```

**Ma trận kết quả:**
```
A' = UD'U^T
```

**Tính chất Toán học:**
- D chứa eigenvalues của A
- Eigenvalues có tính ổn định cao
- Lượng tử hóa đảm bảo khả năng phục hồi

### 3.3. Chọn Phương pháp Tối ưu

**Tính lỗi MSE:**
```
MSE₁ = (1/n²) × Σᵢⱼ (Aᵢⱼ - A'₁ᵢⱼ)²  // Phương pháp U
MSE₂ = (1/n²) × Σᵢⱼ (Aᵢⱼ - A'₂ᵢⱼ)²  // Phương pháp D
```

**Quy tắc chọn:**
```
Phương pháp = {U nếu MSE₁ ≤ MSE₂
              {D nếu MSE₁ > MSE₂
```

**Lý do Toán học:**
- MSE thấp hơn → ít biến dạng ảnh
- Đảm bảo chất lượng tối ưu cho từng khối

### 3.4. Quá trình Trích xuất (Extraction)

#### Bước 1: Tái tạo Chỉ số Khối
```
h(i) = MD5(KEY + i) mod N_blocks
```

#### Bước 2: Trích xuất Bit từ Khối

**Cho phương pháp U:**
```
A' = U'D'U'^T  // Schur decomposition
a = |U'₂₁|
b = |U'₃₁|
d = a - b

Bit = {1 nếu d ≥ T
      {0 nếu d ≤ -T
      {Majority vote nếu |d| < T
```

**Cho phương pháp D:**
```
d₀₀ = D'[0,0]
z = d₀₀ mod q
d₀ = |z - q/4|    // Khoảng cách đến tâm bit 0
d₁ = |z - 3q/4|   // Khoảng cách đến tâm bit 1

Bit = {1 nếu d₁ < d₀
      {0 nếu d₀ < d₁
```

#### Bước 3: Bỏ phiếu Đa số
```
B_final[i] = {1 nếu Σⱼ B_r[5i+j] > r/2
             {0 nếu Σⱼ B_r[5i+j] ≤ r/2
```

#### Bước 4: Khôi phục Watermark
**Inverse Arnold Transform:**
```
[x']   [2  -1] [x]   (mod n)
[y'] = [-1  1] [y]
```

**Lặp k lần:**
```
W^(0) = A^(-k)(W^(k))
```

## 4. Các Tính năng Bảo mật 

### 4.1. Arnold Transform
**Ma trận biến đổi:**
```
A = [1 1]
    [1 2]
```

**Tính chất:**
- Det(A) = 1 (bảo toàn diện tích)
- A^k có chu kỳ hữu hạn
- Khó dự đoán vị trí pixel sau k lần lặp

### 4.2. Hàm Hash MD5
**Định nghĩa:**
```
h(i) = MD5(KEY || i) mod N_blocks
```

**Tính chất:**
- Tính một chiều (one-way)
- Phân bố đều trong [0, N_blocks-1]
- Không thể suy ngược KEY từ h(i)

### 4.3. Redundancy và Bỏ phiếu
**Công thức bỏ phiếu:**
```
P(B_final[i] = 1) = P(Σⱼ B_r[5i+j] > r/2)
```

**Xác suất lỗi:**
```
P_error ≤ e^(-2ε²r)  // ε = 0.1, r = 5
```

## 5. Các Metric Đánh giá 

### 5.1. PSNR (Peak Signal-to-Noise Ratio)
```
PSNR = 20 × log₁₀(MAX_PIXEL / √MSE)
```

**Trong đó:**
```
MSE = (1/(H×W)) × Σᵢⱼ (Iᵢⱼ - I'ᵢⱼ)²
MAX_PIXEL = 255
```

**Ý nghĩa:**
- PSNR > 30 dB: Chất lượng tốt
- PSNR > 40 dB: Chất lượng rất tốt

### 5.2. SSIM (Structural Similarity Index)
```
SSIM(x,y) = [l(x,y)]^α × [c(x,y)]^β × [s(x,y)]^γ
```

**Các thành phần:**
```
l(x,y) = (2μₓμᵧ + c₁)/(μₓ² + μᵧ² + c₁)     // Luminance
c(x,y) = (2σₓσᵧ + c₂)/(σₓ² + σᵧ² + c₂)     // Contrast  
s(x,y) = (σₓᵧ + c₃)/(σₓσᵧ + c₃)            // Structure
```

**Với:** c₁ = (0.01×255)², c₂ = (0.03×255)², c₃ = c₂/2

### 5.3. NC (Normalized Correlation)
```
NC = Σᵢ(Wᵢ × W'ᵢ) / √(ΣᵢWᵢ² × ΣᵢW'ᵢ²)
```

**Khoảng giá trị:**
- NC ∈ [0, 1]
- NC = 1: Hoàn toàn giống nhau
- NC > 0.8: Chất lượng tốt

## 6. Phân tích Định lượng

### 6.1. Độ phức tạp 
**Schur Decomposition:** O(n³) = O(64) cho ma trận 4×4
**Tổng độ phức tạp:** O(N_blocks × 64) = O((H×W/16) × 64)

### 6.2. Dung lượng Nhúng
**Số bit tối đa:**
```
N_max = (H/4) × (W/4) × r
```

**Ví dụ:** Ảnh 512×512 → N_max = 128×128×5 = 81,920 bits

### 6.3. Độ bền vững 
**Buffer 2T đảm bảo:**
```
P(|d' - d| < T) ≤ e^(-2T²/σ²)
```

**Redundancy r=5 giảm lỗi:**
```
P_error ≤ 0.5^r = 0.03125
```

### 6.4. Ưu điểm Định lượng
1. **Chất lượng cao**: MSE thấp do tối ưu hóa từng khối
2. **Bền vững**: Buffer 2T + redundancy r=5
3. **Bảo mật**: MD5 hash + Arnold transform
4. **Linh hoạt**: Tự động chọn phương pháp tối ưu
5. **Chính xác**: NC ≈ 1 với logic đa ngưỡng

### 6.5. Hạn chế Định lượng
1. **Phức tạp**: O(N_blocks × 64) operations
2. **Dung lượng**: Giới hạn bởi N_blocks
3. **Phụ thuộc khóa**: Không có KEY → không trích xuất được
4. **Kênh đơn**: Chỉ sử dụng kênh Blue
.
