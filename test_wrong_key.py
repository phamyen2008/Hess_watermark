# -*- coding: utf-8 -*-
# Test script for watermark extraction with wrong keys
import cv2
import numpy as np
from scipy import linalg
import os
import hashlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Constants from original code
BLOCKSIZE = 4
WM_SIZE = 32
T = 0.04
q = 20
ARNOLD_ITER = 10
REDUNDANCY = 5

# Different keys for testing
KEYS = {
    'Ka': 10,         # Correct Arnold iterations
    'Kb': "KB123",    # Correct MD5 key
    'Kf': "correct"   # Correct flag file
}

WRONG_KEYS = {
    'Ka': 5,          # Wrong Arnold iterations
    'Kb': "WRONG",    # Wrong MD5 key
    'Kf': "wrong"     # Wrong flag file (will use different flag)
}

def arnold_transform(image, iterations):
    """Arnold transform for watermark scrambling"""
    n = image.shape[0]
    result = image.copy()
    for _ in range(iterations):
        new = np.zeros_like(result)
        for x in range(n):
            for y in range(n):
                new[(x + y) % n, (x + 2 * y) % n] = result[x, y]
        result = new
    return result

def invert_arnold_transform(image, iterations):
    """Inverse Arnold transform for watermark descrambling"""
    n = image.shape[0]
    result = image.copy()
    for _ in range(iterations):
        new = np.zeros_like(result)
        for x in range(n):
            for y in range(n):
                new[(2 * x - y) % n, (-x + y) % n] = result[x, y]
        result = new
    return result

def generate_block_indices(img_shape, block_size, total_bits_needed, key):
    """Generate block indices based on key for embedding/extraction"""
    h, w = img_shape[:2]
    blocks_per_row = w // block_size
    blocks_per_col = h // block_size
    total_blocks = blocks_per_row * blocks_per_col
    indices = []
    used = set()
    i = 0
    md5_key = key.encode('utf-8')
    max_attempts = total_blocks * 10
    
    while len(indices) < total_bits_needed and i < max_attempts:
        data_to_hash = md5_key + str(i).encode('utf-8')
        md5_val = hashlib.md5(data_to_hash).hexdigest()
        idx = int(md5_val, 16) % total_blocks
        if idx not in used:
            used.add(idx)
            row = (idx // blocks_per_row) * block_size
            col = (idx % blocks_per_row) * block_size
            if row + block_size <= h and col + block_size <= w:
                indices.append((row, col))
        i += 1
    return indices

def embed_watermark(host_path, watermark_path, output_path, flag_path, md5_key, arnold_iter=10):
    """Embed watermark using specified key"""
    host_img_orig = cv2.imread(host_path)
    host_img = host_img_orig[:, :, 0].astype(np.float64)
    
    # Prepare watermark
    wm_gray = cv2.imread(watermark_path, cv2.IMREAD_GRAYSCALE)
    wm_gray = cv2.resize(wm_gray, (WM_SIZE, WM_SIZE), interpolation=cv2.INTER_NEAREST)
    wm_scrambled = arnold_transform(wm_gray, arnold_iter)
    wm_bits_orig = (wm_scrambled.flatten() > 127).astype(np.uint8)
    bits_to_embed = np.repeat(wm_bits_orig, REDUNDANCY)
    
    # Generate embedding locations using the MD5 key
    blocks = generate_block_indices(host_img.shape, BLOCKSIZE, len(bits_to_embed), md5_key)
    
    flag_list = []
    watermarked_channel = host_img.copy()

    for idx, (i, j) in enumerate(blocks):
        bit = bits_to_embed[idx]
        block = watermarked_channel[i:i+BLOCKSIZE, j:j+BLOCKSIZE].copy()
        
        try:
            H, Q = linalg.hessenberg(block, calc_q=True)

            # Method 1 - on Q matrix
            Q1 = Q.copy()
            q22, q32 = Q1[1, 1], Q1[2, 1]
            avgQ = (abs(q22) + abs(q32)) / 2
            sq22, sq32 = np.sign(q22), np.sign(q32)

            if bit == 1:
                Q1[1, 1] = sq22 * (avgQ + T / 2)
                Q1[2, 1] = sq32 * (avgQ - T / 2)
            else:
                Q1[1, 1] = sq22 * (avgQ - T / 2)
                Q1[2, 1] = sq32 * (avgQ + T / 2)

            block1 = Q1 @ H @ Q1.T

            # Method 2 - on H matrix
            H2 = H.copy()
            h22 = H2[1, 1]
            z = h22 % q
            if bit == 0:
                if z < 3 * q / 4:
                    H2[1, 1] = h22 + (q / 4) - z
                else:
                    H2[1, 1] = h22 + (5 * q / 4) - z
            else:
                if z < q / 4:
                    H2[1, 1] = h22 - (q / 4) - z
                else:
                    H2[1, 1] = h22 + (3 * q / 4) - z

            block2 = Q @ H2 @ Q.T
            err1 = np.mean((block - block1)**2)
            err2 = np.mean((block - block2)**2)

            if err1 <= err2:
                watermarked_channel[i:i+BLOCKSIZE, j:j+BLOCKSIZE] = np.clip(block1, 0, 255)
                flag_list.append(0)
            else:
                watermarked_channel[i:i+BLOCKSIZE, j:j+BLOCKSIZE] = np.clip(block2, 0, 255)
                flag_list.append(1)

        except:
            continue

    # Save watermarked image
    watermarked_img_final = host_img_orig.copy()
    watermarked_img_final[:, :, 0] = np.round(watermarked_channel).astype(np.uint8)
    cv2.imwrite(output_path, watermarked_img_final)
    
    # Save flag information
    np.savetxt(flag_path, np.array(flag_list, dtype=np.uint8), fmt='%d')
    
    return watermarked_img_final, flag_list

def extract_watermark_with_custom_keys(watermarked_path, flag_path, md5_key, arnold_iter=10, use_correct_flag=True):
    """Extract watermark using custom keys"""
    wm_img = cv2.imread(watermarked_path)
    wm_img_float = wm_img[:, :, 0].astype(np.float64)
    
    # Load flags (from correct embedding)
    flags = np.loadtxt(flag_path, dtype=np.uint8).tolist()
    
    # If using wrong flag, create random flags
    if not use_correct_flag:
        flags = np.random.randint(0, 2, len(flags)).tolist()
    
    # Generate block indices using the specified MD5 key (may be wrong)
    blocks = generate_block_indices(wm_img_float.shape, BLOCKSIZE, len(flags), md5_key)
    
    bit_votes = []
    extracted_bits = []

    for idx, (i, j) in enumerate(blocks):
        if idx >= len(flags):
            break
            
        flag = flags[idx]
        block = wm_img_float[i:i+BLOCKSIZE, j:j+BLOCKSIZE]
        
        try:
            H, Q = linalg.hessenberg(block, calc_q=True)
            extracted_bit = 0
            
            if flag == 0:
                # Extract based on Q matrix
                q22a = abs(Q[1, 1])
                q32a = abs(Q[2, 1])
                extracted_bit = 1 if q22a > q32a else 0
            else:
                # Extract based on H matrix
                z = H[1, 1] % q
                extracted_bit = 1 if z >= q / 2 else 0
        except:
            extracted_bit = 0
            
        bit_votes.append(extracted_bit)
        
        if len(bit_votes) == REDUNDANCY:
            extracted_bits.append(1 if sum(bit_votes) > REDUNDANCY / 2 else 0)
            bit_votes = []

    # Reshape to watermark
    final_bits = np.array(extracted_bits[:WM_SIZE*WM_SIZE])
    if len(final_bits) < WM_SIZE*WM_SIZE:
        # Pad with zeros if not enough bits
        padding = WM_SIZE*WM_SIZE - len(final_bits)
        final_bits = np.append(final_bits, np.zeros(padding))
    
    wm_extracted = final_bits.reshape((WM_SIZE, WM_SIZE)).astype(np.float64)
    descrambled = invert_arnold_transform(wm_extracted, arnold_iter)
    
    # Convert to binary image (0 and 255)
    descrambled_binary = (descrambled > 0.5).astype(np.uint8) * 255
    
    return descrambled_binary

def calculate_nc(original, extracted):
    """Calculate Normalized Correlation between original and extracted watermarks"""
    if original.shape != extracted.shape:
        extracted = cv2.resize(extracted, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    ori_flat = original.flatten().astype(np.float64)
    ext_flat = extracted.flatten().astype(np.float64)
    
    # Convert to binary (0/1)
    ori_flat = (ori_flat > 127).astype(np.float64)
    ext_flat = (ext_flat > 127).astype(np.float64)
    
    sum_ori_sq = np.sum(ori_flat**2)
    sum_ext_sq = np.sum(ext_flat**2)
    
    if sum_ori_sq == 0 or sum_ext_sq == 0:
        return 1.0 if sum_ori_sq == sum_ext_sq else 0.0
    
    numerator = np.sum(ori_flat * ext_flat)
    denominator = np.sqrt(sum_ori_sq * sum_ext_sq)
    
    return numerator / denominator if denominator != 0 else 0.0

def test_wrong_keys():
    """Test watermark extraction with different keys"""
    
    # Create test directories
    test_dir = "test_wrong_keys"
    os.makedirs(test_dir, exist_ok=True)
    
    # Test parameters
    host_image = "Image512/lenna.bmp"  # You need to provide this
    watermark_image = "Image512/w_binary.png"  # You need to provide this
    
    # Check if test images exist
    if not os.path.exists(host_image):
        print(f"Please provide host image: {host_image}")
        return
    if not os.path.exists(watermark_image):
        print(f"Please provide watermark image: {watermark_image}")
        return
    
    # Read original watermark for comparison
    original_wm = cv2.imread(watermark_image, cv2.IMREAD_GRAYSCALE)
    original_wm = cv2.resize(original_wm, (WM_SIZE, WM_SIZE), interpolation=cv2.INTER_NEAREST)
    
    # Step 1: Embed watermark with correct key
    print("Step 1: Embedding watermark with correct key...")
    watermarked_path = os.path.join(test_dir, "watermarked.png")
    flag_path = os.path.join(test_dir, "flags.txt")
    
    watermarked_img, flags = embed_watermark(host_image, watermark_image, watermarked_path, 
                                           flag_path, KEYS['Kb'], KEYS['Ka'])
    print(f"Embedded with key Ka: {KEYS['Ka']}")
    
    # Step 2: Test extraction with different keys
    print("\nStep 2: Testing extraction with different keys...")
    
    results = {}
    extracted_watermarks = {}
    
    # Test cases based on the 3 keys: Ka (Arnold), Kb (MD5), Kf (Flag)
    test_cases = {
        'Case 1': {'Ka': True, 'Kb': True, 'Kf': True},   # All keys correct
        'Case 2': {'Ka': False, 'Kb': True, 'Kf': True},  # Ka wrong (Arnold iterations)
        'Case 3': {'Ka': True, 'Kb': False, 'Kf': True},  # Kb wrong (MD5 key)
        'Case 4': {'Ka': True, 'Kb': True, 'Kf': False},  # Kf wrong (Flag file)
        'Case 5': {'Ka': False, 'Kb': False, 'Kf': False} # All keys wrong
    }
    
    for case_name, key_config in test_cases.items():
        print(f"\n--- Testing {case_name} ---")
        
        # Determine which keys to use for extraction
        arnold_iter = KEYS['Ka'] if key_config['Ka'] else WRONG_KEYS['Ka']
        md5_key = KEYS['Kb'] if key_config['Kb'] else WRONG_KEYS['Kb']
        use_correct_flag = key_config['Kf']
        
        print(f"Extracting with: Arnold_iter={arnold_iter}, MD5_key={md5_key}, Flag_correct={use_correct_flag}")
        
        try:
            extracted_wm = extract_watermark_with_custom_keys(watermarked_path, flag_path, 
                                                           md5_key, arnold_iter, use_correct_flag)
            
            # Save extracted watermark
            output_path = os.path.join(test_dir, f"extracted_{case_name.replace(' ', '_').lower()}.png")
            cv2.imwrite(output_path, extracted_wm)
            
            # Calculate NC
            nc_value = calculate_nc(original_wm, extracted_wm)
            
            results[case_name] = {
                'arnold_iter': arnold_iter,
                'md5_key': md5_key,
                'flag_correct': use_correct_flag,
                'nc': nc_value,
                'output_path': output_path
            }
            extracted_watermarks[case_name] = extracted_wm
            
            print(f"NC: {nc_value:.4f}")
            print(f"Saved to: {output_path}")
            
        except Exception as e:
            print(f"Error in {case_name}: {e}")
            results[case_name] = {
                'arnold_iter': arnold_iter,
                'md5_key': md5_key,
                'flag_correct': use_correct_flag,
                'nc': 0.0,
                'error': str(e)
            }
    
    # Step 3: Visualize results
    print("\nStep 3: Creating visualization...")
    create_visualization(original_wm, extracted_watermarks, results, test_dir)
    
    # Step 4: Print summary
    print("\n" + "="*50)
    print("SUMMARY OF RESULTS")
    print("="*50)
    for case_name, result in results.items():
        if 'error' in result:
            print(f"{case_name}: Arnold={result['arnold_iter']}, MD5={result['md5_key']}, Flag={result['flag_correct']}, NC=ERROR")
        else:
            print(f"{case_name}: Arnold={result['arnold_iter']}, MD5={result['md5_key']}, Flag={result['flag_correct']}, NC={result.get('nc', 'N/A'):.4f}")

def create_visualization(original_wm, extracted_watermarks, results, output_dir):
    """Create visualization of extraction results"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Watermark Extraction Results with Different Keys', fontsize=16)
    
    # Show original watermark
    axes[0, 0].imshow(original_wm, cmap='gray')
    axes[0, 0].set_title('Original Watermark')
    axes[0, 0].axis('off')
    
    # Show extracted watermarks
    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    case_names = ['Case 1', 'Case 2', 'Case 3', 'Case 4', 'Case 5']
    
    for i, case_name in enumerate(case_names):
        row, col = positions[i]
        if case_name in extracted_watermarks:
            axes[row, col].imshow(extracted_watermarks[case_name], cmap='gray')
            nc_val = results[case_name].get('nc', 0.0)
            axes[row, col].set_title(f'{case_name}\nNC: {nc_val:.4f}')
        else:
            axes[row, col].text(0.5, 0.5, 'Failed', transform=axes[row, col].transAxes, 
                              ha='center', va='center', fontsize=12)
            axes[row, col].set_title(f'{case_name}\nFailed')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'extraction_results.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Visualization saved to: {os.path.join(output_dir, 'extraction_results.png')}")

if __name__ == "__main__":
    print("Testing watermark extraction with wrong keys...")
    print("Make sure you have test_host.bmp and test_watermark.png in the current directory")
    
    # You can modify these paths as needed
    test_wrong_keys()