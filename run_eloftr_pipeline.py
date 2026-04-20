import cv2
import numpy as np
import torch
import time
import json
import sys
from copy import deepcopy
from pathlib import Path
from collections import defaultdict

# eLoFTR 的 import（必须从 EfficientLoFTR 目录运行）
from src.loftr import LoFTR, full_default_cfg, opt_default_cfg, reparameter

# ============ 配置 ============
PILOT_ROOT = Path("/autodl-fs/data/pilot_pairs")
WEIGHTS_PATH = Path("/root/EfficientLoFTR/weights/eloftr_outdoor.ckpt")
OUTPUT_LOG = Path("/root/eloftr_pipeline_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# SSIM 参数
SSIM_C1 = (0.01 * 255) ** 2
SSIM_C2 = (0.03 * 255) ** 2
SSIM_WINDOW_SIZE = 11

# 匹配参数
MIN_INLIERS = 8
CONF_THRESHOLD = 0.3  # eLoFTR 匹配置信度阈值


# ============ eLoFTR 初始化 ============
def init_eloftr():
    """初始化 eLoFTR 模型（只加载一次）"""
    print("Loading eLoFTR model...")

    _default_cfg = deepcopy(full_default_cfg)
    _default_cfg['mp'] = False  # 关闭混合精度
    matcher = LoFTR(config=_default_cfg)

    # 加载权重
    state_dict = torch.load(
        str(WEIGHTS_PATH),
        map_location='cpu',
        weights_only=False
    )['state_dict']
    matcher.load_state_dict(state_dict, strict=True)
    matcher = reparameter(matcher)

    matcher = matcher.to(DEVICE)
    matcher.eval()
    print(f"eLoFTR loaded on {DEVICE}")
    return matcher


# ============ eLoFTR 匹配 ============
def match_with_eloftr(matcher, img1_gray, img2_gray):
    h1, w1 = img1_gray.shape
    h2, w2 = img2_gray.shape

    # --- 1. 增加缩放限制防止 OOM ---
    MAX_SIZE = 1216 
    scale = min(MAX_SIZE / max(h1, w1), MAX_SIZE / max(h2, w2), 1.0)
    target_h = int(h1 * scale)
    target_w = int(w1 * scale)

    # --- 2. 确保符合 32 倍数且不为 0 ---
    target_h = max(32, (target_h // 32) * 32)
    target_w = max(32, (target_w // 32) * 32)

    img1_resized = cv2.resize(img1_gray, (target_w, target_h))
    img2_resized = cv2.resize(img2_gray, (target_w, target_h))

    t1 = torch.from_numpy(img1_resized).float()[None, None] / 255.0
    t2 = torch.from_numpy(img2_resized).float()[None, None] / 255.0

    # --- 3. 健壮的 pad 函数 ---
    def pad_to_32(t):
        _, _, h, w = t.shape
        new_h = ((h - 1) // 32 + 1) * 32
        new_w = ((w - 1) // 32 + 1) * 32
        if new_h != h or new_w != w:
            t = torch.nn.functional.interpolate(
                t, size=(new_h, new_w),
                mode='bilinear', align_corners=False
            )
        return t, (h, w), (new_h, new_w) # 确保这里一定有返回！

    # --- 4. 正确解包 ---
    res1 = pad_to_32(t1)
    res2 = pad_to_32(t2)
    
    if res1 is None or res2 is None:
        raise ValueError("Padding function returned None")
        
    t1_padded, (oh1, ow1), (nh1, nw1) = res1
    t2_padded, (oh2, ow2), (nh2, nw2) = res2

    t1_padded = t1_padded.to(DEVICE)
    t2_padded = t2_padded.to(DEVICE)

    # 匹配
    with torch.no_grad():
        input_dict = {"image0": t1_padded, "image1": t2_padded}
        matcher(input_dict)  # 结果写回 input_dict

    if "mkpts0_f" not in input_dict or input_dict["mkpts0_f"] is None:
        return np.array([]), np.array([]), np.array([]) # 返回空匹配而不是崩掉

    mkpts0 = input_dict["mkpts0_f"].cpu().numpy()
    mkpts1 = input_dict["mkpts1_f"].cpu().numpy()
    confidence = input_dict["mconf"].cpu().numpy()

    del input_dict, t1_padded, t2_padded
    torch.cuda.empty_cache()

    # 把坐标从 resize 后的尺寸映射回原始尺寸
    mkpts0[:, 0] = mkpts0[:, 0] * w1 / target_w
    mkpts0[:, 1] = mkpts0[:, 1] * h1 / target_h
    mkpts1[:, 0] = mkpts1[:, 0] * w2 / target_w
    mkpts1[:, 1] = mkpts1[:, 1] * h2 / target_h

    return mkpts0, mkpts1, confidence

# ============ 几何估计 + Warp ============
def estimate_homography(mkpts0, mkpts1, confidence):
    """从匹配点估计单应性矩阵 H"""
    # 过滤低置信度
    mask = confidence > CONF_THRESHOLD
    pts0 = mkpts0[mask]
    pts1 = mkpts1[mask]

    if len(pts0) < MIN_INLIERS:
        return None, 0, len(pts0)

    H, inliers_mask = cv2.findHomography(pts1, pts0, cv2.RANSAC, 5.0)

    if H is None or inliers_mask is None:
        return None, 0, len(pts0)

    num_inliers = int(inliers_mask.sum())
    if num_inliers < MIN_INLIERS:
        return None, num_inliers, len(pts0)

    return H, num_inliers, len(pts0)


def warp_and_create_masks(img1, img2, H):
    """用 H 把 img2 warp 到 img1 的坐标系"""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # 计算 warp 后的画布大小
    corners2 = np.array([
        [0, 0], [w2, 0], [w2, h2], [0, h2]
    ], dtype=np.float32).reshape(-1, 1, 2)

    warped_corners = cv2.perspectiveTransform(corners2, H)

    all_corners = np.concatenate([
        np.array([[0, 0], [w1, 0], [w1, h1], [0, h1]], dtype=np.float32),
        warped_corners.reshape(-1, 2)
    ], axis=0)

    x_min = int(np.floor(all_corners[:, 0].min()))
    x_max = int(np.ceil(all_corners[:, 0].max()))
    y_min = int(np.floor(all_corners[:, 1].min()))
    y_max = int(np.ceil(all_corners[:, 1].max()))

    # 限制画布大小
    canvas_w = min(x_max - x_min, w1 * 3)
    canvas_h = min(y_max - y_min, h1 * 3)

    # 平移矩阵
    translation = np.array([
        [1, 0, -x_min],
        [0, 1, -y_min],
        [0, 0, 1]
    ], dtype=np.float64)

    H_translated = translation @ H
    warp2 = cv2.warpPerspective(img2, H_translated, (canvas_w, canvas_h))
    warp1 = cv2.warpPerspective(img1, translation, (canvas_w, canvas_h))

    ones1 = np.ones_like(img1[:, :, 0]) * 255
    ones2 = np.ones_like(img2[:, :, 0]) * 255
    mask1 = cv2.warpPerspective(ones1, translation, (canvas_w, canvas_h)).astype(np.uint8)
    mask2 = cv2.warpPerspective(ones2, H_translated, (canvas_w, canvas_h)).astype(np.uint8)

    return warp1, warp2, mask1, mask2


def simple_blend(warp1, warp2, mask1, mask2):
    """简单的加权平均融合"""
    m1 = (mask1 > 127).astype(np.float32)
    m2 = (mask2 > 127).astype(np.float32)
    overlap = m1 * m2
    only1 = m1 * (1 - m2)
    only2 = m2 * (1 - m1)

    m1_3d = m1[:, :, None] if len(warp1.shape) == 3 else m1
    m2_3d = m2[:, :, None] if len(warp1.shape) == 3 else m2
    overlap_3d = overlap[:, :, None] if len(warp1.shape) == 3 else overlap
    only1_3d = only1[:, :, None] if len(warp1.shape) == 3 else only1
    only2_3d = only2[:, :, None] if len(warp1.shape) == 3 else only2

    result = (only1_3d * warp1 +
              only2_3d * warp2 +
              overlap_3d * 0.5 * (warp1.astype(np.float32) + warp2.astype(np.float32)))

    return np.clip(result, 0, 255).astype(np.uint8)


# ============ 评测 ============
def compute_psnr(img1, img2, mask):
    """在 mask 区域计算 PSNR"""
    valid = mask > 127
    if valid.sum() == 0:
        return 0.0
    if len(valid.shape) == 2:
        valid = np.stack([valid] * 3, axis=-1)
    pixels1 = img1[valid].astype(np.float64)
    pixels2 = img2[valid].astype(np.float64)
    mse = np.mean((pixels1 - pixels2) ** 2)
    if mse == 0:
        return 100.0
    return float(10 * np.log10(255.0 ** 2 / mse))


def compute_ssim(img1, img2, mask):
    """在 mask 区域计算 SSIM"""
    valid = mask > 127
    if len(valid.shape) == 3:
        valid = valid[:, :, 0]
    if len(img1.shape) == 3:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    else:
        gray1 = img1.astype(np.float64)
        gray2 = img2.astype(np.float64)

    kernel_size = SSIM_WINDOW_SIZE
    sigma = 1.5
    gaussian = cv2.getGaussianKernel(kernel_size, sigma)
    window = gaussian @ gaussian.T

    mu1 = cv2.filter2D(gray1, -1, window)
    mu2 = cv2.filter2D(gray2, -1, window)
    sigma1_sq = cv2.filter2D(gray1 ** 2, -1, window) - mu1 ** 2
    sigma2_sq = cv2.filter2D(gray2 ** 2, -1, window) - mu2 ** 2
    sigma12 = cv2.filter2D(gray1 * gray2, -1, window) - mu1 * mu2

    ssim_map = ((2 * mu1 * mu2 + SSIM_C1) * (2 * sigma12 + SSIM_C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + SSIM_C1) * (sigma1_sq + sigma2_sq + SSIM_C2))

    pad = kernel_size // 2
    valid_inner = valid[pad:-pad, pad:-pad]
    ssim_inner = ssim_map[pad:-pad, pad:-pad]
    if valid_inner.sum() == 0:
        return 0.0
    return float(ssim_inner[valid_inner].mean())


# ============ 主流程 ============
def process_pair(matcher, pair_dir):
    """处理单个图像对"""
    input1_path = pair_dir / "input1.jpg"
    input2_path = pair_dir / "input2.jpg"

    if not input1_path.exists() or not input2_path.exists():
        return None, "missing input files"

    img1 = cv2.imread(str(input1_path))
    img2 = cv2.imread(str(input2_path))
    if img1 is None or img2 is None:
        return None, "failed to read images"

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Step 1: eLoFTR 匹配
    try:
        mkpts0, mkpts1, confidence = match_with_eloftr(matcher, gray1, gray2)
    except Exception as e:
        return None, f"eLoFTR matching failed: {e}"

    num_matches = len(mkpts0)
    if num_matches < MIN_INLIERS:
        return None, f"too few matches: {num_matches}"

    # Step 2: 估计 H
    H, num_inliers, num_filtered = estimate_homography(mkpts0, mkpts1, confidence)
    if H is None:
        return None, f"homography failed (matches={num_matches}, filtered={num_filtered}, inliers={num_inliers})"

    # Step 3: Warp
    try:
        warp1, warp2, mask1, mask2 = warp_and_create_masks(img1, img2, H)
    except Exception as e:
        return None, f"warp failed: {e}"

    # 检查重叠区域
    overlap_mask = cv2.bitwise_and(mask1, mask2)
    h, w = overlap_mask.shape[:2]
    overlap_ratio = overlap_mask.sum() / (255.0 * h * w)
    if overlap_ratio < 0.03:
        return None, f"overlap too small: {overlap_ratio:.4f}"

    # Step 4: 评测
    psnr = compute_psnr(warp1, warp2, overlap_mask)
    ssim = compute_ssim(warp1, warp2, overlap_mask)

    # Step 5: 融合并保存
    stitched = simple_blend(warp1, warp2, mask1, mask2)
    cv2.imwrite(str(pair_dir / "eloftr_stitched.jpg"), stitched)

    return {
        'psnr': round(psnr, 2),
        'ssim': round(ssim, 4),
        'num_matches': num_matches,
        'num_inliers': num_inliers,
        'overlap_ratio': round(float(overlap_ratio), 4),
    }, None


def main():
    print("=" * 70)
    print("eLoFTR + OpenCV Stitching Pipeline")
    print("=" * 70)
    print(f"Data root: {PILOT_ROOT}")
    print(f"Weights: {WEIGHTS_PATH}")
    print(f"Device: {DEVICE}")
    print()

    # 初始化 eLoFTR
    matcher = init_eloftr()

    all_results = []
    by_difficulty = defaultdict(list)
    by_sequence = defaultdict(list)
    failed_count = 0
    total_count = 0

    start_time = time.time()

    for difficulty in ['easy', 'medium', 'hard', 'extreme']:
        diff_dir = PILOT_ROOT / difficulty
        if not diff_dir.exists():
            continue

        pair_dirs = sorted([d for d in diff_dir.iterdir() if d.is_dir()])
        print(f"\n=== {difficulty} ({len(pair_dirs)} pairs) ===")

        for pair_dir in pair_dirs:
            total_count += 1
            pair_name = pair_dir.name

            result, error = process_pair(matcher, pair_dir)

            if result is None:
                failed_count += 1
                print(f"  [{total_count:>3}] {pair_name}: FAILED - {error}")
                continue

            result['pair_name'] = pair_name
            result['difficulty'] = difficulty

            parts = pair_name.split('_i')
            seq_name = parts[0] if len(parts) > 1 else pair_name
            result['sequence'] = seq_name

            all_results.append(result)
            by_difficulty[difficulty].append(result)
            by_sequence[seq_name].append(result)

            print(f"  [{total_count:>3}] {pair_name}: PSNR={result['psnr']:.2f}, "
                  f"SSIM={result['ssim']:.4f}, matches={result['num_matches']}, "
                  f"inliers={result['num_inliers']}")

    elapsed = time.time() - start_time

    # ============ 打印结果 ============
    print("\n" + "=" * 70)
    print("eLoFTR Pipeline Results")
    print("=" * 70)
    print(f"Total: {total_count}, Success: {len(all_results)}, Failed: {failed_count}")
    print(f"Time: {elapsed:.1f}s ({elapsed/max(total_count,1):.1f}s/pair)")

    print("\n" + "=" * 70)
    print(f"{'Difficulty':<12} {'Count':<8} {'PSNR(mean)':<12} {'PSNR(std)':<12} "
          f"{'SSIM(mean)':<12} {'SSIM(std)':<12} {'Matches':<10}")
    print("-" * 70)

    for diff in ['easy', 'medium', 'hard', 'extreme']:
        results = by_difficulty.get(diff, [])
        if not results:
            continue
        psnrs = [r['psnr'] for r in results]
        ssims = [r['ssim'] for r in results]
        matches = [r['num_matches'] for r in results]
        print(f"{diff:<12} {len(results):<8} "
              f"{np.mean(psnrs):<12.2f} {np.std(psnrs):<12.2f} "
              f"{np.mean(ssims):<12.4f} {np.std(ssims):<12.4f} "
              f"{np.mean(matches):<10.0f}")

    if all_results:
        all_psnrs = [r['psnr'] for r in all_results]
        all_ssims = [r['ssim'] for r in all_results]
        all_matches = [r['num_matches'] for r in all_results]
        print("-" * 70)
        print(f"{'ALL':<12} {len(all_results):<8} "
              f"{np.mean(all_psnrs):<12.2f} {np.std(all_psnrs):<12.2f} "
              f"{np.mean(all_ssims):<12.4f} {np.std(all_ssims):<12.4f} "
              f"{np.mean(all_matches):<10.0f}")

    # 按序列
    print("\n" + "=" * 70)
    print(f"{'Sequence':<20} {'Count':<8} {'PSNR(mean)':<12} {'SSIM(mean)':<12}")
    print("-" * 70)
    for seq_name in sorted(by_sequence.keys()):
        results = by_sequence[seq_name]
        psnrs = [r['psnr'] for r in results]
        ssims = [r['ssim'] for r in results]
        print(f"{seq_name:<20} {len(results):<8} "
              f"{np.mean(psnrs):<12.2f} {np.mean(ssims):<12.4f}")
    print("=" * 70)

    # ============ 和 UDIS2 对比 ============
    udis2_path = Path("/root/evaluation_results.json")
    if udis2_path.exists() and all_results:
        with open(udis2_path) as f:
            udis2_data = json.load(f)

        udis2_psnr = udis2_data['summary']['mean_psnr']
        udis2_ssim = udis2_data['summary']['mean_ssim']
        eloftr_psnr = float(np.mean(all_psnrs))
        eloftr_ssim = float(np.mean(all_ssims))

        print("\n" + "=" * 70)
        print("COMPARISON: eLoFTR vs UDIS2")
        print("=" * 70)
        print(f"{'Method':<30} {'PSNR':<12} {'SSIM':<12}")
        print("-" * 70)
        print(f"{'UDIS2 (baseline)':<30} {udis2_psnr:<12.2f} {udis2_ssim:<12.4f}")
        print(f"{'eLoFTR + Stitching':<30} {eloftr_psnr:<12.2f} {eloftr_ssim:<12.4f}")
        print(f"{'Difference':<30} {eloftr_psnr - udis2_psnr:<+12.2f} {eloftr_ssim - udis2_ssim:<+12.4f}")
        print("=" * 70)

    # 保存
    save_data = {
        'method': 'eLoFTR + OpenCV Stitching',
        'summary': {
            'total_pairs': total_count,
            'success_pairs': len(all_results),
            'failed_pairs': failed_count,
            'mean_psnr': round(float(np.mean(all_psnrs)), 2) if all_results else 0,
            'mean_ssim': round(float(np.mean(all_ssims)), 4) if all_results else 0,
            'elapsed_seconds': round(elapsed, 1),
        },
        'by_difficulty': {
            diff: {
                'count': len(results),
                'mean_psnr': round(float(np.mean([r['psnr'] for r in results])), 2),
                'mean_ssim': round(float(np.mean([r['ssim'] for r in results])), 4),
            }
            for diff, results in by_difficulty.items()
        },
        'all_results': all_results,
    }

    with open(OUTPUT_LOG, 'w') as f:
        json.dump(save_data, f, indent=2)

    print(f"\nDetailed results saved to: {OUTPUT_LOG}")


if __name__ == "__main__":
    main()
