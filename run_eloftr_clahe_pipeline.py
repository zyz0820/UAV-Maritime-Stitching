import cv2
import numpy as np
import torch
import time
import json
import sys
from copy import deepcopy
from pathlib import Path
from collections import defaultdict

# eLoFTR 的 import（必须在 EfficientLoFTR 目录下运行）
try:
    from src.loftr import LoFTR, full_default_cfg, opt_default_cfg, reparameter
except ImportError:
    print("错误：请确保在 /root/EfficientLoFTR 目录下运行此脚本，或检查环境变量。")
    sys.exit(1)

# ============ 配置 ============
PILOT_ROOT = Path("/autodl-fs/data/pilot_pairs")
WEIGHTS_PATH = Path("/root/EfficientLoFTR/weights/eloftr_outdoor.ckpt")
OUTPUT_LOG = Path("/root/eloftr_clahe_results.json") # 注意文件名区分
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# SSIM 参数
SSIM_C1 = (0.01 * 255) ** 2
SSIM_C2 = (0.03 * 255) ** 2
SSIM_WINDOW_SIZE = 11

# 匹配参数
MIN_INLIERS = 8
CONF_THRESHOLD = 0.3 
MAX_MATCH_SIZE = 1216  # 限制匹配时的分辨率防止 OOM

# ============ 图像处理函数 ============

def apply_clahe(img):
    """自适应直方图均衡化：增强海面对比度和细节纹理"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    # clipLimit=2.0 是平衡对比度与噪声的常用值
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

# ============ eLoFTR 初始化 ============

def init_eloftr():
    print("Loading eLoFTR model...")
    _default_cfg = deepcopy(full_default_cfg)
    _default_cfg['mp'] = False 
    matcher = LoFTR(config=_default_cfg)

    state_dict = torch.load(str(WEIGHTS_PATH), map_location='cpu', weights_only=False)['state_dict']
    matcher.load_state_dict(state_dict, strict=True)
    matcher = reparameter(matcher)
    matcher = matcher.to(DEVICE).eval()
    print(f"eLoFTR loaded on {DEVICE}")
    return matcher

# ============ 核心匹配逻辑 ============

def match_with_eloftr(matcher, img1_gray, img2_gray):
    h1, w1 = img1_gray.shape
    h2, w2 = img2_gray.shape

    # 1. 动态缩放防止显存溢出 (OOM)
    scale = min(MAX_MATCH_SIZE / max(h1, w1), MAX_MATCH_SIZE / max(h2, w2), 1.0)
    target_h = max(32, (int(h1 * scale) // 32) * 32)
    target_w = max(32, (int(w1 * scale) // 32) * 32)

    img1_resized = cv2.resize(img1_gray, (target_w, target_h))
    img2_resized = cv2.resize(img2_gray, (target_w, target_h))

    t1 = torch.from_numpy(img1_resized).float()[None, None].to(DEVICE) / 255.0
    t2 = torch.from_numpy(img2_resized).float()[None, None].to(DEVICE) / 255.0

    with torch.no_grad():
        input_dict = {"image0": t1, "image1": t2}
        matcher(input_dict)

    mkpts0 = input_dict["mkpts0_f"].cpu().numpy()
    mkpts1 = input_dict["mkpts1_f"].cpu().numpy()
    mconf = input_dict["mconf"].cpu().numpy()

    # 映射回原图尺寸
    mkpts0[:, 0] *= (w1 / target_w)
    mkpts0[:, 1] *= (h1 / target_h)
    mkpts1[:, 0] *= (w2 / target_w)
    mkpts1[:, 1] *= (h2 / target_h)

    # 清理缓存
    del input_dict, t1, t2
    torch.cuda.empty_cache()

    return mkpts0, mkpts1, mconf

def estimate_homography(mkpts0, mkpts1, confidence):
    mask = confidence > CONF_THRESHOLD
    pts0, pts1 = mkpts0[mask], mkpts1[mask]
    if len(pts0) < MIN_INLIERS:
        return None, 0, len(pts0)

    H, inliers_mask = cv2.findHomography(pts1, pts0, cv2.RANSAC, 5.0)
    if H is None:
        return None, 0, len(pts0)
    
    return H, int(inliers_mask.sum()), len(pts0)

# ============ 几何变换与评测 ============

def warp_and_create_masks(img1, img2, H):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    corners2 = np.array([[0, 0], [w2, 0], [w2, h2], [0, h2]], dtype=np.float32).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners2, H)
    all_corners = np.concatenate([np.array([[0, 0], [w1, 0], [w1, h1], [0, h1]], dtype=np.float32), warped_corners.reshape(-1, 2)], axis=0)
    
    x_min, y_min = np.floor(all_corners.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(all_corners.max(axis=0)).astype(int)

    translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    H_translated = translation @ H
    
    canvas_size = (min(x_max - x_min, w1 * 3), min(y_max - y_min, h1 * 3))
    warp1 = cv2.warpPerspective(img1, translation, canvas_size)
    warp2 = cv2.warpPerspective(img2, H_translated, canvas_size)
    
    mask1 = cv2.warpPerspective(np.ones((h1, w1), dtype=np.uint8)*255, translation, canvas_size)
    mask2 = cv2.warpPerspective(np.ones((h2, w2), dtype=np.uint8)*255, H_translated, canvas_size)
    return warp1, warp2, mask1, mask2

def compute_metrics(img1, img2, mask):
    valid = mask > 127
    if valid.sum() == 0: return 0.0, 0.0
    
    # PSNR
    mse = np.mean((img1[valid].astype(np.float64) - img2[valid].astype(np.float64)) ** 2)
    psnr = 100.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    
    # SSIM (Simplified)
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mu1, mu2 = cv2.GaussianBlur(g1, (11, 11), 1.5), cv2.GaussianBlur(g2, (11, 11), 1.5)
    s12 = cv2.GaussianBlur(g1*g2, (11, 11), 1.5) - mu1*mu2
    s1_sq = cv2.GaussianBlur(g1**2, (11, 11), 1.5) - mu1**2
    s2_sq = cv2.GaussianBlur(g2**2, (11, 11), 1.5) - mu2**2
    ssim_map = ((2*mu1*mu2 + SSIM_C1)*(2*s12 + SSIM_C2)) / ((mu1**2 + mu2**2 + SSIM_C1)*(s1_sq + s2_sq + SSIM_C2))
    ssim = ssim_map[valid].mean()
    
    return float(psnr), float(ssim)

# ============ 主处理流程 ============

def process_pair(matcher, pair_dir):
    img1 = cv2.imread(str(pair_dir / "input1.jpg"))
    img2 = cv2.imread(str(pair_dir / "input2.jpg"))
    if img1 is None or img2 is None: return None, "Read error"

    # --- CLAHE 增强 (仅用于匹配) ---
    img1_en = apply_clahe(img1)
    img2_en = apply_clahe(img2)
    gray1, gray2 = cv2.cvtColor(img1_en, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img2_en, cv2.COLOR_BGR2GRAY)

    # Step 1: Matching
    try:
        mkpts0, mkpts1, conf = match_with_eloftr(matcher, gray1, gray2)
    except Exception as e: return None, str(e)

    if len(mkpts0) < MIN_INLIERS: return None, "Too few matches"

    # Step 2: Homography
    H, inliers, filtered = estimate_homography(mkpts0, mkpts1, conf)
    if H is None: return None, "H failed"

    # Step 3: Warp (使用原始 img1, img2 以保证 PSNR 真实性)
    warp1, warp2, m1, m2 = warp_and_create_masks(img1, img2, H)
    overlap = cv2.bitwise_and(m1, m2)
    if overlap.sum() / (255.0 * overlap.size) < 0.02: return None, "Small overlap"

    # Step 4: Metrics
    psnr, ssim = compute_metrics(warp1, warp2, overlap)

    # Step 5: Save
    res = (warp1.astype(float)*0.5 + warp2.astype(float)*0.5).astype(np.uint8) # 简单融合
    cv2.imwrite(str(pair_dir / "eloftr_clahe_stitched.jpg"), res)

    return {'psnr': round(psnr, 2), 'ssim': round(ssim, 4), 'num_matches': len(mkpts0), 'num_inliers': inliers}, None

def main():
    matcher = init_eloftr()
    results = []
    total = 0
    
    for diff in ['easy', 'medium', 'hard', 'extreme']:
        d_path = PILOT_ROOT / diff
        if not d_path.exists(): continue
        dirs = sorted([d for d in d_path.iterdir() if d.is_dir()])
        print(f"\nProcessing {diff}...")
        for p_dir in dirs:
            total += 1
            res, err = process_pair(matcher, p_dir)
            if res:
                res['pair_name'], res['diff'] = p_dir.name, diff
                results.append(res)
                print(f"  [{total}] {p_dir.name}: PSNR={res['psnr']}, SSIM={res['ssim']}, Inliers={res['num_inliers']}")
            else:
                print(f"  [{total}] {p_dir.name}: FAILED ({err})")

    # 简单汇总打印
    if results:
        avg_psnr = np.mean([r['psnr'] for r in results])
        avg_ssim = np.mean([r['ssim'] for r in results])
        print(f"\nFINAL AVG: PSNR={avg_psnr:.2f}, SSIM={avg_ssim:.4f}")
        with open(OUTPUT_LOG, 'w') as f: json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()