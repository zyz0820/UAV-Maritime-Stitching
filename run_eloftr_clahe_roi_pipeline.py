import cv2
import numpy as np
import torch
import time
import json
import sys
from copy import deepcopy
from pathlib import Path
from collections import defaultdict

# eLoFTR 的 import
try:
    from src.loftr import LoFTR, full_default_cfg, opt_default_cfg, reparameter
except ImportError:
    print("错误：无法加载 LoFTR。请确保在 /root/EfficientLoFTR 目录下运行此脚本。")
    sys.exit(1)

# ============ 配置 ============
PILOT_ROOT = Path("/autodl-fs/data/pilot_pairs")
WEIGHTS_PATH = Path("/root/EfficientLoFTR/weights/eloftr_outdoor.ckpt")
OUTPUT_LOG = Path("/root/eloftr_clahe_roi_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 严格的 SSIM 标准常数
C1 = (0.01 * 255)**2
C2 = (0.03 * 255)**2

# 匹配参数
MIN_INLIERS = 8
CONF_THRESHOLD = 0.3 
MAX_MATCH_SIZE = 1216 

# ============ 工具函数 ============

def apply_clahe(img):
    """自适应直方图均衡化"""
    if img is None: return None
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

def init_eloftr():
    print("Initializing eLoFTR + CLAHE + ROI Pipeline (Fixed Metrics)...")
    _default_cfg = deepcopy(full_default_cfg)
    _default_cfg['mp'] = False 
    matcher = LoFTR(config=_default_cfg)
    state_dict = torch.load(str(WEIGHTS_PATH), map_location='cpu', weights_only=False)['state_dict']
    matcher.load_state_dict(state_dict, strict=True)
    matcher = reparameter(matcher)
    matcher = matcher.to(DEVICE).eval()
    print(f"Model loaded on {DEVICE}")
    return matcher

def match_with_eloftr(matcher, gray1, gray2):
    h, w = gray1.shape
    scale = min(MAX_MATCH_SIZE / max(h, w), 1.0)
    th, tw = max(32, (int(h * scale) // 32) * 32), max(32, (int(w * scale) // 32) * 32)
    g1_res = cv2.resize(gray1, (tw, th))
    g2_res = cv2.resize(gray2, (tw, th))
    t1 = torch.from_numpy(g1_res).float()[None, None].to(DEVICE) / 255.0
    t2 = torch.from_numpy(g2_res).float()[None, None].to(DEVICE) / 255.0
    with torch.no_grad():
        input_dict = {"image0": t1, "image1": t2}
        matcher(input_dict)
    mkpts0, mkpts1, mconf = input_dict["mkpts0_f"].cpu().numpy(), input_dict["mkpts1_f"].cpu().numpy(), input_dict["mconf"].cpu().numpy()
    mkpts0[:, 0] *= (w / tw); mkpts0[:, 1] *= (h / th)
    mkpts1[:, 0] *= (w / tw); mkpts1[:, 1] *= (h / th)
    del input_dict, t1, t2
    torch.cuda.empty_cache()
    return mkpts0, mkpts1, mconf

def compute_strict_metrics(warp1, warp2, overlap_mask):
    """严格按照学术标准计算 PSNR 和 SSIM (0-1)"""
    # 转换为灰度 float64
    valid = overlap_mask > 127
    if valid.sum() < 100: return 0.0, 0.0
    
    # --- PSNR ---
    mse = np.mean((warp1[valid].astype(np.float64) - warp2[valid].astype(np.float64))**2)
    psnr = 100.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)
    
    # --- SSIM ---
    g1 = cv2.cvtColor(warp1, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(warp2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    
    # 关键：使用高斯加权计算局部均值和方差
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2
    
    sigma1_sq = cv2.GaussianBlur(g1*g1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(g2*g2, (11, 11), 1.5) - mu2**2
    sigma12 = cv2.GaussianBlur(g1*g2, (11, 11), 1.5) - mu1_mu2
    
    # SSIM 公式实现
    num = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = num / den
    
    # 只在有效掩码区域求均值，并强制限制在 [0, 1]
    ssim = np.mean(ssim_map[valid])
    ssim = np.clip(ssim, 0, 1)
    
    return float(psnr), float(ssim)

def warp_and_create_masks(img1, img2, H):
    h1, w1 = img1.shape[:2]; h2, w2 = img2.shape[:2]
    pts2 = np.array([[0,0],[w2,0],[w2,h2],[0,h2]], dtype=np.float32).reshape(-1,1,2)
    wrp_pts2 = cv2.perspectiveTransform(pts2, H)
    all_pts = np.concatenate([np.array([[0,0],[w1,0],[w1,h1],[0,h1]], dtype=np.float32), wrp_pts2.reshape(-1,2)], axis=0)
    xmin, ymin = np.floor(all_pts.min(axis=0)).astype(int); xmax, ymax = np.ceil(all_pts.max(axis=0)).astype(int)
    trans = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    canvas = (min(xmax-xmin, w1*3), min(ymax-ymin, h1*3))
    w1_out = cv2.warpPerspective(img1, trans, canvas)
    w2_out = cv2.warpPerspective(img2, trans @ H, canvas)
    m1 = cv2.warpPerspective(np.ones((h1,w1),dtype=np.uint8)*255, trans, canvas)
    m2 = cv2.warpPerspective(np.ones((h2,w2),dtype=np.uint8)*255, trans @ H, canvas)
    return w1_out, w2_out, m1, m2

def process_pair(matcher, pair_dir):
    img1, img2 = cv2.imread(str(pair_dir / "input1.jpg")), cv2.imread(str(pair_dir / "input2.jpg"))
    if img1 is None or img2 is None: return None, "Read Error"
    
    # 1. ROI 裁剪 (30% 顶部)
    h, w = img1.shape[:2]; roi_top = int(h * 0.3)
    img1_roi, img2_roi = img1[roi_top:, :], img2[roi_top:, :]
    
    # 2. CLAHE 增强匹配
    i1_en, i2_en = apply_clahe(img1_roi), apply_clahe(img2_roi)
    g1, g2 = cv2.cvtColor(i1_en, cv2.COLOR_BGR2GRAY), cv2.cvtColor(i2_en, cv2.COLOR_BGR2GRAY)
    
    # 3. eLoFTR 匹配
    try:
        pts0_r, pts1_r, conf = match_with_eloftr(matcher, g1, g2)
    except Exception as e: return None, str(e)
    
    # 4. 还原坐标并计算 H
    pts0, pts1 = pts0_r.copy(), pts1_r.copy()
    pts0[:, 1] += roi_top; pts1[:, 1] += roi_top
    mask = conf > CONF_THRESHOLD
    p0, p1 = pts0[mask], pts1[mask]
    if len(p0) < MIN_INLIERS: return None, "Low Inliers"
    H, inlier_mask = cv2.findHomography(p1, p0, cv2.RANSAC, 5.0)
    if H is None: return None, "H failed"
    
    # 5. Warp 与 指标计算 (使用原始全图)
    w1, w2, m1, m2 = warp_and_create_masks(img1, img2, H)
    overlap = cv2.bitwise_and(m1, m2)
    psnr, ssim = compute_strict_metrics(w1, w2, overlap)
    
    # 保存可视化结果
    res = (w1.astype(float)*0.5 + w2.astype(float)*0.5).astype(np.uint8)
    cv2.imwrite(str(pair_dir / "eloftr_clahe_roi_stitched_v2.jpg"), res)
    return {'psnr': round(psnr, 2), 'ssim': round(ssim, 4)}, None

def main():
    matcher = init_eloftr()
    results = []
    for diff in ['easy', 'medium', 'hard', 'extreme']:
        d_path = PILOT_ROOT / diff
        if not d_path.exists(): continue
        dirs = sorted([d for d in d_path.iterdir() if d.is_dir()])
        print(f"Processing {diff}...")
        for p_dir in dirs:
            res, err = process_pair(matcher, p_dir)
            if res:
                res['name'] = p_dir.name; results.append(res)
                print(f"  [OK] {res['name']}: PSNR={res['psnr']}, SSIM={res['ssim']}")
            else:
                print(f"  [FAIL] {p_dir.name}: {err}")
    if results:
        m_psnr, m_ssim = np.mean([r['psnr'] for r in results]), np.mean([r['ssim'] for r in results])
        print(f"\n✅ 修正后最终结果: PSNR={m_psnr:.2f}, SSIM={m_ssim:.4f} (均值必须 < 1)")
        with open(OUTPUT_LOG, 'w') as f: json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()