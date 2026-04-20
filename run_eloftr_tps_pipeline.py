import cv2
import numpy as np
import torch
import time
import json
import sys
from copy import deepcopy
from pathlib import Path

try:
    from src.loftr import LoFTR, full_default_cfg, reparameter
except ImportError:
    print("错误：请确保在 /root/EfficientLoFTR 目录下运行此脚本。")
    sys.exit(1)

# ============ 配置 ============
PILOT_ROOT = Path("/autodl-fs/data/pilot_pairs")
WEIGHTS_PATH = Path("/root/EfficientLoFTR/weights/eloftr_outdoor.ckpt")
OUTPUT_LOG = Path("/root/eloftr_tps_results.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

C1 = (0.01 * 255)**2
C2 = (0.03 * 255)**2
MIN_INLIERS = 10  # TPS 需要稍微多一点点来稳定网格
CONF_THRESHOLD = 0.3 
MAX_MATCH_SIZE = 1216 

# ============ 图像与匹配模块 ============

def apply_clahe(img):
    if img is None: return None
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

def init_eloftr():
    print("Initializing eLoFTR + TPS (Non-rigid) Pipeline...")
    _default_cfg = deepcopy(full_default_cfg)
    _default_cfg['mp'] = False 
    matcher = LoFTR(config=_default_cfg)
    state_dict = torch.load(str(WEIGHTS_PATH), map_location='cpu', weights_only=False)['state_dict']
    matcher.load_state_dict(state_dict, strict=True)
    matcher = matcher.to(DEVICE).eval()
    return matcher

def match_with_eloftr(matcher, gray1, gray2):
    h, w = gray1.shape
    scale = min(MAX_MATCH_SIZE / max(h, w), 1.0)
    th, tw = max(32, (int(h * scale) // 32) * 32), max(32, (int(w * scale) // 32) * 32)
    g1_res, g2_res = cv2.resize(gray1, (tw, th)), cv2.resize(gray2, (tw, th))
    
    t1 = torch.from_numpy(g1_res).float()[None, None].to(DEVICE) / 255.0
    t2 = torch.from_numpy(g2_res).float()[None, None].to(DEVICE) / 255.0
    
    with torch.no_grad():
        input_dict = {"image0": t1, "image1": t2}
        matcher(input_dict)
        
    mkpts0, mkpts1 = input_dict["mkpts0_f"].cpu().numpy(), input_dict["mkpts1_f"].cpu().numpy()
    mconf = input_dict["mconf"].cpu().numpy()
    
    mkpts0[:, 0] *= (w / tw); mkpts0[:, 1] *= (h / th)
    mkpts1[:, 0] *= (w / tw); mkpts1[:, 1] *= (h / th)
    
    del input_dict, t1, t2
    torch.cuda.empty_cache()
    return mkpts0, mkpts1, mconf

# ============ 核心创新：粗到精 TPS 形变 ============

def tps_warp_and_create_masks(img1, img2, pts0, pts1, H):
    """
    结合全局 Homography(粗) 和 局部 TPS(精) 进行非刚性图像配准
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # 1. (粗) 用 H 确定画板大小
    corners2 = np.array([[0,0], [w2,0], [w2,h2], [0,h2]], dtype=np.float32).reshape(-1, 1, 2)
    warped_corners2 = cv2.perspectiveTransform(corners2, H)
    all_pts = np.concatenate([np.array([[0,0],[w1,0],[w1,h1],[0,h1]], dtype=np.float32), warped_corners2.reshape(-1, 2)], axis=0)
    
    xmin, ymin = np.floor(all_pts.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(all_pts.max(axis=0)).astype(int)
    trans = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    canvas_w, canvas_h = xmax - xmin, ymax - ymin
    
    # 将 img1 画到画板上
    w1_out = cv2.warpPerspective(img1, trans, (canvas_w, canvas_h))
    m1 = cv2.warpPerspective(np.ones((h1, w1), dtype=np.uint8)*255, trans, (canvas_w, canvas_h))
    
    # 2. (精) 准备 TPS 控制点
    # 为了防止非重叠区域撕裂，我们将 4 个角的 H 映射点也加入控制点 (强迫边缘服从全局 H)
    corners2_flat = corners2.reshape(-1, 2)
    corners2_canvas = cv2.perspectiveTransform(corners2, trans @ H).reshape(-1, 2)
    pts0_canvas = cv2.perspectiveTransform(pts0.reshape(-1, 1, 2), trans).reshape(-1, 2)
    
    # 组合控制点
    # target_pts: 画板上的目标位置 (形变后应该在的地方)
    # source_pts: img2 上的原始位置
    target_pts = np.vstack([pts0_canvas, corners2_canvas]).astype(np.float32).reshape(1, -1, 2)
    source_pts = np.vstack([pts1, corners2_flat]).astype(np.float32).reshape(1, -1, 2)
    
    # 3. 拟合并应用 TPS
    tps = cv2.createThinPlateSplineShapeTransformer()
    # 适度正则化，防止局部过拟合导致水波纹扭曲
    try:
        tps.setRegularizationParameter(0.5) 
    except:
        pass
        
    matches = [cv2.DMatch(i, i, 0) for i in range(target_pts.shape[1])]
    tps.estimateTransformation(target_pts, source_pts, matches) # 反向映射：Canvas -> img2
    
    # 创建画板网格并应用映射
    X, Y = np.meshgrid(np.arange(canvas_w), np.arange(canvas_h))
    grid = np.column_stack([X.ravel(), Y.ravel()]).astype(np.float32).reshape(1, -1, 2)
    
    _, grid_mapped = tps.applyTransformation(grid)
    grid_mapped = grid_mapped.reshape(canvas_h, canvas_w, 2)
    
    # 4. 根据映射关系执行非刚性重采样
    map_x, map_y = grid_mapped[:, :, 0], grid_mapped[:, :, 1]
    w2_out = cv2.remap(img2, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    m2 = cv2.remap(np.ones((h2, w2), dtype=np.uint8)*255, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    return w1_out, w2_out, m1, m2

# ============ 评测模块 ============

def compute_strict_metrics(w1, w2, overlap_mask):
    valid = overlap_mask > 127
    if valid.sum() < 100: return 0.0, 0.0
    
    mse = np.mean((w1[valid].astype(np.float64) - w2[valid].astype(np.float64))**2)
    psnr = 100.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)
    
    g1, g2 = cv2.cvtColor(w1, cv2.COLOR_BGR2GRAY).astype(np.float64), cv2.cvtColor(w2, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mu1, mu2 = cv2.GaussianBlur(g1, (11, 11), 1.5), cv2.GaussianBlur(g2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2
    
    sigma1_sq = cv2.GaussianBlur(g1*g1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(g2*g2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(g1*g2, (11, 11), 1.5) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    ssim = np.clip(np.mean(ssim_map[valid]), 0, 1)
    
    return float(psnr), float(ssim)

def process_pair(matcher, pair_dir):
    img1, img2 = cv2.imread(str(pair_dir / "input1.jpg")), cv2.imread(str(pair_dir / "input2.jpg"))
    if img1 is None or img2 is None: return None, "Read Error"
    
    i1_en, i2_en = apply_clahe(img1), apply_clahe(img2)
    g1, g2 = cv2.cvtColor(i1_en, cv2.COLOR_BGR2GRAY), cv2.cvtColor(i2_en, cv2.COLOR_BGR2GRAY)
    
    try:
        pts0, pts1, conf = match_with_eloftr(matcher, g1, g2)
    except Exception as e: return None, str(e)
    
    mask = conf > CONF_THRESHOLD
    p0, p1 = pts0[mask], pts1[mask]
    if len(p0) < MIN_INLIERS: return None, "Low Inliers"
    
    # 先算全局 Homography
    H, inlier_mask = cv2.findHomography(p1, p0, cv2.RANSAC, 5.0)
    if H is None: return None, "H failed"
    
    # 提取绝对内点用于 TPS 拟合
    inlier_mask = inlier_mask.ravel().astype(bool)
    inlier_p0, inlier_p1 = p0[inlier_mask], p1[inlier_mask]
    
    # 执行 Coarse-to-Fine TPS 变形
    w1, w2, m1, m2 = tps_warp_and_create_masks(img1, img2, inlier_p0, inlier_p1, H)
    overlap = cv2.bitwise_and(m1, m2)
    
    psnr, ssim = compute_strict_metrics(w1, w2, overlap)
    
    res = (w1.astype(float)*0.5 + w2.astype(float)*0.5).astype(np.uint8)
    cv2.imwrite(str(pair_dir / "eloftr_tps_stitched.jpg"), res)
    return {'psnr': round(psnr, 2), 'ssim': round(ssim, 4)}, None

def main():
    matcher = init_eloftr()
    results = []
    for diff in ['easy', 'medium', 'hard', 'extreme']:
        d_path = PILOT_ROOT / diff
        if not d_path.exists(): continue
        dirs = sorted([d for d in d_path.iterdir() if d.is_dir()])
        print(f"\nProcessing {diff}...")
        for p_dir in dirs:
            res, err = process_pair(matcher, p_dir)
            if res:
                res['name'] = p_dir.name; results.append(res)
                print(f"  [OK] {res['name']}: PSNR={res['psnr']}, SSIM={res['ssim']}")
            else:
                print(f"  [FAIL] {p_dir.name}: {err}")
    
    if results:
        m_psnr, m_ssim = np.mean([r['psnr'] for r in results]), np.mean([r['ssim'] for r in results])
        print(f"\n TPS 最终突破: PSNR={m_psnr:.2f}, SSIM={m_ssim:.4f}")
        with open(OUTPUT_LOG, 'w') as f: json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()