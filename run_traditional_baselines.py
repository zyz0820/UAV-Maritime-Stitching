import cv2
import numpy as np
import json
import time
from pathlib import Path

# ============ 配置 ============
PILOT_ROOT = Path("/autodl-fs/data/pilot_pairs")
OUTPUT_LOG = Path("/root/traditional_baselines_results.json")

C1 = (0.01 * 255)**2
C2 = (0.03 * 255)**2
MIN_INLIERS = 10 

# ============ 评测模块 (与 eLoFTR 保持绝对一致) ============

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

def warp_and_create_masks(img1, img2, H):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    corners2 = np.array([[0,0], [w2,0], [w2,h2], [0,h2]], dtype=np.float32).reshape(-1, 1, 2)
    warped_corners2 = cv2.perspectiveTransform(corners2, H)
    all_pts = np.concatenate([np.array([[0,0],[w1,0],[w1,h1],[0,h1]], dtype=np.float32), warped_corners2.reshape(-1, 2)], axis=0)
    
    xmin, ymin = np.floor(all_pts.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(all_pts.max(axis=0)).astype(int)
    trans = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    canvas_w, canvas_h = xmax - xmin, ymax - ymin
    
    w1_out = cv2.warpPerspective(img1, trans, (canvas_w, canvas_h))
    w2_out = cv2.warpPerspective(img2, trans @ H, (canvas_w, canvas_h))
    
    m1 = cv2.warpPerspective(np.ones((h1, w1), dtype=np.uint8)*255, trans, (canvas_w, canvas_h))
    m2 = cv2.warpPerspective(np.ones((h2, w2), dtype=np.uint8)*255, trans @ H, (canvas_w, canvas_h))
    
    return w1_out, w2_out, m1, m2

# ============ 传统特征提取与匹配 ============

def match_sift(gray1, gray2):
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return None, None
    
    # 暴力匹配 + Lowe's Ratio Test
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    
    good_matches = []
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)
                
    if len(good_matches) < MIN_INLIERS: return None, None
    
    pts0 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    pts1 = np.float32([kp2[m.trainIdx].pt for m in good_matches])
    return pts0, pts1

def match_orb(gray1, gray2):
    orb = cv2.ORB_create(nfeatures=5000)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return None, None
    
    # 汉明距离匹配 + 交叉验证
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    
    if len(matches) < MIN_INLIERS: return None, None
    
    pts0 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts1 = np.float32([kp2[m.trainIdx].pt for m in matches])
    return pts0, pts1

def process_pair(pair_dir, method="SIFT"):
    img1, img2 = cv2.imread(str(pair_dir / "input1.jpg")), cv2.imread(str(pair_dir / "input2.jpg"))
    if img1 is None or img2 is None: return None, "Read Error"
    
    gray1, gray2 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    # 特征匹配
    if method == "SIFT":
        pts0, pts1 = match_sift(gray1, gray2)
    else:
        pts0, pts1 = match_orb(gray1, gray2)
        
    if pts0 is None: return None, f"{method} found too few matches"
    
    # 计算全局单应性矩阵 (带有 RANSAC)
    H, inlier_mask = cv2.findHomography(pts1, pts0, cv2.RANSAC, 5.0)
    if H is None: return None, "H calculation failed"
    
    inliers = int(inlier_mask.sum())
    if inliers < MIN_INLIERS: return None, "Too few inliers after RANSAC"
    
    # 图像 Warp
    w1, w2, m1, m2 = warp_and_create_masks(img1, img2, H)
    overlap = cv2.bitwise_and(m1, m2)
    
    psnr, ssim = compute_strict_metrics(w1, w2, overlap)
    
    # 简单融合保存结果图
    res = (w1.astype(float)*0.5 + w2.astype(float)*0.5).astype(np.uint8)
    cv2.imwrite(str(pair_dir / f"{method.lower()}_stitched.jpg"), res)
    
    return {'psnr': round(psnr, 2), 'ssim': round(ssim, 4), 'inliers': inliers}, None

def main():
    results = {'SIFT': [], 'ORB': []}
    
    for method in ['SIFT', 'ORB']:
        print(f"\n========== Starting {method} Pipeline ==========")
        total_processed = 0
        success_count = 0
        
        for diff in ['easy', 'medium', 'hard', 'extreme']:
            d_path = PILOT_ROOT / diff
            if not d_path.exists(): continue
            dirs = sorted([d for d in d_path.iterdir() if d.is_dir()])
            
            for p_dir in dirs:
                total_processed += 1
                res, err = process_pair(p_dir, method=method)
                if res:
                    res['name'] = p_dir.name
                    res['diff'] = diff
                    results[method].append(res)
                    success_count += 1
                else:
                    # 传统的特征提取在海面上经常直接挂掉
                    pass 
                    
        if success_count > 0:
            m_psnr = np.mean([r['psnr'] for r in results[method]])
            m_ssim = np.mean([r['ssim'] for r in results[method]])
            print(f"✅ {method} 最终结果: 成功 {success_count}/{total_processed} 对, PSNR={m_psnr:.2f}, SSIM={m_ssim:.4f}")
        else:
            print(f"❌ {method} 在所有图像对上均匹配失败！")

    with open(OUTPUT_LOG, 'w') as f: json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()