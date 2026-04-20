import torch
import cv2
import numpy as np
from copy import deepcopy
from src.loftr import LoFTR, full_default_cfg, opt_default_cfg, reparameter

# 初始化模型
_default_cfg = deepcopy(full_default_cfg)
_default_cfg['mp'] = False
matcher = LoFTR(config=_default_cfg)

# 加载权重（加 weights_only=False 解决 PyTorch 2.6 的报错）
state_dict = torch.load('weights/eloftr_outdoor.ckpt', map_location='cpu', weights_only=False)['state_dict']
matcher.load_state_dict(state_dict, strict=True)
matcher = reparameter(matcher)

if torch.cuda.is_available():
    matcher = matcher.cuda()

matcher.eval()
print('eLoFTR model loaded successfully!')
print(f'Device: {next(matcher.parameters()).device}')

# 用随机图像测试
dummy1 = torch.randn(1, 1, 480, 640)
dummy2 = torch.randn(1, 1, 480, 640)
if torch.cuda.is_available():
    dummy1 = dummy1.cuda()
    dummy2 = dummy2.cuda()

with torch.no_grad():
    input_dict = {'image0': dummy1, 'image1': dummy2}
    matcher(input_dict)  # 结果写回 input_dict

# 查看 input_dict 里多了什么 key
print(f'Keys after matching: {input_dict.keys()}')
for k, v in input_dict.items():
    if hasattr(v, 'shape'):
        print(f'  {k}: shape={v.shape}, device={v.device}')
    else:
        print(f'  {k}: {type(v)}')

print('\neLoFTR is fully ready!')