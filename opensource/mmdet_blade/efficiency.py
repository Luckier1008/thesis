from models import ROOT,NAMES
from statistics import median
import json,math
folder=ROOT/'reports/efficiency'
summary=[];measurements=[]
for k,name in NAMES.items():
 p=ROOT/'runs'/k/'benchmark.json'
 partial=not p.exists()
 if partial:p=folder/k/'benchmark.json'
 m=json.loads(p.read_text())
 assert len(m['forward_runs_ms'])==len(m['end_to_end_runs_ms'])==3
 assert median(m['forward_runs_ms'])==m['ms'] and median(m['end_to_end_runs_ms'])==m['e2e_ms']
 assert math.isclose(1000/m['ms'],m['fps']) and m['params_M']<=m['all_params_M']
 if partial:name+='*'
 if k=='yolo26s':base=m
 summary.append((m['ms'],f"| {name} | {m['all_params_M']:.2f} | {m['params_M']:.2f} | {m['ms']:.2f} | {m['e2e_ms']:.2f} | {m['fps']:.1f} | {m['ms']/base['ms']:.2f}× |"))
 measurements.append((m['ms'],f"| {name} | "+' | '.join(f'{x:.3f}' for x in m['forward_runs_ms']+m['end_to_end_runs_ms'])+f" | {m['torch']} |"))
lines=['# 叶片缺陷检测模型的参数量与单图耗时','','RTX 5070，1024 × 1024，FP32，关闭 TF32，batch size 1。按前向耗时从短到长排列。参数量单位为百万，时间单位为毫秒。','','| 模型 | 全部参数 (M) | 推理参数 (M) | 前向 (ms) | 端到端 (ms) | 前向 FPS | 前向耗时 / YOLO26s |','|---|---:|---:|---:|---:|---:|---:|',*[r for _,r in sorted(summary)],'','- 星号表示训练中断。RetinaNet 使用第 9 轮最佳权重，FCOS 使用第 42 轮最佳权重，两者仅补测效率。','- 全部参数统计载入模型的全部参数。推理参数按前向调用模块去重估算，直接读取的权重可能漏计。','- 前向使用随机输入张量，两阶段网络包含候选框筛选。端到端从同一张已解码的 1024 方形验证图开始，包含预处理、推理、后处理和结果回传。','- 各轮预热 50 次后计时 300 次，用三轮平均耗时的中位数汇总。前向 FPS = 1000 / 前向毫秒数。各框架使用独立环境。','','## 各轮单图平均耗时（ms）','','| 模型 | 前向 1 | 前向 2 | 前向 3 | 端到端 1 | 端到端 2 | 端到端 3 | PyTorch |','|---|---:|---:|---:|---:|---:|---:|---|',*[r for _,r in sorted(measurements)]]
assert len(summary)==12
(folder/'comparison.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:18]))
