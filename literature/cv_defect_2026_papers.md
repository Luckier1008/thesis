# 2026 年发表论文精选：风机缺陷 / 少样本缺陷 / 小目标缺陷

> 筛选日期：2026-12-14。本清单只收 2026 年正式发表的论文，包括 2026 年在线发表、卷期标为 2027 的期刊文章。  
> 出处核对方式：期刊论文和 ECCV/AAAI/IJCAI/ACM MM 2026 论文查 Crossref；CVPR 2026 和 NeurIPS 2026 论文查 openaccess.thecvf.com、cvpr.thecvf.com、neurips.cc 页面。所有 DOI 都已在 Crossref 上确认能查到。  
> ★ 表示建议优先阅读。级别：[A] = CCF-A；[ECCV] = 公认顶会；[B] = CCF-B；[领域顶刊] = IEEE TII、AEI、Energy 等工业/能源方向的权威期刊；[领域期刊] = EAAI、Wind Energy、SHM 等。  
> 已排除 Zotero 中现有的条目。

---

## 0. Zotero 中现有条目在 2026 年的正式出处（建议更新元数据）

| 现有条目 | 2026 正式出处 | DOI / 链接 |
|---|---|---|
| BladeYOLO: Wind Turbine Blade Defect Detection with Limited Annotations… | **IEEE TGRS 2026** | 10.1109/TGRS.2026.3717985 |
| BDNet: Bio-Inspired Dual-Backbone Small Object Detection Network | **CVPR 2026** [A] | openaccess.thecvf.com（CVPR2026，pp. 32724–32734） |
| Remedying Target-Domain Astigmatism for CD-FSOD | **CVPR 2026** [A] | openaccess.thecvf.com（CVPR2026，pp. 19580–19590） |
| A Closer Look at CD-FSOD: Fine-Tuning Matters and Parallel Decoder Helps | **CVPR 2026** [A]（已有 poster 页面，确认被收录） | cvpr.thecvf.com/virtual/2026/poster/38946 |
| Multi-Modal FSOD with Meta-Learning-Based Cross-Modal Prompting | **IJCV 2026** [A] | 10.1007/s11263-025-02592-3 |
| Oriented Tiny Object Detection: A Dataset, Benchmark, and Dynamic Unbiased Learning | **IEEE TPAMI 2026** [A] | 10.1109/TPAMI.2025.3634161 |

---

## 1. 风机缺陷检测（2026）

2026 年 CCF-A 会议上没有找到风机缺陷相关论文，代表性工作都发表在期刊上。

| | 论文 | 出处 | DOI | 看点 |
|---|---|---|---|---|
| ★ | AQUADA-DTEC: Curriculum-Learning-Based Thermographic Blade Anomaly Detection in Normal Wind Turbine Operation | IEEE TII 2026 [领域顶刊] | 10.1109/TII.2026.3678824 | 用热成像在风机运行中检测叶片异常，训练采用课程学习 |
| ★ | DiagAgent: An Autonomous Diagnostic Paradigm With Adaptive Workflow Orchestration and Reflection for Wind Turbine Blade Inspection | IEEE TII 2026 [领域顶刊] | 10.1109/TII.2026.3745049 | 用大模型智能体做叶片巡检诊断 |
| ★ | UniIA-DET: Illumination-adaptive detection for UAV-based wind turbine inspection | Pattern Recognition（2026 在线，卷期 2027） [B] | 10.1016/j.patcog.2026.115108 | 针对无人机巡检中光照变化的检测方法 |
| ★ | A semi-supervised collaborative distillation framework for wind turbine blade damage detection with limited labeled data | AEI 2026 [领域顶刊] | 10.1016/j.aei.2026.104991 | 有限标注，与少样本方向交叉 |
| ★ | A training-free visual feature-based method for multi-damage localization and segmentation on wind turbine blade surfaces | EAAI（2026 在线，卷期 2027） [领域期刊] | 10.1016/j.engappai.2026.116909 | 不需训练，适合作为少样本场景的基线 |
| | AQUADA-UNI: A super-efficient unified cascade multimodal model for thermographic wind turbine blade segmentation and damage detection | AEI 2026 [领域顶刊] | 10.1016/j.aei.2026.104387 | 热成像多模态，分割与检测一体 |
| | Joint 3D modeling and motion estimation of dynamic wind-turbine blades from monocular UAV videos | AEI 2026 [领域顶刊] | 10.1016/j.aei.2026.104954 | 用无人机单目视频做叶片三维重建 |
| | Ultra-lightweight WDDNet: A wind turbine blade damage detection model based on multi-module collaboration and adaptive pruning | Energy 2026 [领域顶刊] | 10.1016/j.energy.2026.142339 | 轻量化，可部署在边缘端 |
| | Noise-resilient and lightweight: Hypergraph computation for wind turbine blade defect detection | EAAI 2026 [领域期刊] | 10.1016/j.engappai.2026.116017 | 超图建模 |
| | Transformer-based automated detection of wind turbine blade defects using synthetic data augmentation | EAAI 2026 [领域期刊] | 10.1016/j.engappai.2026.115228 | 用合成数据扩充，与少样本方向交叉 |
| | AI-Driven Deep Learning Framework for Detecting Subtle Surface Defects on Wind Turbine Blades | Wind Energy 2026 [领域期刊] | 10.1002/we.70104 | 细微缺陷，与小目标方向交叉 |
| | Drone-Based Inspection of Wind Turbine Blades: A Comparative Study of Deep Learning Models | Wind Energy 2026 [领域期刊] | 10.1002/we.70123 | 主流检测模型的横向对比，可参考其实验设置 |
| | Wind Turbine Blade Crack Detection and Assessment in Images Using Machine Learning | Wind Energy 2026 [领域期刊] | 10.1002/we.70145 | 裂纹检测与评估 |
| | Recent advances in structural health monitoring for offshore wind turbine blades: A review of physics-based models, data-driven methods, and surface defect detection | SHM 2026 [领域期刊] | 10.1177/14759217261487750 | 2026 年综述，包含表面缺陷检测 |
| | Remote detection of internal and subsurface damage in wind turbine blades using acoustic beamforming and infrared thermography | SHM 2026 [领域期刊] | 10.1177/14759217261446879 | 声学与红外融合 |

此外有两篇 CCF-A 之外的 CV 会议论文：WACV 2026 的风机分割论文（10.1109/WACV61042.2026.00378），以及 ICMR 2026 [B] 的风机异常检测论文（10.1145/3805622.3810638）。

---

## 2. 少样本缺陷检测（2026）

### 2.1 少样本 / 跨域少样本目标检测
| | 论文 | 出处 | DOI / 链接 |
|---|---|---|---|
| ★ | AgentDet: A Shared-Blackboard Multi-Agent Framework for Zero-/Few-Shot Object Detection | CVPR 2026 [A] | openaccess.thecvf.com（CVPR2026，pp. 41626–41635） |
| ★ | Rethinking Prototype-Based Similarity Learning for Few-Shot Object Detection | ECCV 2026 [ECCV] | 10.1007/978-3-032-37435-6_30 |
| ★ | Free-Lunch Augmentation by Revisiting Diffusion-Based Data Generation for Cross-Domain Few-Shot Object Detection | ECCV 2026 [ECCV] | 10.1007/978-3-032-37467-7_11 |
| | Calibrate Before Adapt: Training-Free Pseudo-Label Calibration for Semi-supervised CD-FSOD | ECCV 2026 [ECCV] | 10.1007/978-3-032-37255-0_29 |
| | Less Is Better: Sparse Instance Learning for Cross-Domain Few-Shot Object Detection | AAAI 2026 [A] | 10.1609/aaai.v40i7.37432 |
| | StyleProto: Style-Augmented Prototype Learning for Cross-Domain FSOD | AAAI 2026 [A] | 10.1609/aaai.v40i14.38160 |
| | Cross-domain Few-shot Object Detection with Multi-modal Textual Enrichment | IJCV 2026 [A] | 10.1007/s11263-026-02839-7 |
| | DPENet: A Dual Prototype-Enhanced Network for Few-Shot Object Detection | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3678751 |
| | Learning Multi-Modal Prototypes for Cross-Domain Few-Shot Object Detection | CVPR 2026 Findings（不属于主会） | openaccess.thecvf.com（CVPR2026F） |
| | Cross-Domain Few-Shot Object Detection needs no RPN | Pattern Recognition（2026 在线，卷期 2027） [B] | 10.1016/j.patcog.2026.115170 |

### 2.2 少样本工业缺陷与异常检测
| | 论文 | 出处 | DOI / 链接 |
|---|---|---|---|
| ★ | Defect Cue-Preserved Structural Feature Refinement for Few-Shot Anomaly Detection (DCP-SFR) | CVPR 2026 [A] | openaccess.thecvf.com（CVPR2026，pp. 35607–35616） |
| ★ | FastRef: Fast Prototype Refinement for Few-shot Industrial Anomaly Detection | CVPR 2026 [A] | cvpr.thecvf.com/virtual/2026/poster/36513 |
| ★ | SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling | CVPR 2026 [A] | cvpr.thecvf.com/virtual/2026/poster/37842 |
| ★ | GATE-AD: Graph Attention Network Encoding for Few-Shot Industrial Visual Anomaly Detection | NeurIPS 2026 [A] | arXiv 2603.15300 |
| ★ | Beyond Normal References: Discriminative Few-Shot Anomaly Detection (IDEAL) | NeurIPS 2026 [A] | arXiv 2605.23231 |
| | CMDS-AD: Cross-Modal Dual-Stream Decoupling for Few-Shot Anomaly Detection | ECCV 2026 [ECCV] | 10.1007/978-3-032-37016-7_23 |
| | Defect-Aware Hybrid Prompt Optimization for Zero-Shot Multi-type Anomaly Detection and Segmentation | ECCV 2026 [ECCV] | 10.1007/978-3-032-37369-4_6 |
| | Text-Guided Prior Decoupling and Alignment for Few-Shot Surface Defect Segmentation | ACM MM 2026 [A] | 10.1145/3767308.3835703 |
| | DriftAD: Visually-Guided Text Drift for Few-Shot Industrial Anomaly Detection | ACM MM 2026 [A] | 10.1145/3767308.3835539 |
| | Commonality in Few: Few-Shot Multimodal Anomaly Detection via Hypergraph-Enhanced Memory | AAAI 2026 [A] | 10.1609/aaai.v40i9.37636 |
| | MuSc-V2: Zero-Shot Multimodal Industrial Anomaly Classification and Segmentation | IEEE TPAMI 2026 [A] | 10.1109/TPAMI.2026.3688174 |
| | ZUMA: Training-Free Zero-Shot Unified Multimodal Anomaly Detection | IEEE TPAMI 2026 [A] | 10.1109/TPAMI.2026.3658856 |
| | Hierarchical Dense Aggregation Network for Few-Shot Metal Surface Defect Segmentation | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3728632 |
| | Few-Shot Strip Steel Surface Defect Segmentation via Pre-Trained VAE-Based Latent Gaussian Process Regression | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3671617 |
| | MCF-Det: A Cross-Domain Fusion Framework for Few-Shot Blade Defect Detection（没查到摘要，不确定是风机叶片还是航空发动机叶片，请看原文） | IEEE TII 2026 [领域顶刊] | 10.1109/TII.2026.3668204 |
| | RDPrompter: Reference-Defect Prompt Learning for Few-Shot Defect Segmentation Based on Visual Foundation Model | IEEE TII 2026 [领域顶刊] | 10.1109/TII.2026.3663099 |
| | Generalizable Few-Shot Anomaly Detection With Bidirectional Visual–Textual Learning | IEEE TII 2026 [领域顶刊] | 10.1109/TII.2026.3738819 |
| | IFCN: Interactive Fore-Background Cognition Network for Cross-Domain Few-Shot Defect Segmentation | IEEE TCSVT 2026 [B] | 10.1109/TCSVT.2026.3734073 |
| | HiRAD: High-Resolution Few-Shot Anomaly Detection for Cross-Scale Defect（少样本与小缺陷交叉） | IEEE TCSVT 2026 [B] | 10.1109/TCSVT.2026.3751506 |
| | Hyperbolic Defect Feature Synthesis for Few-Shot Defect Classification（在双曲空间合成缺陷特征，做少样本缺陷分类） | CVPR 2026 [A] | openaccess.thecvf.com（CVPR2026，pp. 19602–19612） |
| | Bidirectional Multimodal Prompt Learning with Scale-Aware Training for Few-Shot Multi-Class Anomaly Detection | CVPR 2026 [A] | openaccess.thecvf.com（CVPR2026，pp. 35577–35586） |

### 2.3 少样本 / 零样本缺陷图像生成
| | 论文 | 出处 | DOI / 链接 |
|---|---|---|---|
| ★ | Towards Open-Vocabulary Industrial Defect Understanding with a Large-Scale Multimodal Dataset (IMDD-1M) | CVPR 2026 [A] | openaccess.thecvf.com（CVPR2026） |
| ★ | GroundingAnomaly: Spatially-Grounded Diffusion for Few-Shot Anomaly Synthesis | ECCV 2026 [ECCV] | 10.1007/978-3-032-36987-1_6 |
| | DeCo: Zero-Shot Industrial Anomaly Generation Through Decoupling and Recoupling | ECCV 2026 [ECCV] | 10.1007/978-3-032-37135-5_37 |
| | UniScale: Arbitrary-Scale Industrial Anomaly Generation | ECCV 2026 [ECCV] | 10.1007/978-3-032-37092-1_4 |
| | ResAnoDiff: Decoupled Residual Diffusion for Few-Shot Industrial Anomaly Generation | ACM MM 2026 [A] | 10.1145/3767308.3836187 |
| | Anomagic: Support-Driven Diffusion for Utility-Aligned Zero-Shot Anomaly Generation | IEEE TPAMI 2026 [A] | 10.1109/TPAMI.2026.3757529 |
| | "Stones From Other Hills Can Polish Jade": Zero-Shot Anomaly Synthesis via Cross-Domain Anomaly Injection | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3675432 |
| | DefectSynth: Few-Shot Defective Image Generation by Modeling Shape and Appearance | IEEE TASE 2026 | 10.1109/TASE.2026.3697519 |

---

## 3. 小目标缺陷检测（2026）

### 3.1 通用小目标 / 微小目标检测
| | 论文 | 出处 | DOI / 链接 |
|---|---|---|---|
| ★ | Slim-DETR: Real-Time Tiny Object Detection with Efficient Interaction and Gaussian Query | ECCV 2026 [ECCV] | 10.1007/978-3-032-37531-5_27 |
| ★ | FSDC-DETR: A Frequency-Spatial Domain Collaborative DETR for Small Object Detection | ECCV 2026 [ECCV] | 10.1007/978-3-032-37211-6_35 |
| ★ | Adaptive Spectrum-Aware Feature Disentangled Network for Small Object Detection | ECCV 2026 [ECCV] | 10.1007/978-3-032-37232-1_6 |
| ★ | Unc-SOD: An Uncertainty Learning Framework for Small Object Detection | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3654892 |
| ★ | HR-SemNet: A High-Resolution Network for Enhanced Small Object Detection With Local Contextual Semantics | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3654770 |
| | DyFrDet: Towards Accurate Small Object Detection via Dynamic Frequency Suppression with Label Disambiguation | ACM MM 2026 [A] | 10.1145/3767308.3835215 |
| | Visual Prototype Conditioned Focal Region Generation for UAV-Based Object Detection（用生成数据增强无人机图像中的微小目标） | CVPR 2026 [A] | openaccess.thecvf.com（CVPR2026） |
| | SMN: Signal Modulation Network for Tiny Object Detection in Remote Sensing Imagery | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3719467 |
| | Physically Guided Diffusion Framework With Neural Information Bottleneck Regulation for Robust Small Object Detection | IEEE TNNLS 2026 [B] | 10.1109/TNNLS.2026.3694604 |
| | DPAKS: Reliable DETR Guided by Prior Auxiliary Knowledge for Small Object Detection | IEEE TMM 2026 [B] | 10.1109/TMM.2026.3651021 |
| | Improved Gaussian Wasserstein Distance: A Smooth Adaptive New Metric for Remote Sensing Tiny Object Detection | IEEE TMM 2026 [B] | 10.1109/TMM.2026.3675527 |
| | DN-TOD: Robust tiny object detection amidst label noise | Pattern Recognition 2026 [B] | 10.1016/j.patcog.2026.113448 |
| | MicroDETR: DETR with frequency-spatial aware and cross-scale fusion for tiny object detection | Pattern Recognition 2026 [B] | 10.1016/j.patcog.2026.113747 |
| | DyFCLT: Dynamic Frequency-Decoupled Cross-Modal Learning Transformer for Multimodal Tiny Object Detection（多模态微小目标检测） | CVPR 2026 [A] | openaccess.thecvf.com（CVPR2026，pp. 11313–11323） |
| | Towards Persistence: Learning Topological Constraints for Event-based Small Object Detection（事件相机小目标检测） | CVPR 2026 [A] | openaccess.thecvf.com（CVPR2026，pp. 22291–22300） |
| | **综述** Small object detection across sensor modalities: A systematic literature review and unified taxonomy | Information Fusion（2026 在线，卷期 2027） | 10.1016/j.inffus.2026.104924 |

### 3.2 工业小缺陷 / 微小缺陷检测
| | 论文 | 出处 | DOI |
|---|---|---|---|
| ★ | MFC-YOLO: Multidirectional Feature Collaboration for Improving Small Industrial Defect Detection Performance | IEEE TII 2026 [领域顶刊] | 10.1109/TII.2026.3728549 |
| ★ | SES-Net: Semantic-edge synergistic network for industrial small defect detection | Pattern Recognition 2026 [B] | 10.1016/j.patcog.2026.114067 |
| ★ | Bio-inspired dual-stream spatio-temporal fusion network for small defect detection on complex textures | Pattern Recognition 2026 [B] | 10.1016/j.patcog.2026.113798 |
| | Vis2Tac: Residual feature–mediated cross-modal mapping learning framework for surface micro-defect detection | Pattern Recognition 2026 [B] | 10.1016/j.patcog.2026.113728 |
| | An incremental tiny defect detection system for industrial inspection | EAAI 2026 [领域期刊] | 10.1016/j.engappai.2026.114510 |
| | A multi-scale fusion attention network for small-object defect detection in power transmission lines | EAAI 2026 [领域期刊] | 10.1016/j.engappai.2026.115653 |

---

## 附：Zotero 批量导入（2026 精选）

在 Zotero 中选中对应子分类，点魔术棒（Add Item by Identifier），粘贴下面一组。CVPR 2026 论文没有 DOI，需要从 CVF 页面添加（推荐用 Zotero Connector）。

**风机缺陷检测**
```
10.1109/TII.2026.3678824
10.1109/TII.2026.3745049
10.1016/j.patcog.2026.115108
10.1016/j.aei.2026.104991
10.1016/j.engappai.2026.116909
10.1016/j.aei.2026.104387
10.1016/j.aei.2026.104954
10.1016/j.energy.2026.142339
10.1016/j.engappai.2026.116017
10.1016/j.engappai.2026.115228
10.1002/we.70104
10.1002/we.70123
10.1002/we.70145
10.1177/14759217261487750
10.1177/14759217261446879
```

**少样本缺陷检测**
```
10.1007/978-3-032-37435-6_30
10.1007/978-3-032-37467-7_11
10.1007/978-3-032-37255-0_29
10.1609/aaai.v40i7.37432
10.1609/aaai.v40i14.38160
10.1007/s11263-026-02839-7
10.1109/TIP.2026.3678751
10.1016/j.patcog.2026.115170
arXiv:2603.15300
arXiv:2605.23231
10.1007/978-3-032-37016-7_23
10.1007/978-3-032-37369-4_6
10.1145/3767308.3835703
10.1145/3767308.3835539
10.1609/aaai.v40i9.37636
10.1109/TPAMI.2026.3688174
10.1109/TPAMI.2026.3658856
10.1109/TIP.2026.3728632
10.1109/TIP.2026.3671617
10.1109/TII.2026.3668204
10.1109/TII.2026.3663099
10.1109/TII.2026.3738819
10.1109/TCSVT.2026.3734073
10.1109/TCSVT.2026.3751506
10.1007/978-3-032-36987-1_6
10.1007/978-3-032-37135-5_37
10.1007/978-3-032-37092-1_4
10.1145/3767308.3836187
10.1109/TPAMI.2026.3757529
10.1109/TIP.2026.3675432
10.1109/TASE.2026.3697519
```

**小目标缺陷检测**
```
10.1007/978-3-032-37531-5_27
10.1007/978-3-032-37211-6_35
10.1007/978-3-032-37232-1_6
10.1109/TIP.2026.3654892
10.1109/TIP.2026.3654770
10.1145/3767308.3835215
10.1109/TIP.2026.3719467
10.1109/TNNLS.2026.3694604
10.1109/TMM.2026.3651021
10.1109/TMM.2026.3675527
10.1016/j.patcog.2026.113448
10.1016/j.patcog.2026.113747
10.1016/j.inffus.2026.104924
10.1109/TII.2026.3728549
10.1016/j.patcog.2026.114067
10.1016/j.patcog.2026.113798
10.1016/j.patcog.2026.113728
10.1016/j.engappai.2026.114510
10.1016/j.engappai.2026.115653
```

需从 CVF 页面手动添加的 CVPR 2026 论文：AgentDet、DCP-SFR、FastRef、SubspaceAD、IMDD-1M（Open-Vocabulary Industrial Defect Understanding）、UAV 焦点区域生成、Learning Multi-Modal Prototypes for CD-FSOD（Findings）、Hyperbolic Defect Feature Synthesis、Bidirectional Multimodal Prompt Learning、DyFCLT、Towards Persistence。

> 2026-12-14 已全部导入 Zotero：本清单 76 篇论文都已放进对应子分类，并打上“2026精选”标签。上面的 DOI 列表留作备查，不用再手动导入。
