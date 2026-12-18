# Zotero「CV」子分类：顶会/顶刊补充文献清单

> 检索日期：2026-12-14  
> 数据来源：Crossref（按期刊 ISSN / 会议名限定检索）、CVF/ECVA/NeurIPS/ICLR 官方页面、arXiv API。  
> 下表中每条论文的出处和 DOI 都已通过 Crossref 或官方页面核对；已排除 Zotero 中现有的条目。  
> 级别标注：**[A]** = CCF-A（CVPR/ICCV/NeurIPS/ICML/AAAI/IJCAI/ACM MM/TPAMI/IJCV/TIP）；**[ECCV]** **[ICLR]** = 公认顶会；**[B]** = CCF-B（TNNLS/TCSVT/TMM/PR）；**[领域顶刊]** = 工业/能源方向的权威期刊（IEEE TII、TIE，MSSP，Applied Energy，Renewable Energy，AEI，ISPRS 等）；**[领域期刊]** = 主流但次一级（TIM、EAAI、Wind Energy、SHM 等）。

---

## 0. Zotero 中现有 arXiv 条目已正式发表（建议更新元数据）

| 现有条目 | 正式出处 | DOI / 链接 |
|---|---|---|
| Salience DETR | CVPR 2024 [A] | 10.1109/CVPR52733.2024.01664 |
| DQ-DETR | ECCV 2024 [ECCV] | https://mlanthology.org/eccv/2024/huang2024eccv-dqdetr |
| ESOD: Efficient Small Object Detection on High-Resolution Images | IEEE TIP 2025 [A] | 10.1109/TIP.2024.3501853 |
| Small Object Detection via Coarse-to-fine Proposal Generation and Imitation Learning (CFINet) | ICCV 2023 [A] | 10.1109/ICCV51070.2023.00581 |
| Uncertainty-Aware Gradient Stabilization for Small Object Detection | ICCV 2025 [A] | 10.1109/ICCV51701.2025.00787 |
| Oriented Tiny Object Detection: A Dataset, Benchmark, and Dynamic Unbiased Learning | IEEE TPAMI 2026 [A] | 10.1109/TPAMI.2025.3634161 |
| Boltzmann Attention Sampling for Image Analysis with Small Objects | CVPR 2025 [A] | 10.1109/CVPR52734.2025.02417 |
| SET: Spectral Enhancement for Tiny Object Detection | CVPR 2025 [A] | 10.1109/CVPR52734.2025.00444 |
| Feature Information Driven Position Gaussian Distribution Estimation for Tiny Object Detection | CVPR 2025 [A] | 10.1109/CVPR52734.2025.02828 |
| DM-EFS | ICCV 2025 [A] | 10.1109/ICCV51701.2025.02278 |
| FS-DETR | ICCV 2023 [A] | 10.1109/ICCV51070.2023.01083 |
| SMILe | ECCV 2024 [ECCV] | 10.1007/978-3-031-73411-3_20 |
| Fine-Grained Prototypes Distillation for FSOD | AAAI 2024 [A] | 10.1609/aaai.v38i6.28399 |
| Cross-Domain FSOD via Enhanced Open-Set Object Detector (CD-ViTO) | ECCV 2024 [ECCV] | 10.1007/978-3-031-73636-0_15 |
| Multi-Modal FSOD with Meta-Learning-Based Cross-Modal Prompting | IJCV 2026 [A] | 10.1007/s11263-025-02592-3 |
| Multi-Perspective Data Augmentation for FSOD | ICLR 2025 [ICLR] | https://iclr.cc/virtual/2025/poster/28258 |
| When Pixel Difference Patterns Meet ViT: PiDiViT | ICCV 2025 [A] | 10.1109/ICCV51701.2025.02253 |
| Remedying Target-Domain Astigmatism for CD-FSOD | CVPR 2026 [A] | CVF open access（CVPR2026） |
| A Closer Look at CD-FSOD: Fine-Tuning Matters… | 可能是 CVPR 2026（CVF 站点上有其 CVPR 2026 补充材料，引用前请核实） | arXiv 2603.28182 |

未能确认正式出处的条目：BDNet、FSOD-VFM、Reviving the Discarded High-Resolution Feature…（arXiv 2611.07994）。

---

## 1. 风机缺陷检测

风机叶片检测的论文主要发在能源和工业类期刊上，CV 顶会中几乎没有。下面先列视觉方法，非视觉方法只作简短补充。

### 1.1 综述与系统性工作
| 论文 | 出处 | DOI |
|---|---|---|
| Review of state-of-the-art surface defect detection on wind turbine blades through aerial imagery: Challenges and recommendations | EAAI 2025 [领域期刊] | 10.1016/j.engappai.2024.109970 |
| AQUADA: Automated quantification of damages in composite wind turbine blades for LCOE reduction | Wind Energy 2020 [领域期刊] | 10.1002/we.2587 |
| Study on crack monitoring method of wind turbine blade based on AI model: Integration of classification, detection, segmentation and fault level evaluation | Renewable Energy 2024 [领域顶刊] | 10.1016/j.renene.2024.120152 |
| Digital twin of wind turbine surface damage detection based on deep learning-aided drone inspection | Renewable Energy 2025 [领域顶刊] | 10.1016/j.renene.2024.122332 |

### 1.2 可见光/无人机图像的叶片缺陷检测
| 论文 | 出处 | DOI |
|---|---|---|
| Image recognition of wind turbine blade damage based on a deep learning model with transfer learning and an ensemble learning classifier（高被引） | Renewable Energy 2021 [领域顶刊] | 10.1016/j.renene.2020.08.125 |
| Research on crack detection method of wind turbine blade based on a deep learning method | Applied Energy 2022 [领域顶刊] | 10.1016/j.apenergy.2022.120241 |
| Defect detection of the surface of wind turbine blades combining attention mechanism | AEI 2024 [领域顶刊] | 10.1016/j.aei.2023.102292 |
| An adaptive detection approach for multi-scale defects on wind turbine blade surface（多尺度/小缺陷） | MSSP 2024 [领域顶刊] | 10.1016/j.ymssp.2024.111592 |
| Non-uniform illumination image enhancement for surface damage detection of wind turbine blades | MSSP 2022 [领域顶刊] | 10.1016/j.ymssp.2021.108797 |
| Large-scale wind turbine blade operational condition monitoring based on UAV and improved YOLOv5 | MSSP 2025 [领域顶刊] | 10.1016/j.ymssp.2025.112386 |
| Wind turbine blade rotational condition monitoring based on RBs-YOLO deep learning model | MSSP 2025 [领域顶刊] | 10.1016/j.ymssp.2025.112641 |
| Towards accurate image stitching for drone-based wind turbine blade inspection | Renewable Energy 2023 [领域顶刊] | 10.1016/j.renene.2022.12.063 |
| Wind turbine blade breakage detection based on environment-adapted contrastive learning | Renewable Energy 2023 [领域顶刊] | 10.1016/j.renene.2023.119487 |
| Intelligent ice detection on wind turbine blades using semantic segmentation and class activation map | Renewable Energy 2022 [领域顶刊] | 10.1016/j.renene.2021.10.025 |
| UniIA-DET: Illumination-adaptive detection for UAV-based wind turbine inspection | Pattern Recognition 2027（在线 2026） [B] | 10.1016/j.patcog.2026.115108 |
| Accurate and robust 3D reconstruction of wind turbine blade leading edges from high-resolution images | Automation in Construction 2025 [领域顶刊] | 10.1016/j.autcon.2025.106153 |
| Lightweight algorithm based on YOLOv5 for multiple class defect detection on wind turbine blade surfaces | EAAI 2024 [领域期刊] | 10.1016/j.engappai.2024.109422 |
| Noise-resilient and lightweight: Hypergraph computation for wind turbine blade defect detection | EAAI 2026 [领域期刊] | 10.1016/j.engappai.2026.116017 |
| A training-free visual feature-based method for multi-damage localization and segmentation on wind turbine blade surfaces | EAAI 2027（在线 2026） [领域期刊] | 10.1016/j.engappai.2026.116909 |

### 1.3 标注少、无监督或半监督的叶片检测（与少样本方向交叉）
| 论文 | 出处 | DOI |
|---|---|---|
| Unsupervised Wind Turbine Blade Damage Detection With Memory-Aided Denoising Reconstruction | IEEE TII 2025 [领域顶刊] | 10.1109/TII.2024.3459612 |
| Wind turbine blade defect detection with a semi-supervised deep learning framework | EAAI 2024 [领域期刊] | 10.1016/j.engappai.2024.108908 |
| A semi-supervised collaborative distillation framework for wind turbine blade damage detection with limited labeled data | AEI 2026 [领域顶刊] | 10.1016/j.aei.2026.104991 |
| Transformer-based automated detection of wind turbine blade defects using synthetic data augmentation | EAAI 2026 [领域期刊] | 10.1016/j.engappai.2026.115228 |
| DiagAgent: An Autonomous Diagnostic Paradigm With Adaptive Workflow Orchestration and Reflection for Wind Turbine Blade Inspection（智能体方向） | IEEE TII 2026 [领域顶刊] | 10.1109/TII.2026.3745049 |

### 1.4 红外热成像与多模态
| 论文 | 出处 | DOI |
|---|---|---|
| AQUADA-DTEC: Curriculum-Learning-Based Thermographic Blade Anomaly Detection in Normal Wind Turbine Operation | IEEE TII 2026 [领域顶刊] | 10.1109/TII.2026.3678824 |
| AQUADA-UNI: A unified cascade multimodal model for thermographic wind turbine blade segmentation and damage detection | AEI 2026 [领域顶刊] | 10.1016/j.aei.2026.104387 |
| AI-based optical-thermal video data fusion for near real-time blade segmentation in normal wind turbine operation | EAAI 2024 [领域期刊] | 10.1016/j.engappai.2023.107325 |
| Thermal Inspection of Subsurface Defects in Wind Turbine Blade Segments Under the Natural Solar Condition | IEEE TIE 2024 [领域顶刊] | 10.1109/TIE.2023.3335455 |
| Deep learning-based fatigue damage segmentation of wind turbine blades under complex dynamic thermal backgrounds | SHM 2023 [领域期刊] | 10.1177/14759217231174377 |

### 1.5 补充：非视觉方法（SCADA/振动数据，供对比或写相关工作时用）
| 论文 | 出处 | DOI |
|---|---|---|
| Condition monitoring and anomaly detection of wind turbine based on cascaded and bidirectional deep learning networks | Applied Energy 2022 | 10.1016/j.apenergy.2021.117925 |
| A Novel Deep Class-Imbalanced Semisupervised Model for Wind Turbine Blade Icing Detection | IEEE TNNLS 2022 [B] | 10.1109/TNNLS.2021.3102514 |

> 此外有两篇非 A 类的 CV 会议论文：WACV 2026《Unsupervised Modular Adaptive Region Growing and RegionMix Classification for Wind Turbine Segmentation》(10.1109/WACV61042.2026.00378)，ICMR 2026《Depth-Guided Perception and Policy-Driven Adaptation for Wind Turbine Anomaly Detection》(10.1145/3805622.3810638)。

---

## 2. 少样本缺陷检测

### 2.1 通用少样本目标检测（FSOD）经典与前沿
| 论文 | 出处 | DOI / arXiv |
|---|---|---|
| Frustratingly Simple Few-Shot Object Detection (TFA) | ICML 2020 [A] | arXiv 2003.06957 |
| FSCE: Few-Shot Object Detection via Contrastive Proposal Encoding | CVPR 2021 [A] | 10.1109/CVPR46437.2021.00727 |
| DeFRCN: Decoupled Faster R-CNN for Few-Shot Object Detection | ICCV 2021 [A] | 10.1109/ICCV48922.2021.00856 |
| Generalized Few-Shot Object Detection without Forgetting | CVPR 2021 [A] | 10.1109/CVPR46437.2021.00450 |
| Semantic Relation Reasoning for Shot-Stable FSOD (SRR-FSD) | CVPR 2021 [A] | 10.1109/CVPR46437.2021.00867 |
| Dense Relation Distillation with Context-aware Aggregation for FSOD | CVPR 2021 [A] | 10.1109/CVPR46437.2021.01005 |
| Few-Shot Object Detection via Association and DIscrimination (FADI) | NeurIPS 2021 [A] | arXiv 2111.11656 |
| Few-Shot Object Detection with Fully Cross-Transformer (FCT) | CVPR 2022 [A] | 10.1109/CVPR52688.2022.00525 |
| Label, Verify, Correct: A Simple Few Shot Object Detection Method | CVPR 2022 [A] | 10.1109/CVPR52688.2022.01384 |
| Decoupling Classifier for Boosting Few-shot Object Detection and Instance Segmentation | NeurIPS 2022 [A] | arXiv 2505.14239 |
| Meta-DETR: Image-Level Few-Shot Detection with Inter-Class Correlation Exploitation | IEEE TPAMI 2022 [A] | 10.1109/TPAMI.2022.3195735 |
| DiGeo: Discriminative Geometry-Aware Learning for Generalized FSOD | CVPR 2023 [A] | 10.1109/CVPR52729.2023.00313 |
| NIFF: Alleviating Forgetting in Generalized FSOD via Neural Instance Feature Forging | CVPR 2023 [A] | 10.1109/CVPR52729.2023.02317 |
| Generating Features with Increased Crop-Related Diversity for FSOD | CVPR 2023 [A] | 10.1109/CVPR52729.2023.01888 |
| Meta-Tuning Loss Functions and Data Augmentation for FSOD | CVPR 2023 [A] | 10.1109/CVPR52729.2023.00709 |
| σ-Adaptive Decoupled Prototype for Few-Shot Object Detection | ICCV 2023 [A] | 10.1109/ICCV51070.2023.01737 |
| Few-Shot Object Detection via Variational Feature Aggregation (VFA) | AAAI 2023 [A] | 10.1609/aaai.v37i1.25153 |
| Efficient Few-Shot Object Detection via Knowledge Inheritance | IEEE TIP 2023 [A] | 10.1109/TIP.2022.3228162 |
| Category Knowledge-Guided Parameter Calibration for FSOD | IEEE TIP 2023 [A] | 10.1109/TIP.2023.3239197 |
| Few-Shot Object Detection with Foundation Models | CVPR 2024 [A] | 10.1109/CVPR52733.2024.02703 |
| FSODv2: A Deep Calibrated Few-Shot Object Detection Network | IJCV 2024 [A] | 10.1007/s11263-024-02049-z |
| Revisiting Few-Shot Object Detection with Vision-Language Models (Foundational FSOD) | NeurIPS 2024 D&B [A] | arXiv 2312.14494 |
| Rethinking Few-Shot Object Detection on a Multi-Domain Benchmark | ECCV 2022 [ECCV] | 10.1007/978-3-031-20044-1_21 |
| **综述** Few-Shot Object Detection: A Comprehensive Survey | IEEE TNNLS 2024 [B] | 10.1109/TNNLS.2023.3265051 |
| **综述** Few-shot object detection: Research advances and challenges | Information Fusion 2024 | 10.1016/j.inffus.2024.102307 |

### 2.2 跨域少样本检测（CD-FSOD，与工业场景域差异相关）
| 论文 | 出处 | DOI |
|---|---|---|
| AsyFOD: An Asymmetric Adaptation Paradigm for Few-Shot Domain Adaptive Object Detection | CVPR 2023 [A] | 10.1109/CVPR52729.2023.00318 |
| StyleProto: Style-Augmented Prototype Learning for Cross-Domain FSOD | AAAI 2026 [A] | 10.1609/aaai.v40i14.38160 |
| Cross-domain Few-shot Object Detection with Multi-modal Textual Enrichment | IJCV 2026 [A] | 10.1007/s11263-026-02839-7 |
| Few-Shot Cross-Domain Object Detection With Instance-Level Prototype-Based Meta-Learning | IEEE TCSVT 2024 [B] | 10.1109/TCSVT.2024.3395692 |

### 2.3 少样本、零样本工业缺陷与异常检测（顶会）
| 论文 | 出处 | DOI / arXiv |
|---|---|---|
| Registration based Few-Shot Anomaly Detection (RegAD) | ECCV 2022 [ECCV] | arXiv 2207.07361 |
| WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation | CVPR 2023 [A] | 10.1109/CVPR52729.2023.01878 |
| FastRecon: Few-shot Industrial Anomaly Detection via Fast Feature Reconstruction | ICCV 2023 [A] | 10.1109/ICCV51070.2023.01603 |
| PromptAD: Learning Prompts with only Normal Samples for Few-Shot Anomaly Detection | CVPR 2024 [A] | 10.1109/CVPR52733.2024.01594 |
| Toward Generalist Anomaly Detection via In-Context Residual Learning with Few-Shot Sample Prompts (InCTRL) | CVPR 2024 [A] | 10.1109/CVPR52733.2024.01688 |
| AnomalyGPT: Detecting Industrial Anomalies Using Large Vision-Language Models | AAAI 2024 [A] | 10.1609/aaai.v38i3.27963 |
| AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection | ICLR 2024 [ICLR] | arXiv 2310.18961 |
| MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring | ICLR 2024 [ICLR] | arXiv 2401.16753 |
| AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection | ECCV 2024 [ECCV] | 10.1007/978-3-031-72761-0_4 |
| FOCT: Few-shot Industrial Anomaly Detection with Foreground-aware Online Conditional Transport | ACM MM 2024 [A] | 10.1145/3664647.3680771 |
| SimCLIP: Refining Image-Text Alignment with Simple Prompts for Zero-/Few-shot Anomaly Detection | ACM MM 2024 [A] | 10.1145/3664647.3681376 |
| One-for-All Few-Shot Anomaly Detection via Instance-Induced Prompt Learning (IIPAD) | ICLR 2025 [ICLR] | https://iclr.cc/virtual/2025/poster/29190 |
| Kernel-Aware Graph Prompt Learning for Few-Shot Anomaly Detection | AAAI 2025 [A] | 10.1609/aaai.v39i7.32790 |
| UniVAD: A Training-free Unified Model for Few-shot Visual Anomaly Detection | CVPR 2025 [A] | 10.1109/CVPR52734.2025.01415 |
| AA-CLIP: Enhancing Zero-Shot Anomaly Detection via Anomaly-Aware CLIP | CVPR 2025 [A] | 10.1109/CVPR52734.2025.00447 |
| ReMP-AD: Retrieval-Enhanced Multi-Modal Prompt Fusion for Few-Shot Industrial Visual Anomaly Detection | ICCV 2025 [A] | 10.1109/ICCV51701.2025.01899 |
| FIND: Few-Shot Anomaly Inspection with Normal-Only Multi-Modal Data | ICCV 2025 [A] | 10.1109/ICCV51701.2025.02162 |
| MultiADS: Defect-Aware Supervision for Multi-Type Anomaly Detection and Segmentation in Zero-Shot Learning | ICCV 2025 [A] | 10.1109/ICCV51701.2025.02133 |
| COFT-AD: COntrastive Fine-Tuning for Few-Shot Anomaly Detection | IEEE TIP 2024 [A] | 10.1109/TIP.2024.3374048 |
| FocusPatch AD: Few-Shot Multi-Class Anomaly Detection With Unified Keywords Patch Prompts | IEEE TIP 2026 [A] | 10.1109/TIP.2025.3646861 |
| Prototypical Learning Guided Context-Aware Segmentation Network for Few-Shot Anomaly Detection | IEEE TNNLS 2025 [B] | 10.1109/TNNLS.2024.3463495 |
| HiRAD: High-Resolution Few-Shot Anomaly Detection for Cross-Scale Defect（同时涉及小缺陷） | IEEE TCSVT 2026 [B] | 10.1109/TCSVT.2026.3751506 |

### 2.4 少样本缺陷图像生成与数据增强
| 论文 | 出处 | DOI |
|---|---|---|
| Few-Shot Defect Image Generation via Defect-Aware Feature Manipulation (DFMGAN) | AAAI 2023 [A] | 10.1609/aaai.v37i1.25132 |
| AnomalyDiffusion: Few-Shot Anomaly Image Generation with Diffusion Model | AAAI 2024 [A] | 10.1609/aaai.v38i8.28696 |
| Few-Shot Anomaly-Driven Generation for Anomaly Classification and Segmentation (AnoGen) | ECCV 2024 [ECCV] | 10.1007/978-3-031-73010-8_13 |
| Dual-Interrelated Diffusion Model for Few-Shot Anomaly Image Generation (DualAnoDiff) | CVPR 2025 [A] | 10.1109/CVPR52734.2025.02832 |
| DefectFill: Realistic Defect Generation with Inpainting Diffusion Model for Visual Inspection | CVPR 2025 [A] | 10.1109/CVPR52734.2025.01744 |
| SeaS: Few-Shot Industrial Anomaly Image Generation with Separation and Sharing Fine-Tuning | ICCV 2025 [A] | 10.1109/ICCV51701.2025.02148 |
| TF²: Few-Shot Text-Free Training-Free Defect Image Generation for Industrial Anomaly Inspection | IEEE TCSVT 2024 [B] | 10.1109/TCSVT.2024.3424435 |

### 2.5 工业期刊中的少样本缺陷检测与分割
| 论文 | 出处 | DOI |
|---|---|---|
| MCF-Det: A Cross-Domain Fusion Framework for Few-Shot Blade Defect Detection（叶片缺陷，叶片类型需看原文确认） | IEEE TII 2026 | 10.1109/TII.2026.3668204 |
| Small Object Few-Shot Segmentation for Vision-Based Industrial Inspection（少样本与小目标交叉） | IEEE TII 2025 | 10.1109/TII.2025.3538070 |
| Few-Shot Defect Detection of Catheter Products via Enlarged Scale Feature Pyramid and Contrastive Proposal Memory Bank | IEEE TII 2024 | 10.1109/TII.2024.3431069 |
| Few-Shot Photovoltaic Film Defect Detection With Contextual Ensemble Language-Image Multimodal Network | IEEE TII 2025 | 10.1109/TII.2025.3563535 |
| Unseen-Material Few-Shot Defect Segmentation With Optimal Bilateral Feature Transport Network | IEEE TII 2023 | 10.1109/TII.2022.3216900 |
| MFANet: Cross-Granularity Few-Shot Seamless Steel Tubes Surface Defect Segmentation | IEEE TII 2024 | 10.1109/TII.2024.3383513 |
| RDPrompter: Reference-Defect Prompt Learning for Few-Shot Defect Segmentation Based on Visual Foundation Model | IEEE TII 2026 | 10.1109/TII.2026.3663099 |
| Hierarchical Dense Aggregation Network for Few-Shot Metal Surface Defect Segmentation | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3728632 |
| Few-Shot Strip Steel Surface Defect Segmentation via Pre-Trained VAE-Based Latent Gaussian Process Regression | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3671617 |
| Few-Shot Steel Surface Defect Detection | IEEE TIM 2022 [领域期刊] | 10.1109/TIM.2021.3128208 |
| Triplet-Graph Reasoning Network for Few-Shot Metal Generic Surface Defect Segmentation | IEEE TIM 2021 [领域期刊] | 10.1109/TIM.2021.3083561 |
| Hint-DETR: A Transfer Learning Model Based on DETR for Few-Shot Defect Detection | IEEE TIM 2025 [领域期刊] | 10.1109/TIM.2025.3568997 |
| Few-shot semantic segmentation for industrial defect recognition | Computers in Industry 2023 | 10.1016/j.compind.2023.103901 |
| Enhancing aero-engine blade few-shot anomaly detection with visual-language multi-modal models under domain shift | AEI 2026 | 10.1016/j.aei.2025.103953 |

---

## 3. 小目标缺陷检测

### 3.1 通用小目标/微小目标检测（顶会顶刊）
| 论文 | 出处 | DOI |
|---|---|---|
| QueryDet: Cascaded Sparse Query for Accelerating High-Resolution Small Object Detection | CVPR 2022 [A] | 10.1109/CVPR52688.2022.01330 |
| Interactive Multi-Class Tiny-Object Detection | CVPR 2022 [A] | 10.1109/CVPR52688.2022.01374 |
| Dynamic Coarse-to-Fine Learning for Oriented Tiny Object Detection (DCFL) | CVPR 2023 [A] | 10.1109/CVPR52729.2023.00707 |
| Adaptive Sparse Convolutional Networks with Global Context Enhancement for Faster Object Detection on Drone Images (CEASC) | CVPR 2023 [A] | 10.1109/CVPR52729.2023.01291 |
| Event-Based Tiny Object Detection: A Benchmark Dataset and Baseline | ICCV 2025 [A] | 10.1109/ICCV51701.2025.00677 |
| RFLA: Gaussian Receptive Field Based Label Assignment for Tiny Object Detection | ECCV 2022 [ECCV] | 10.1007/978-3-031-20077-9_31 |
| Visible and Clear: Finding Tiny Objects in Difference Map (SR-TOD) | ECCV 2024 [ECCV] | 10.1007/978-3-031-72643-9_1 |
| FBRT-YOLO: Faster and Better for Real-Time Aerial Image Detection | AAAI 2025 [A] | 10.1609/aaai.v39i8.32937 |
| Towards Region-Adaptive Feature Disentanglement and Enhancement for Small Object Detection | IJCAI 2025 [A] | 10.24963/ijcai.2025/78 |
| Dome-DETR: DETR with Density-Oriented Feature-Query Manipulation for Efficient Tiny Object Detection | ACM MM 2025 [A] | 10.1145/3746027.3754861 |
| DyFrDet: Towards Accurate Small Object Detection via Dynamic Frequency Suppression with Label Disambiguation | ACM MM 2026 [A] | 10.1145/3767308.3835215 |
| Visible-Thermal Tiny Object Detection: A Benchmark Dataset and Baselines (RGBT-Tiny) | IEEE TPAMI 2025 [A] | 10.1109/TPAMI.2025.3544621 |
| SMN: Signal Modulation Network for Tiny Object Detection in Remote Sensing Imagery | IEEE TIP 2026 [A] | 10.1109/TIP.2026.3719467 |
| Detecting tiny objects in aerial images: A normalized Wasserstein distance and a new benchmark (NWD) | ISPRS J. 2022 [领域顶刊] | 10.1016/j.isprsjprs.2022.06.002 |
| Tiny object detection with single point supervision | ISPRS J. 2025 [领域顶刊] | 10.1016/j.isprsjprs.2025.05.006 |
| Save the Tiny, Save the All: Hierarchical Activation Network for Tiny Object Detection | IEEE TCSVT 2024 [B] | 10.1109/TCSVT.2023.3284161 |
| Extended Feature Pyramid Network for Small Object Detection | IEEE TMM 2022 [B] | 10.1109/TMM.2021.3074273 |
| A DeNoising FPN With Transformer R-CNN for Tiny Object Detection (DNTR) | IEEE TGRS 2024 [领域顶刊] | 10.1109/TGRS.2024.3396489 |
| Infrared Small Target Detection with Scale and Location Sensitivity（红外弱小目标，可用于热成像缺陷） | CVPR 2024 [A] | 10.1109/CVPR52733.2024.01656 |
| **综述** A Survey of the Four Pillars for Small Object Detection | IEEE TSMC: Systems 2022 | 10.1109/TSMC.2020.3005231 |

### 3.2 工业小缺陷与微小缺陷检测
| 论文 | 出处 | DOI |
|---|---|---|
| Wavelet and Prototype Augmented Query-based Transformer for Pixel-level Surface Defect Detection | CVPR 2025 [A] | 10.1109/CVPR52734.2025.02222 |
| Intelligent Small Object Detection for Digital Twin in Smart Manufacturing With Industrial Cyber-Physical Systems | IEEE TII 2022 | 10.1109/TII.2021.3061419 |
| Deep-Learning-Based Small Surface Defect Detection via an Exaggerated Local Variation-Based GAN | IEEE TII 2020 | 10.1109/TII.2019.2945403 |
| MSC-AD: A Multiscene Unsupervised Anomaly Detection Dataset for Small Defect Detection of Casting Surface | IEEE TII 2024 | 10.1109/TII.2023.3341259 |
| A Fast Magnetic Flux Leakage Small Defect Detection Network | IEEE TII 2023 | 10.1109/TII.2023.3280950 |
| MFF-SDD: Bidirectional Guidance and Multiscale Multimodal Fusion for Small Defect Detection in Industrial Films | IEEE TII 2025 | 10.1109/TII.2025.3606880 |
| MFC-YOLO: Multidirectional Feature Collaboration for Improving Small Industrial Defect Detection | IEEE TII 2026 | 10.1109/TII.2026.3728549 |
| Residual shape adaptive dense-nested Unet for metal surface tiny defect inspection | Pattern Recognition 2024 [B] | 10.1016/j.patcog.2023.110073 |
| SES-Net: Semantic-edge synergistic network for industrial small defect detection | Pattern Recognition 2026 [B] | 10.1016/j.patcog.2026.114067 |
| Bio-inspired dual-stream spatio-temporal fusion network for small defect detection on complex textures | Pattern Recognition 2026 [B] | 10.1016/j.patcog.2026.113798 |
| Geometric spatial constraints network for slender and tiny surface defect detection | AEI 2025 [领域顶刊] | 10.1016/j.aei.2025.103138 |
| A Small-Sized Object Detection Oriented Multi-Scale Feature Fusion Approach With Application to Defect Detection（高被引） | IEEE TIM 2022 [领域期刊] | 10.1109/TIM.2022.3153997 |
| ES-Net: Efficient Scale-Aware Network for Tiny Defect Detection | IEEE TIM 2022 [领域期刊] | 10.1109/TIM.2022.3168897 |
| Tiny Defect Detection in High-Resolution Aero-Engine Blade Images via a Coarse-to-Fine Framework（叶片、高分辨率图像） | IEEE TIM 2021 [领域期刊] | 10.1109/TIM.2021.3062175 |
| EMRA-Net: Tiny and Low-Contrast Surface Defect Detection | IEEE TIM 2022 [领域期刊] | 10.1109/TIM.2022.3151926 |
| Micro-defect Varifocal Network: turbine blade surface micro-defect detection | EAAI 2024 [领域期刊] | 10.1016/j.engappai.2024.108075 |

### 3.3 缺陷检测数据集与基准（三个方向通用）
| 论文 | 出处 | DOI |
|---|---|---|
| Real-IAD: A Real-World Multi-View Dataset for Benchmarking Versatile Industrial Anomaly Detection | CVPR 2024 [A] | 10.1109/CVPR52733.2024.02159 |
| Defect Spectrum: A Granular Look of Large-Scale Defect Datasets with Rich Semantics | ECCV 2024 [ECCV] | 10.1007/978-3-031-72667-5_11 |
| SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation (VisA) | ECCV 2022 [ECCV] | 10.1007/978-3-031-20056-4_23 |
| Kaputt: A Large-Scale Dataset for Visual Defect Detection | ICCV 2025 [A] | 10.1109/ICCV51701.2025.02245 |
| Towards Total Recall in Industrial Anomaly Detection (PatchCore) | CVPR 2022 [A] | 10.1109/CVPR52688.2022.01392 |

---

## 附：Zotero 批量导入用的标识符

在 Zotero 中先选中对应子分类，再点工具栏的魔术棒（Add Item by Identifier），把下面一组粘贴进去即可批量导入。

**风机缺陷检测**
```
10.1016/j.engappai.2024.109970
10.1002/we.2587
10.1016/j.renene.2024.120152
10.1016/j.renene.2024.122332
10.1016/j.renene.2020.08.125
10.1016/j.apenergy.2022.120241
10.1016/j.aei.2023.102292
10.1016/j.ymssp.2024.111592
10.1016/j.ymssp.2021.108797
10.1016/j.ymssp.2025.112386
10.1016/j.ymssp.2025.112641
10.1016/j.renene.2022.12.063
10.1016/j.renene.2023.119487
10.1016/j.renene.2021.10.025
10.1016/j.patcog.2026.115108
10.1016/j.autcon.2025.106153
10.1016/j.engappai.2024.109422
10.1016/j.engappai.2026.116017
10.1016/j.engappai.2026.116909
10.1109/TII.2024.3459612
10.1016/j.engappai.2024.108908
10.1016/j.aei.2026.104991
10.1016/j.engappai.2026.115228
10.1109/TII.2026.3745049
10.1109/TII.2026.3678824
10.1016/j.aei.2026.104387
10.1016/j.engappai.2023.107325
10.1109/TIE.2023.3335455
10.1177/14759217231174377
```

**少样本缺陷检测**
```
arXiv:2003.06957
10.1109/CVPR46437.2021.00727
10.1109/ICCV48922.2021.00856
10.1109/CVPR46437.2021.00450
10.1109/CVPR46437.2021.00867
10.1109/CVPR46437.2021.01005
arXiv:2111.11656
10.1109/CVPR52688.2022.00525
10.1109/CVPR52688.2022.01384
arXiv:2505.14239
10.1109/TPAMI.2022.3195735
10.1109/CVPR52729.2023.00313
10.1109/CVPR52729.2023.02317
10.1109/CVPR52729.2023.01888
10.1109/CVPR52729.2023.00709
10.1109/ICCV51070.2023.01737
10.1609/aaai.v37i1.25153
10.1109/TIP.2022.3228162
10.1109/TIP.2023.3239197
10.1109/CVPR52733.2024.02703
10.1007/s11263-024-02049-z
arXiv:2312.14494
10.1007/978-3-031-20044-1_21
10.1109/TNNLS.2023.3265051
10.1016/j.inffus.2024.102307
10.1109/CVPR52729.2023.00318
10.1609/aaai.v40i14.38160
10.1007/s11263-026-02839-7
10.1109/TCSVT.2024.3395692
arXiv:2207.07361
10.1109/CVPR52729.2023.01878
10.1109/ICCV51070.2023.01603
10.1109/CVPR52733.2024.01594
10.1109/CVPR52733.2024.01688
10.1609/aaai.v38i3.27963
arXiv:2310.18961
arXiv:2401.16753
10.1007/978-3-031-72761-0_4
10.1145/3664647.3680771
10.1145/3664647.3681376
10.1609/aaai.v39i7.32790
10.1109/CVPR52734.2025.01415
10.1109/CVPR52734.2025.00447
10.1109/ICCV51701.2025.01899
10.1109/ICCV51701.2025.02162
10.1109/ICCV51701.2025.02133
10.1109/TIP.2024.3374048
10.1109/TIP.2025.3646861
10.1109/TNNLS.2024.3463495
10.1109/TCSVT.2026.3751506
10.1609/aaai.v37i1.25132
10.1609/aaai.v38i8.28696
10.1007/978-3-031-73010-8_13
10.1109/CVPR52734.2025.02832
10.1109/CVPR52734.2025.01744
10.1109/ICCV51701.2025.02148
10.1109/TCSVT.2024.3424435
10.1109/TII.2026.3668204
10.1109/TII.2025.3538070
10.1109/TII.2024.3431069
10.1109/TII.2025.3563535
10.1109/TII.2022.3216900
10.1109/TII.2024.3383513
10.1109/TII.2026.3663099
10.1109/TIP.2026.3728632
10.1109/TIP.2026.3671617
10.1109/TIM.2021.3128208
10.1109/TIM.2021.3083561
10.1109/TIM.2025.3568997
10.1016/j.compind.2023.103901
10.1016/j.aei.2025.103953
```
（IIPAD〔ICLR 2025〕没有 DOI 和 arXiv 编号，需要从 ICLR 页面手动添加。）

**小目标缺陷检测**
```
10.1109/CVPR52688.2022.01330
10.1109/CVPR52688.2022.01374
10.1109/CVPR52729.2023.00707
10.1109/CVPR52729.2023.01291
10.1109/ICCV51701.2025.00677
10.1007/978-3-031-20077-9_31
10.1007/978-3-031-72643-9_1
10.1609/aaai.v39i8.32937
10.24963/ijcai.2025/78
10.1145/3746027.3754861
10.1145/3767308.3835215
10.1109/TPAMI.2025.3544621
10.1109/TIP.2026.3719467
10.1016/j.isprsjprs.2022.06.002
10.1016/j.isprsjprs.2025.05.006
10.1109/TCSVT.2023.3284161
10.1109/TMM.2021.3074273
10.1109/TGRS.2024.3396489
10.1109/CVPR52733.2024.01656
10.1109/TSMC.2020.3005231
10.1109/CVPR52734.2025.02222
10.1109/TII.2021.3061419
10.1109/TII.2019.2945403
10.1109/TII.2023.3341259
10.1109/TII.2023.3280950
10.1109/TII.2025.3606880
10.1109/TII.2026.3728549
10.1016/j.patcog.2023.110073
10.1016/j.patcog.2026.114067
10.1016/j.patcog.2026.113798
10.1016/j.aei.2025.103138
10.1109/TIM.2022.3153997
10.1109/TIM.2022.3168897
10.1109/TIM.2021.3062175
10.1109/TIM.2022.3151926
10.1016/j.engappai.2024.108075
10.1109/CVPR52733.2024.02159
10.1007/978-3-031-72667-5_11
10.1007/978-3-031-20056-4_23
10.1109/ICCV51701.2025.02245
10.1109/CVPR52688.2022.01392
```
