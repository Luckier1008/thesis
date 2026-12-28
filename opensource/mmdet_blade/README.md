# 风机叶片水平框检测对比实验

[验证集结果](reports/comparison.md) · [Excel](reports/comparison.xlsx) · [逐图错误分析](reports/cases/README.md) · [排队日志](logs/queue.log)

## 复现

运行目录为 `/home/cw0032/thesis/opensource/mmdet_blade`。主机使用 RTX 5070 12 GB。官方 MMDetection v3.3.0 和 MMCV v2.1.0 的提交号见 environment.lock。原始数据、旧模型及其环境仅供读取。

```bash
cd /home/cw0032/thesis/opensource/mmdet_blade
source env.sh
python check_ops.py
python status.py
```

已安装的 det-mmdet 环境使用 Python 3.11、PyTorch 2.7.1+cu128、torchvision 0.22.1、MMEngine 0.10.7 和 MMCV 2.1.0。重建时先在新环境内安装 CUDA 12.8 的 nvcc、cudart-dev 和 cccl，安装上述 PyTorch 版本和 requirements.txt 中的依赖。将两个官方仓库分别置于上级目录的 mmdetection 及本目录的 build/mmcv，再运行 bash build.sh。env.sh 限定在本实验进程中使用旧格式反序列化，仅加载校验过的官方权重及本机生成的检查点。

- python models.py 从每个官方 metafile 取得下载链接，校验文件名中的 SHA-256 前缀并保存完整摘要。
- python cache_images.py 对照 COCO 元数据核对图片尺寸，建立原始分辨率的解码缓存。configs 中的标注副本只将目标注释编号改为正整数。保留训练集的空标注背景图。
- python configure.py 展开 8 套配置。RTMDet-S 和 YOLOX-S 初始批量为 8，其他单阶段模型及 Faster R-CNN 为 4，Cascade R-CNN 和 Deformable DETR 为 2。目标累计批量为 8，最后不足整批时按实际样本训练。各模型优化器按原配置保留，学习率按标称总批量线性缩放。
- ./start.sh --probes 单卡依次验证 24 张训练图、12 张验证图及独立重载。试跑产物留在 build 下。./start.sh 自动补跑缺失的试训，然后依次正式训练、复评、生成报告。避免在正常运行期间重复启动。队列有文件锁，正式训练只从已完成验证的检查点续训。显存不足时自动减半批量。失败项目会在末尾重试。
- 后台服务用 systemctl --user status blade-mmdet.service 查看。中断且服务退出后，在本目录执行 systemd-run --user --unit=blade-mmdet --collect --working-directory="$PWD" "$PWD/launch.sh" 可续跑。该服务属于当前用户会话，关机或结束会话可能中断训练。
- bash old.sh 使用原有独立环境加载四个已有模型，对缺少结果的模型导出预测。python infer.py rtmdet 可对已完成的 RTMDet-S 重新推理，其余模型的标识见 models.py。
- python report.py 从完整预测重新计算三组指标、按类错误、跨模型差值及四组图。Excel 构建使用本机 Codex 的 Node 运行时和电子表格工具，路径见 workbook.sh。所有表只纳入正式完成独立复评的模型，试训不参与排名。

## 文件与统计口径

每个模型的 runs 子目录保留 benchmark.json、predictions.json、metrics.json 和 cases.json。新增模型还保留每轮 history.json、最佳与最近检查点及其符号链接。logs 记录标准输出。reports/metrics.csv 的比例在 0 到 1 之间，delta_vs_yolo26s.csv 中以 _pp 结尾的差值单位为百分点，其余按原单位相减。较低的延迟、计算量和错误数更优。

主结果按全量验证集 AP50–95 比较。按文件名分组时 blocky 和 slender 为原始图，cdgen、crackgen、mixgen 为含合成缺陷图。分组结果使用同一个最佳检查点。所有图片参与评测，即使一张图没有预测。没有独立测试集，不能将这些数值表述为独立测试结果。单次训练不能估计种子间波动。各框架原生验证曲线的预处理和评估实现存在差异，横向排序请使用统一复评结果。
