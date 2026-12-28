# 叶片缺陷蒸馏实验

本机独立工作树为 `/home/cw0032/thesis-kd`。环境使用两套现有 Python 3.11
包目录，学生侧优先。使用 `setup_kd.sh` 可以重建虚拟环境，不会安装或更新原有依赖。
本地权重与数据仍在 `/home/cw0032/thesis`。不需要上传数据。

从工作树根目录执行下列命令。队列运行期间请勿手动启动另一份训练。

```bash
cd /home/cw0032/thesis-kd
blade="$PWD/jiwei_code/ultralytics/blade"
"$blade/setup_kd.sh"
"$blade/kd.sh" check_kd.py
"$blade/kd.sh" check_kd_eval.py
mkdir -p runs
nohup setsid "$blade/kd.sh" run_kd.py --batch 8 >>runs/queue.log 2>&1 </dev/null &
```

运行顺序为每个种子的 base、spatial、joint、low、high，种子依次为 0、1、2。
队列只接受一份进程。重新运行队列时跳过已有完成标记的训练与评测，
有中途权重的组从上个完整轮次恢复。Ultralytics 按 EMA 恢复训练，
数据增强的随机流可能与不中断训练不同。不要跨批量、种子或数据版本混合结果。

单组调试可指定独立输出目录，恢复时沿用全部参数并追加 `--resume`。
教师默认使用官方 RT-DETRv2-R18vd 的 blade_r3 EMA 权重，可用 `--teacher` 覆盖。

```bash
"$blade/kd.sh" train_kd.py --mode joint --seed 0 --epochs 200 --batch 8 --output runs/manual
"$blade/kd.sh" eval_kd.py --summary
```

## 核对结果

- `runs/queue.log` 记录各组的起止时间。每组的 `initial.json` 用于核对同种子的学生、
  投影和增强后首批输入哈希。`args.yaml` 中 pretrained=false 表示停用框架自动加载，
  实际由 initialize() 按层重映射本地 YOLO26s COCO 权重。对应日志为 COCO transfer。
- `runs/kd_<mode>_s<seed>/` 保存训练日志、逐轮 results.csv、训练完成标记、两份学生权重
  及全量、真实、合成三个子集的 best/last 评测。训练过程中 last.pt 仍为可恢复的包装器，
  训练结束后 best.pt 和 last.pt 都会剥离教师、投影及优化器。
- `runs/runs.csv` 是逐次明细，`summary.csv` 是均值和样本标准差，`paired.csv` 为配对差。
  `summary.md`、`curves.png` 和 `comparison.png` 随每轮完整评测更新。
- COCO 副本仅重编号 annotation id，从 1 开始。原始标签、图像 ID 和类别 ID 均不改动。
  原 ID 口径的总体 AP 在 legacy_mAP50_95 列。短边召回沿用原始多边形生成的分桶。
  阈值按全验证集同类 IoU≥0.5 一对一匹配，最多 49 个误检。分桶和子集不另调阈值。
- 只用验证集比较。教师训练数据边界依据本地配置和已有训练流程，权重文件本身不含
  逐图训练清单。冻结教师同一批次与学生共享几何视图，P3/P4 比例为 2:1。
