# Temporal HIL-SERL training core

Franka 光模块任务的训练核心，使用 JAX、Flax 和 Optax。代码从 `84000` 对应工程提炼，保留 SFT → 双池 SAC 的网络和训练规则。

| 文件 | 内容 |
|---|---|
| `networks.py` | 共享 ResNet10、各相机视觉投影、TCN8、Actor 和双 Critic |
| `learner.py` | SFT、SAC、温度更新、目标网络、八帧共享随机裁剪 |
| `data.py` | 轨迹读取、按回合近期性采样、32/32 双池组批 |
| `train.py` | SFT 训练及验证选优、RL 预热与更新循环 |

## 网络

三路 RGB 每帧使用同一个冻结 ResNet10，每路有独立的空间加权投影。每帧得到 `3 × 256` 维视觉特征，与 28 维 state 拼成 796 维。state 的前 21 维为固定标准化后的物理状态，后 7 维为上一有效控制步实际采用的动作。

最近八个有效控制步按旧到新排列。并行时间卷积分支的 kernel 为 `2/3/8`，各 32 通道，stride=1、padding=VALID、dilation=1。ReLU 后按通道优先展平，拼成 448 维，再经过 `Linear(448,128) → LayerNorm → ReLU`。128 维历史特征与当前帧的完整 796 维特征拼接，送入原两层 256 维、LayerNorm/tanh 的 policy MLP。

Actor 和 Critic 共享编码器。ResNet 始终冻结。SFT 更新视觉投影、TCN 和 Actor；SAC 的 Actor 梯度在视觉投影输出处停止，TCN 仍可由 Actor 更新，Critic 可更新共享视觉投影与 TCN。

## 数据

每个 `.pkl` 文件存一条完整、已准备好的轨迹，是 transition 字典组成的列表。请仅加载可信的 pickle 文件。

```python
transition = {
    "observations": {
        "state": ...,       # float32 [8, 28]，固定标准化后的 state21 + previous_action7
        "cam_high": ...,    # uint8 [8, 128, 128, 3]，RGB
        "cam_front": ...,   # 同上
        "cam_side": ...,    # 同上
    },
    "next_observations": ...,  # 与 observations 相同结构
    "actions": ...,         # float32 [7]，实际采用的归一化关节增量
    "rewards": ...,         # 标量
    "masks": ...,           # 终止为 0；可继续 bootstrap 的转移为 1
}
```

观测窗口和 state 标准化在准备训练数据时完成。所有划分使用训练集拟合的同一组统计，验证按整条轨迹划分。窗口由有效控制步构成，首帧左补；普通暂停保留历史，真实 RESET 或故障重建历史。训练读取该项目已有的转换后轨迹格式。

## 训练

Python 3.10+。本次验证使用 JAX 0.4.35、Flax 0.10.2、Optax 0.2.4。

```bash
pip install jax==0.4.35 flax==0.10.2 optax==0.2.4 numpy

python train.py sft \
  --train /path/to/selected/train \
  --validation /path/to/selected/validation \
  --backbone /path/to/resnet10_params.pkl \
  --output /path/to/output/sft.msgpack

python train.py rl \
  --online /path/to/online/buffer \
  --expert /path/to/selected/train \
  --interventions /path/to/online/demo_buffer \
  --sft /path/to/output/sft.msgpack \
  --steps 10000 \
  --output /path/to/output/rl.msgpack
```

ResNet10 的 ImageNet 初始化文件由使用者提供，采用 SERL 的参数 pickle 格式。目录中的轨迹和输出模型均由使用者提供或训练生成。安装命令选择 CPU 版 JAX；GPU 训练时请使用适配本机 CUDA 的 JAX 安装。

SFT 使用动作负对数似然、Adam 3e-4、batch 32，默认最多 100 轮。按验证轨迹平均 NLL 选优，15 轮无改善停止。端点动作仅在计算 tanh 密度时裁到开区间。

RL 从 SFT 接续编码器和 Actor，重新初始化双 Critic、目标网络和优化器。在线池至少需要 100 个有效转移。每批在线池与专家池各取 32 条，回合近期性半衰期为 20。最初 1000 次只更新 Critic 头；随后每轮先做一次 Critic 更新，再做一次 Critic/Actor/温度联合更新。折扣 0.98，目标网络 Polyak 系数 0.005，初始温度 0.01，目标熵 -3.5。Critic 目标沿用原工程的 `r + γ mask min(Q_target)`。验证集独立保留，专家池只使用训练划分和人工纠正数据。

训练入口读取已保存的数据快照。实时数据接入可调用 `Replay` 组批和 `sac_step`。RL 输出保存训练参数、目标参数、优化器及随机数状态。权重参数树在精简时重新组织，SFT 和 RL 之间使用本目录生成的训练文件。

本次已用 CPU 合成小批次验证原版 ResNet 输出一致性、TCN 展平、时序一致裁剪、SFT 梯度、预热冻结及 SAC 联合更新，并跑通两个命令行训练入口。真实数据上的收敛和任务成功率需要另行训练评估。

## 来源

基于项目冻结提交 `0e0f17a0c00524a7de212b9b0ee0af110cc504c2` 的训练部分重组，保留 [HIL-SERL](https://github.com/rail-berkeley/hil-serl) 的 Apache-2.0 许可。该目录的改动包括固定模型结构、集中共享编码器、合并训练函数及移除硬件运行依赖。许可和来源见 `LICENSE`、`NOTICE`。
