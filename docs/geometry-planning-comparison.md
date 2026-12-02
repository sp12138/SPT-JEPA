# SPT-JEPA 与 Slow SVReg 的闭环规划对照

参考为 Ren 等人的 *The Content–Geometry Tradeoff in World Models*。论文报告 PushT 上 SVReg 为 **75.0 ± 8.6%**，Slow SVReg 为 **87.3 ± 3.8%**。误差为六个独立训练种子之间的标准差。论文导航实验使用 PointMaze U-maze 与 Medium。本文的 TwoRoom 是采用公开 LeWM 环境的配对扩展。[论文表 1](https://cdn.agenticlearning.ai/25c41dcbc4b7a11e/content-geometry-tradeoff-2026.pdf#page=8)

## 单任务从零训练的主对照

| 50,000 步，每个训练种子测试 150 次 | PushT 成功率 | TwoRoom 跨房间成功率 |
|---|---:|---:|
| 论文 Slow SVReg，六个训练种子 | 87.3 ± 3.8% | 论文未报告 |
| 本地 Slow SVReg，六个训练种子 | 36.8 ± 8.8% | 83.8 ± 6.0% |
| SPT 局部观察器，996 万参数，六个训练种子 | **67.6 ± 7.1%** | **100.0 ± 0.0%** |

六个 SPT 种子的 PushT 成功数依次为 111、91、97、115、89、105，Slow SVReg 为 71、39、48、44、67、62。TwoRoom 上 SPT 六次均为 150/150，Slow SVReg 为 113、121、123、125、135、137。150 个 TwoRoom 窗口来自 60 条不同的留出轨迹。在 500 条测试轨迹中，60 条含有满足跨房间、源路径有效且起点未达标的片段，共 411 个候选窗。每条合格轨迹都先取一个窗口，再依次抽取其他未用窗口。

同案例、同训练种子配对，SPT 相对本地 Slow SVReg 的增益为 PushT **+30.8** 个百分点、TwoRoom **+16.2** 个百分点。按训练种子和物理轨迹分别重采样 4,096 次，95% 区间分别为 [+19.3, +42.4] 和 [+8.8, +24.7]。本地 Slow SVReg 比论文 PushT 数字低 50.5 个百分点。学到的模型均需重新规划；保护性诊断中的日志动作回放可在 PushT 重达 150/150 个目标，按规划器动作范围截断后仍为 150/150。随机控制为 PushT 5/150、TwoRoom 20/150。

## 旧权重迁移

将以前联合训练的 996 万参数模型固定在第 65,536 步，只更换到这里的 PushT 留出集、动作单位与规划器，三个规划种子分别成功 32/50、33/50、29/50，合计 **94/150（62.7%）**。150 个起点均未满足初始成功条件。这是一个旧训练种子的迁移结果，包含额外 TwoRoom 数据。同一旧权重在新的 TwoRoom 面板得到 149/150。

## 训练和比较口径

| 项目 | PushT | TwoRoom |
|---|---|---|
| 训练数据 | DINO-WM 原始训练划分，18,685 条、2,336,736 个原始视频帧，全部五种采样相位 | LeWM 原始发布的 10,000 条轨迹中，按固定种子 20261030 留出各 500 条测试和验证轨迹，其余 9,000 条训练 |
| 一次更新 | 32 个窗口，各含 3 帧历史和 1 帧后果，每两帧隔 5 个环境步 | 同左 |
| 训练预算 | 从零开始，单任务 50,000 次更新 | 同左 |
| 评测案例 | 原始 val 的 21 条轨迹，按 DINO-WM 实现采样起点并回放 25 步来生成目标图。按规划种子 42、43、44 各固定 50 次测试 | 从 500 条留出轨迹中选有跨房间目标、源路径有效且起点未完成的案例，目标与起点相隔 25 步 |
| 规划器 | CEM 200 个候选、30 个精英、30 轮，预测 5 帧，每次执行 1 帧即 5 个环境步，总预算 100 步。归一化动作范围 ±4 | 样本数、精英数、轮数、时域、重规划与步数预算相同，执行动作限环境的 [−1, 1] |
| 代价与成功 | 前 15 轮用末帧潜距离，后 15 轮对每步平方欧氏距离按 2 的幂加权。按 DINO-WM 模拟器判定，推杆与块的联合位置误差小于 20，块的角误差小于 20° | 每轮使用加权潜距离。按 CLEAR 的扫掠碰撞检测，须合法穿过门、到达目标侧且距目标小于 16 像素 |
| 尺度 | 小、中、大分别为 1,716,653、4,051,773、9,959,005 个总可训练参数。Slow SVReg 复现为 3,082,127 个 | 同左 |

规划只读当前/历史 RGB 和目标图，预测的输入是规划器提出的动作。训练使用 RGB 与已经执行的事实动作，不读取状态、奖励、成功标记、未来最优动作或示范策略标签。SPT 使用单样本损失，局部编码器内部对 224px 源图做面积下采样至 64px。对照的五块 ResNet 使用 224px，Slow SVReg 按其定义保留跨样本方差项。两种方法接收相同样本，优化器、编码器和目标保留各自的配方。参数量、更新步数和输入轨迹分别报告。

论文公开了训练及规划预算和代价形式。作者的确切测试起点、CEM 代价切换轮次和完整运行配置未能从其发布材料核实。在这些细节上，本实验固定 DINO-WM 上游的目标构造、成功函数，以及 15/15 的代价切换。本地两行共享这些选择。与论文数值并列时保留这一复现边界。统计单位是独立训练种子，三个规划种子共享同一个训练模型。PushT 的 150 个测试窗口可来自相同原始轨迹。[论文附录 C](https://cdn.agenticlearning.ai/25c41dcbc4b7a11e/content-geometry-tradeoff-2026.pdf#page=25) · [原始训练及验证划分与校验](https://huggingface.co/datasets/jepa-agent/pusht_dinowm_noise/blob/99d32dd014517bbdfa97ec115174cf13bca31985/README.md) · [DINO-WM 目标构造](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/plan.py) · [PushT 成功函数](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/env/pusht/pusht_wrapper.py)

## 运行入口

从仓库根目录运行。使用 Python 3.12、CUDA 版 PyTorch、NumPy、PyAV、OpenCV、PyArrow、h5py 和 hdf5plugin。PushT 仿真使用 DINO-WM 锁定的 Gym 0.23.1 和 Pymunk 6.8.0。数据与输出在仓库内的 `runs/geometry_paper_compare/`，完整 PushT RGB 缓存需要约 400 GB 可用空间。训练只需相应任务的 train 缓存。规划读取另外保存的案例与模拟器。源码中的 `SPT_WORKSPACE` 可指向自己的 SPT-JEPA 工作目录。

```bash
src=experiments/geometry_comparison
python "$src/prepare_push.py"
python "$src/fit_matched.py" pusht l 1
python "$src/fit_matched.py" pusht slow 1
git clone https://github.com/gaoyuezhou/dino_wm sources/dino-wm-0a9492f
git -C sources/dino-wm-0a9492f checkout 0a9492fa12044b852ae9e001cc74604b79c8bb0c
python "$src/physical_cases.py"
run=runs/geometry_paper_compare
python "$src/score_mpc.py" pusht "$run/training/pusht/l-seed1/step-050000" 42 "$run/pusht-l-1-42.json"
```

TwoRoom 将公开数据文件放在 `data/hardtasks-v1/tworoom/tworoom.h5`。运行 `prepare_room.py` 建立同一划分和动作归一化，再用 `fit_matched.py tworoom` 训练。仿真和案例生成分别使用 stable-worldmodel 的 `21446f1` 和 CLEAR-LeWM 的 `14acb49`，将这两个检出的仓库加入 `PYTHONPATH`。运行 `register_room.py` 固定案例，随后把 `score_mpc.py` 的任务名和检查点换为 TwoRoom。三个规模使用参数 `s`、`m`、`l`。以 `prefix-` 开头的变体只改变可观察前缀的长度，并预测同一窗口中剩余的实际画面。[LeWM TwoRoom 数据](https://huggingface.co/datasets/quentinll/lewm-tworooms) · [模拟器](https://github.com/galilai-group/stable-worldmodel/tree/21446f1ede6d5284e981bd7b47f432b994e6d812) · [碰撞与成功判据](https://github.com/DavidSunok/CLEAR-LeWM/tree/14acb4924f6cb9a658b62c9be63efb78e59f1987)
