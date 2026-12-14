# 持续对比强化学习（CCRL）

面向故障类别高度不平衡场景，通过长期优化构建更强的环境感知商用航空发动机故障诊断智能体。

[English](./README.md) | 中文说明

`ccrl` 是对以下论文方法的 Python 包实现：

> Wu, H., Zhong, S., Zhao, M., Fu, X., Zhang, Y., and Fu, S. Continual contrastive reinforcement learning: Towards stronger agent for environment-aware fault diagnosis of aero-engines through long-term optimization under highly imbalance scenarios. *Advanced Engineering Informatics*, 65, 103297 (2025). https://doi.org/10.1016/j.aei.2025.103297

## 论文与项目链接

- 论文题目：*Continual contrastive reinforcement learning: Towards stronger agent for environment-aware fault diagnosis of aero-engines through long-term optimization under highly imbalance scenarios*
- 论文 DOI：[https://doi.org/10.1016/j.aei.2025.103297](https://doi.org/10.1016/j.aei.2025.103297)
- 仓库地址：[https://github.com/haozewu/ccrl](https://github.com/haozewu/ccrl)
- PyPI：[https://pypi.org/project/ccrl/](https://pypi.org/project/ccrl/)

## 安装

在当前仓库根目录执行 `python -m pip install .` 即可使用 0.2.0 的接口。需要 Python 3.10 或更新版本。

## 训练、预测与持续更新

调用者负责准备训练和评测数据。输入为形状 `(样本数, 序列长度, 特征数)` 的有限数值数组或张量，每个窗口对应一个字符串或数字标签。以下合成数据示例缩短了训练轮数，可以跑通三个训练阶段。

```python
import numpy as np
from ccrl import CCRL, CCRLConfig

rng = np.random.default_rng(2024)
y = np.repeat(["normal", "fault_a", "fault_b"], [7, 5, 4])
X = rng.normal(size=(len(y), 10, 4)).astype("float32")
X[y == "fault_a", :, 0] += 2
X[y == "fault_b", :, 1] -= 2

config = CCRLConfig()
config.data.pretrain_label = "normal"
config.dqn.autoencoder_epochs = 3
config.simclr.epochs = 3
config.dqn.episodes = 6
config.dqn.learn_when_capacity = 8
config.dqn.mini_batch = 4

model = CCRL(config, seed=2024).fit(X, y)
X_new = rng.normal(size=(2, 10, 4)).astype("float32")
print(model.predict(X_new))
print(model.classes_, model.predict_q(X_new))

model.partial_fit(X_new, ["normal", "fault_b"])
model.save("ccrl.pt")
restored = CCRL.load("ccrl.pt", device="cpu")
print(restored.predict(X_new))
```

- `fit` 从头训练，并用传入的训练窗口逐特征拟合 MinMax 归一化参数。类别顺序默认按标签首次出现顺序确定，也可以用 `config.data.class_order` 指定完整顺序。`pretrain_label` 指定自编码器预训练类别。省略时优先使用名称为 normal 的类别，忽略大小写，找不到时选取样本最多的类别。
- `predict` 按输入顺序返回原始类别标签。`predict_q` 返回各类别的动作价值，列顺序对应 `classes_`，这些值没有经过概率校准。
- `partial_fit` 按传入顺序处理一次新增的已确认样本，每次调用组成一个回合，最后一个窗口作为终止状态。它通过经验回放更新诊断网络，保持归一化参数、编码器、类别集合及首次训练确定的奖励权重不变。首次调用前须完成训练，新增类别需用所有类别重新拟合。
- `save` 默认包含归一化后的回放样本、优化器、策略网络、目标网络、训练计数及智能体随机状态。对外分享模型时可用 `model.save("inference.pt", include_training_state=False)` 排除回放数据和训练状态，此文件仅支持预测。`CCRL.load` 支持指定加载设备。

## 训练设置

自编码器将完整隐藏状态序列送入解码器。训练集至少需要两个类别，且至少有一个类别含两个样本。对比学习批量大小至少为 3。缺失正样本对或负样本对的批次会跳过，整个阶段都未更新时会报错。

| 配置项 | 默认值 | 作用 |
|---|---|---|
| `config.simclr.positive_reduction` | `"class_mean"` | 先对每类的正样本对损失求均值，再对能形成正样本对的类别取平均。可选 `"pair_mean"` 对所有正样本对直接求均值。 |
| `config.simclr.negative_weight` | `"auto"` | 用全部训练样本的同类无序对数除以异类无序对数，在指数内部缩放负样本相似度。可指定正数。 |
| `config.simclr.temperature` | `1.0` | 正负样本相似度的温度参数。 |
| `config.dqn.epsilon` | `None` | 按累计步数从 0.3 衰减至第 10000 步的 0.0001。指定数值后使用固定探索概率。 |
| `config.dqn.min_epoch` | `15` | 允许早停的最小回合数，总训练回合数始终受 `episodes` 限制。 |

经验数量超过 `learn_when_capacity` 且达到 `mini_batch` 后才开始更新，未更新的预热回合不累计早停次数。可通过 `negative_weight_`、`autoencoder_updates_`、`contrastive_updates_` 和 `agent_.updates` 查看实际缩放系数和更新次数。需要自行记录指标时，可给 `fit` 传入 `on_metric` 回调，参数为 `(指标名, 数值, 步数)`。

## 可选的重复评测

原有 `run_ccrl_diag` 和命令行入口接收可信来源的 pickle 文件，其中以类别名为键，每类对应一个三维样本数组。每次重复从各类抽取等量测试样本并独立拟合。每类测试数受样本量限制，保证每类至少保留一个训练样本，并至少能组成一对正样本。需要自行划分时可直接调用 `fit` 与 `predict`。沿用上面的示例数据即可运行以下代码。

```python
import pickle
from ccrl import run_ccrl_diag

data = {name: X[y == name] for name in model.classes_.tolist()}
with open("fault_dataset.pkl", "wb") as file:
    pickle.dump(data, file)

config.data.test_samples_per_class = 1
result = run_ccrl_diag("fault_dataset.pkl", config=config, repeats=2, seed=2024)
print(result.mean_f1, result.std_f1)
```

```bash
ccrl --data fault_dataset.pkl --repeats 1 --seed 2024 --log-dir logs
```

命令行使用默认训练配置。可在仓库根目录执行 `PYTHONPATH=src python -m unittest discover -s tests -v` 运行测试。

## 0.2.0 版本升级

CCRL 0.2.0 支持完整序列解码、类别等权的对比学习和负样本相似度自动缩放。新增的 `CCRL` 接口支持独立训练、预测、增量更新和模型保存与加载。

从 0.1 升级时，请在配置中省略 `positive_weight`、`model_name` 和 `multi_process`。新版采用新的默认温度和训练调度，实验结果可能随版本和配置而变化。

## 协议

本项目采用 Apache License 2.0 开源协议。见 [LICENSE](./LICENSE)。
