# PRISM-Guard

论文 **Offline Label Correction and On-Device Decoding with Cross-Clip Relations for Compact Multimodal Activity Recognition** 的核心代码。[English](README.md)

单个片段的信息常常不够判断活动。PRISM-Guard 利用片段之间的关系：离线时，教师模型借助同一流程的重复记录和会话内的活动顺序，纠正无标签数据的标签；小模型 PRISM-Guard-D 用纠正后的标签训练，只读取当前片段的传感器数据；一个会话结束后，设备再按活动顺序把这个会话的输出解码一次。

![方法流程](docs/workflow.svg)

## 仓库内容

| 目录 | 内容 |
|---|---|
| `prism/_chains/` | 三个数据集的教师标签纠正 |
| `prism/core/` | 重复会话对齐、门控和会话解码器 |
| `prism/student/` | 三个学生模型及其训练 |
| `prism/device.py` | 设备端会话解码，支持禁止重复和重复扣分两种规则 |
| `prism/edits.py` | 模拟偏离流程 |
| `prism/eval/` | 准确率、macro-F1、按参与者配对的自助区间 |
| `scripts/`、`configs/` | 每个数据集一个脚本、一份配置 |
| `competition/` | CUHK-X 挑战赛的推理代码（方法的早期版本） |

代码从专家概率和准备好的传感器特征开始运行。各个专家模型的训练、原始数据的特征提取和安卓程序不在本次发布范围内。输入格式见 [docs/DATA.md](docs/DATA.md)。

## 安装与使用

需要 Python 3.12。

```bash
python -m pip install -e ".[student,test]"
python -m pytest
```

数据请向 [CUHK-X](https://openaiotlab.github.io/CUHK-X/)、[MMAct](https://mmact19.github.io/2019/) 和 [MM-Fit](https://mmfit.github.io/) 官方申请，按 [docs/DATA.md](docs/DATA.md) 准备后依次运行：

```bash
python scripts/cuhkx.py teacher  --data ../data/cuhkx --out ../output/cuhkx
python scripts/cuhkx.py student  --data ../data/cuhkx --out ../output/cuhkx
python scripts/cuhkx.py evaluate --data ../data/cuhkx --out ../output/cuhkx
```

三步分别是纠正标签、训练学生模型并预测新参与者、计分。MMAct 和 MM-Fit 用 `scripts/mmact.py`、`scripts/mmfit.py`，用法相同。`--arms selected` 只训练 PRISM-Guard-D，`--seeds` 指定随机种子。结果见 [RESULTS.md](RESULTS.md)。

## 许可

本项目代码使用 [MIT](LICENSE) 许可。数据集、预训练模型和第三方库遵循各自条款，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
