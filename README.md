# 北斗扩频信号捕获作业代码说明

## 运行环境

需要安装：

- numpy
- scipy
- matplotlib

本机版本：

- Python 3.12
- numpy 2.1.1
- scipy 1.17.1
- matplotlib 3.9.2

## 文件说明

- `beidou_acquisition.py`：主程序，完成任务 1 和任务 2。
- `B3I_Codes_51_15M.mat`：63 颗卫星的单周期扩频码。
- `UEQ_rawFile_16bit_Task.dat`：接收信号数据。
- `results`：程序运行后生成的结果文件夹。

## 参数修改

修改 `beidou_acquisition.py` 开头的参数配置区：

```python
TASK1_SAT_A = 1
TASK1_SAT_B = 2
PERIODS_TO_USE = 1000
VISIBLE_SCORE_THRESHOLD = 10.0
```

含义：

- `TASK1_SAT_A`、`TASK1_SAT_B`：任务 1 中选取的两个卫星编号。
- `PERIODS_TO_USE`：任务 2 中使用前多少个 1 ms 周期做累加捕获，当前数据最多可设为 1000。
- `VISIBLE_SCORE_THRESHOLD`：可见卫星判断阈值，当前 score 定义为“相关峰值 / 噪声”比例。

## 运行方法

在本文件夹下运行：

```bash
python beidou_acquisition.py
```

## 代码功能
完成了大作业任务1与任务2，完成方式如下：
任务 1：程序选取两颗卫星扩频码，按定义逐个 `tau` 计算自相关和互相关：

```text
Rxy[tau] = sum_k x[k] * y[k - tau]
```


任务 2：程序先把接收信号按 1 ms 切成矩阵，每行是一个周期。对每颗卫星，使用 FFT 实现该卫星扩频码与每一行接收信号的循环相关，再将多个周期的相关幅度累加。真实卫星会在同一相位反复出现相关峰，因此累加后峰值会明显高于噪声。

噪声水平用累加相关结果的中位数估计：

```text
score = 相关峰值 / 噪声水平
```

当 `score >= VISIBLE_SCORE_THRESHOLD` 时，判定该卫星可见。相关峰所在位置就是该卫星的相位，单位为采样点。

## 输出文件

运行后会在 `results` 文件夹中生成：

- `task1_autocorrelation_a.png`：任务 1 中第一颗卫星的自相关图。
- `task1_autocorrelation_b.png`：任务 1 中第二颗卫星的自相关图。
- `task1_crosscorrelation.png`：任务 1 中两颗卫星的互相关图。
- `task1_summary.txt`：任务 1 的摘要。
- `task2_visible_satellites.txt`：任务 2 捕获到的可见卫星编号、相位和峰值/噪声比例。
- `task2_peak_scores.png`：63 颗卫星的峰值/噪声比例柱状图。
