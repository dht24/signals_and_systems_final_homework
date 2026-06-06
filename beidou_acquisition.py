import os
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

# 参数配置

# 数据文件所在文件夹
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MAT_FILE = "B3I_Codes_51_15M.mat"
DAT_FILE = "UEQ_rawFile_16bit_Task.dat"

# 结果输出文件夹
OUTPUT_DIR = "results"

# 采样率为 51.15 MHz，扩频码周期为 1 ms
SAMPLE_RATE = 51_150_000
SAMPLES_PER_PERIOD = SAMPLE_RATE // 1000

# 任务1中选取两颗卫星验证相关特性
TASK1_SAT_A = 1
TASK1_SAT_B = 2

# 任务2中使用前多少个周期做累加捕获，取值为1000以内
PERIODS_TO_USE = 1000

# 可见卫星阈值
VISIBLE_SCORE_THRESHOLD = 10.0


def load_codes(mat_path):
    """读取 mat 文件"""
    codes_file = sio.loadmat(mat_path)
    codes = codes_file["B3I_Codes"]
    return np.asarray(codes, dtype=np.float64)


def load_signal(dat_path):
    """读取 dat 文件"""
    return np.fromfile(dat_path, np.int16)


def task1_correlation(x, y):
    """
    计算两个实信号的相关结果。

    对每个 tau，计算：
        Rxy[tau] = sum_k x[k] * y[k - tau]

    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size

    # 横坐标范围为 -N <= tau <= N
    tau_values = np.arange(-n, n + 1)
    corr = np.zeros(2 * n + 1, dtype=np.float64)

    for idx, tau in enumerate(tau_values):
        if tau >= 0:
            corr[idx] = np.dot(x[tau:], y[:n - tau])
        else:
            shift = -tau
            corr[idx] = np.dot(x[:n - shift], y[shift:])

    return corr


def task1_analyze_correlation(codes, out_dir):
    """完成任务 1：绘制所选两颗卫星扩频码的自相关和互相关结果。"""
    n = codes.shape[1]
    tau = np.arange(-n, n + 1)

    code_a = codes[TASK1_SAT_A - 1]
    code_b = codes[TASK1_SAT_B - 1]
    
    # 计算自相关与互相关
    auto_corr_a = task1_correlation(code_a, code_a)
    auto_corr_b = task1_correlation(code_b, code_b)
    cross_corr = task1_correlation(code_a, code_b)

    # matplotlib绘制自相关、互相关图
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(10, 4.8))
    plt.plot(tau, auto_corr_a, linewidth=0.8)
    plt.ylim(-3000, 55000)   
    plt.xlabel("τ")
    plt.ylabel("correlation")
    plt.title(f"卫星{TASK1_SAT_A}自相关结果")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task1_autocorrelation_a.png"), dpi=180)
    plt.close()
    
    plt.figure(figsize=(10, 4.8))
    plt.plot(tau, auto_corr_b, linewidth=0.8)
    plt.ylim(-3000, 55000)   
    plt.xlabel("τ")
    plt.ylabel("correlation")
    plt.title(f"卫星{TASK1_SAT_B}自相关结果")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task1_autocorrelation_b.png"), dpi=180)
    plt.close()

    plt.figure(figsize=(10, 4.8))
    plt.plot(tau, cross_corr, linewidth=0.8)
    plt.ylim(-3000, 55000)   
    plt.xlabel("τ")
    plt.ylabel("correlation")
    plt.title(f"卫星{TASK1_SAT_A}与{TASK1_SAT_B}互相关结果")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task1_crosscorrelation.png"), dpi=180)
    plt.close()

    # 生成总结txt
    summary_path = os.path.join(out_dir, "task1_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"卫星{TASK1_SAT_A}自相关峰值: {auto_corr_a.max():.3f}\n")
        f.write(f"卫星{TASK1_SAT_A}自相关峰值处τ: {tau[int(np.argmax(auto_corr_a))]}\n")
        f.write(f"卫星{TASK1_SAT_B}自相关峰值: {auto_corr_b.max():.3f}\n")
        f.write(f"卫星{TASK1_SAT_B}自相关峰值处τ: {tau[int(np.argmax(auto_corr_b))]}\n")
        f.write(f"卫星{TASK1_SAT_A}-{TASK1_SAT_B}互相关最大绝对值: "
                f"{np.max(np.abs(cross_corr)):.3f}\n"
        )


def acquire_satellites(codes, signal):
    """完成任务2：逐颗卫星做匹配捕获，估计可见卫星编号和相位。"""
    satellite_count, samples_per_code = codes.shape

    # 取混合信号的整数个周期，组成矩阵，每行1ms数据
    usable_len = PERIODS_TO_USE * samples_per_code
    signal = signal[:usable_len].astype(np.float64)
    signal_blocks = signal.reshape(-1, samples_per_code)

    # 对所有接收数据做FFT
    signal_spectra = np.fft.fft(signal_blocks, axis=1)

    results = []
    for sate_index in range(satellite_count):
        # 时域相关转化为频域共轭相乘，再做逆FFT 
        code_spectrum_conj = np.conj(np.fft.fft(codes[sate_index]))
        corr_blocks = np.fft.ifft(signal_spectra * code_spectrum_conj, axis=1).real

        # 多个周期的相关幅度累加，真实卫星信号会在同一相位反复出现峰值
        metric = np.sum(np.abs(corr_blocks), axis=0)

        # 峰值位置就是该卫星最可能的相位
        peak_index = int(np.argmax(metric))
        peak_value = float(metric[peak_index])

        # 用相关结果的中位数估计噪声水平
        noise = float(np.median(metric))
        score = peak_value / noise

        results.append(
            {
                "satellite": sate_index + 1,
                "phase_samples": peak_index,
                "peak": peak_value,
                "noise": noise,
                "score": score,
                "visible": score >= VISIBLE_SCORE_THRESHOLD,
            }
        )

    return results


def save_task2_results(results, out_dir):
    """保存63颗卫星的完整检测结果、可见卫星表和得分图。"""
    visible = [r for r in results if r["visible"]]
    visible.sort(key=lambda item: item["satellite"])
    
    # 生成总结txt
    table_path = os.path.join(out_dir, "task2_visible_satellites.txt")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("可见卫星如下：\n")
        f.write("卫星编号, 相位, 峰值/噪声比例\n")
        for r in visible:
            f.write(f"{r['satellite']}, {r['phase_samples']}, {r['score']:.3f}\n")

    satellites = np.array([r["satellite"] for r in results])
    scores = np.array([r["score"] for r in results])
    colors = ["tab:red" if r["visible"] else "tab:blue" for r in results]

    # matplotlib绘制结果
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(10, 4.8))
    plt.bar(satellites, scores, color=colors)
    plt.axhline(VISIBLE_SCORE_THRESHOLD, color="black", linestyle="--", linewidth=1)
    plt.xlabel("卫星编号")
    plt.ylabel("峰值/噪声")
    plt.title("63颗卫星的峰值/背景噪声值")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "task2_peak_scores.png"), dpi=180)
    plt.close()


def main():
    mat_path = os.path.join(BASE_DIR, MAT_FILE)
    dat_path = os.path.join(BASE_DIR, DAT_FILE)
    out_dir = os.path.join(BASE_DIR, OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    print("打开B3I_Codes_51_15M.mat文件中...")
    codes = load_codes(mat_path)

    print("任务1进行中...")
    task1_analyze_correlation(codes, out_dir)

    print("打开UEQ_rawFile_16bit_Task.dat文件中...")
    signal = load_signal(dat_path)

    print("任务2进行中...")
    results = acquire_satellites(codes, signal)
    save_task2_results(results, out_dir)

    visible = [r for r in results if r["visible"]]
    print("可见卫星如下:")
    for r in visible:
        print(f"  卫星编号{r['satellite']:2d}: 相位{r['phase_samples']:5d}，峰值/噪声比例{r['score']:.2f}")


if __name__ == "__main__":
    main()
