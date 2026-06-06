import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio


# 参数配置

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAT_FILE = "B3I_Codes_51_15M.mat"
DAT_FILE = "UEQ_rawFile_16bit_Task.dat"

# 使用前多少个 1 ms 周期。当前数据最多为 1000。
PERIODS_TO_USE = 1000

# 63 幅完整相关图的输出文件夹。
OUTPUT_DIR = os.path.join("results", "task2_all_correlation_plots")


def load_codes(mat_path):
    """读取 63 颗卫星的扩频码。"""
    codes_file = sio.loadmat(mat_path)
    return np.asarray(codes_file["B3I_Codes"], dtype=np.float64)


def load_signal(dat_path):
    """读取 int16 接收信号。"""
    return np.fromfile(dat_path, np.int16)


def prepare_signal_blocks(signal, samples_per_code):
    """将接收信号按 1 ms 周期切分成矩阵。"""
    usable_len = PERIODS_TO_USE * samples_per_code
    signal = signal[:usable_len].astype(np.float64)
    return signal.reshape(-1, samples_per_code)


def cumulative_circular_correlation(signal_spectra, code):
    """计算某颗卫星扩频码与所有接收周期的累加循环相关结果。"""
    code_spectrum_conj = np.conj(np.fft.fft(code))
    corr_blocks = np.fft.ifft(signal_spectra * code_spectrum_conj, axis=1).real
    # 先将每个周期的相关结果按相同相位相加，再取绝对值。
    # 这样可以避免先取绝对值时把各周期噪声幅度也全部正向累加。
    return np.abs(np.sum(corr_blocks, axis=0))


def plot_metric(metric, satellite_id, out_dir):
    """绘制单颗卫星的完整相位相关曲线。"""
    phase = np.arange(metric.size)
    peak_index = int(np.argmax(metric))
    peak_value = float(metric[peak_index])
    noise = float(np.median(metric))
    score = peak_value / noise

    plt.figure(figsize=(11, 4.8))
    plt.plot(phase, metric, linewidth=0.7)
    plt.xlabel("相位 / 采样点")
    plt.ylabel("累加循环相关幅度")
    plt.title(
        f"卫星{satellite_id}累加循环相关结果 "
        f"(峰值相位={peak_index}, 峰值/噪声={score:.3f})"
    )
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"satellite_{satellite_id:02d}_correlation.png"), dpi=180)
    plt.close()

    return {
        "satellite": satellite_id,
        "phase": peak_index,
        "peak": peak_value,
        "noise": noise,
        "score": score,
    }


def main():
    mat_path = os.path.join(BASE_DIR, MAT_FILE)
    dat_path = os.path.join(BASE_DIR, DAT_FILE)
    out_dir = os.path.join(BASE_DIR, OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    print("读取扩频码...")
    codes = load_codes(mat_path)
    satellite_count, samples_per_code = codes.shape

    print("读取接收信号并切分周期...")
    signal = load_signal(dat_path)
    signal_blocks = prepare_signal_blocks(signal, samples_per_code)

    print("计算接收信号频谱...")
    signal_spectra = np.fft.fft(signal_blocks, axis=1)

    summary = []
    for sat_index in range(satellite_count):
        satellite_id = sat_index + 1
        print(f"绘制卫星 {satellite_id:02d}/63 ...")
        metric = cumulative_circular_correlation(signal_spectra, codes[sat_index])
        summary.append(plot_metric(metric, satellite_id, out_dir))

    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("卫星编号, 峰值相位, 峰值, 背景噪声中位数, 峰值/噪声\n")
        for item in summary:
            f.write(
                f"{item['satellite']}, {item['phase']}, {item['peak']:.3f}, "
                f"{item['noise']:.3f}, {item['score']:.3f}\n"
            )

    print(f"完成。图像输出到：{out_dir}")


if __name__ == "__main__":
    main()
