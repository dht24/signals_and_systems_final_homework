import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAT_FILE = "B3I_Codes_51_15M.mat"
DAT_FILE = "UEQ_rawFile_16bit_Task.dat"
OUTPUT_DIR = os.path.join("results", "satellite7_accumulation")

SATELLITE_ID = 7
PEAK_PHASE = 2370
PERIODS_TO_USE = 1000

# 选几个远离主峰的相位作背景对照。
BACKGROUND_PHASES = [10000, 20000, 30000, 40000]


def main():
    mat_path = os.path.join(BASE_DIR, MAT_FILE)
    dat_path = os.path.join(BASE_DIR, DAT_FILE)
    out_dir = os.path.join(BASE_DIR, OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    codes = np.asarray(sio.loadmat(mat_path)["B3I_Codes"], dtype=np.float64)
    code = codes[SATELLITE_ID - 1]
    samples_per_code = code.size

    signal = np.fromfile(dat_path, np.int16).astype(np.float64)
    signal = signal[:PERIODS_TO_USE * samples_per_code]
    signal_blocks = signal.reshape(-1, samples_per_code)

    signal_spectra = np.fft.fft(signal_blocks, axis=1)
    code_spectrum_conj = np.conj(np.fft.fft(code))
    corr_blocks = np.fft.ifft(signal_spectra * code_spectrum_conj, axis=1).real

    periods = np.arange(1, corr_blocks.shape[0] + 1)

    peak_curve = np.cumsum(corr_blocks[:, PEAK_PHASE])
    background_curves = {
        phase: np.cumsum(corr_blocks[:, phase])
        for phase in BACKGROUND_PHASES
    }

    plt.figure(figsize=(10.5, 5.2))
    plt.plot(periods, peak_curve, linewidth=1.6, label=f"主峰相位 {PEAK_PHASE}")
    for phase, curve in background_curves.items():
        plt.plot(periods, curve, linewidth=0.9, alpha=0.75, label=f"背景相位 {phase}")

    plt.xlabel("累加周期数")
    plt.ylabel("带符号相干累加相关值")
    plt.title("卫星7主峰相位与背景相位的带符号逐周期累加曲线")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "satellite7_accumulation_curve.png"), dpi=180)
    plt.close()

    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("卫星7带符号逐周期累加曲线摘要\n")
        f.write(f"主峰相位: {PEAK_PHASE}\n")
        f.write(f"累加周期数: {corr_blocks.shape[0]}\n")
        f.write(f"主峰相位最终带符号累加值: {peak_curve[-1]:.3f}\n")
        for phase, curve in background_curves.items():
            f.write(f"背景相位 {phase} 最终带符号累加值: {curve[-1]:.3f}\n")

    print(f"完成。输出文件夹：{out_dir}")


if __name__ == "__main__":
    main()
