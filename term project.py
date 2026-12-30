import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy import stats

# 設定 Matplotlib 字體以支援中文與負號顯示
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


# ==========================================
# 模組 1：多格式數據匯入與異常值偵測
# ==========================================
def load_data(filepath):
    """支援讀取 .csv, .txt, .xlsx 檔案並檢查缺失值"""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.csv':
        df = pd.read_csv(filepath)
    elif ext == '.txt':
        df = pd.read_csv(filepath, sep=None, engine='python')
    elif ext in ['.xlsx', '.xls']:
        df = pd.read_excel(filepath)
    else:
        raise ValueError(f"不支援的檔案格式: {ext}")

    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        print(f"[警告] 偵測到 {missing_count} 筆缺失值，已自動移除含缺失值的資料列。")
        df = df.dropna().reset_index(drop=True)
    return df


def detect_outliers(df, col_name, z_thresh=3.0, iqr_mult=1.5):
    """結合 Z-score 與 IQR 四分位距法偵測異常值，並提供互動式確認"""
    data = df[col_name].values
    # Z-score 計算
    z_scores = np.abs(stats.zscore(data))
    z_outliers = z_scores > z_thresh

    # IQR 計算
    q1, q3 = np.percentile(data, [25, 75])
    iqr = q3 - q1
    lower_bound = q1 - iqr_mult * iqr
    upper_bound = q3 + iqr_mult * iqr
    iqr_outliers = (data < lower_bound) | (data > upper_bound)

    combined_mask = z_outliers | iqr_outliers
    outlier_indices = np.where(combined_mask)[0]

    if len(outlier_indices) == 0:
        print(f"[資訊] 欄位 '{col_name}' 未偵測到統計異常值。")
        return df

    print(f"\n[異常值偵測] 在 '{col_name}' 中發現 {len(outlier_indices)} 筆可疑數據：")
    drop_indices = []
    for idx in outlier_indices:
        val = df.loc[idx, col_name]
        print(f"  - 索引 {idx}: 數值 = {val:.4f} (Z-score={z_scores[idx]:.2f}, 合理區間=[{lower_bound:.4f}, {upper_bound:.4f}])")
        choice = input("    請選擇處理方式 [1]保留 [2]剔除 [3]手動修改數值 (預設1): ").strip()
        if choice == '2':
            drop_indices.append(idx)
        elif choice == '3':
            new_val = float(input("    請輸入修正後的數值: "))
            df.loc[idx, col_name] = new_val

    if drop_indices:
        df = df.drop(index=drop_indices).reset_index(drop=True)
        print(f"[完成] 已剔除 {len(drop_indices)} 筆異常數據。")
    return df


# ==========================================
# 模組 2：多模型曲線擬合與最佳模型評估
# ==========================================
def linear_func(x, a, b):
    return a * x + b

def poly2_func(x, a, b, c):
    return a * x**2 + b * x + c

def exp_func(x, a, b, c):
    return a * np.exp(b * x) + c

def log_func(x, a, b):
    return a * np.log(x) + b


def evaluate_models(x, y, custom_func=None, custom_p0=None, custom_name="自訂方程式"):
    """執行多模型擬合並計算 R², RMSE, AIC"""
    models = {
        "線性模型 (y = ax + b)": (linear_func, [1.0, 0.0]),
        "二次多項式 (y = ax² + bx + c)": (poly2_func, [1.0, 1.0, 0.0]),
        "指數模型 (y = a·e^(bx) + c)": (exp_func, [1.0, 0.1, 0.0]),
    }
    if np.all(x > 0):
        models["對數模型 (y = a·ln(x) + b)"] = (log_func, [1.0, 0.0])
    if custom_func is not None:
        models[custom_name] = (custom_func, custom_p0)

    results = []
    n = len(y)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    for name, (func, p0) in models.items():
        try:
            popt, pcov = curve_fit(func, x, y, p0=p0, maxfev=10000)
            y_pred = func(x, *popt)
            residuals = y - y_pred
            ss_res = np.sum(residuals ** 2)
            r2 = 1 - (ss_res / ss_tot)
            rmse = np.sqrt(ss_res / n)
            k = len(popt)
            # AIC 計算 (假設殘差常態分佈)
            aic = n * np.log(ss_res / n) + 2 * k if ss_res > 0 else -np.inf
            perr = np.sqrt(np.diag(pcov))

            results.append({
                "name": name,
                "func": func,
                "popt": popt,
                "perr": perr,
                "r2": r2,
                "rmse": rmse,
                "aic": aic,
                "residuals": residuals
            })
        except Exception as e:
            print(f"[提示] 模型 '{name}' 擬合失敗: {e}")

    # 依據 AIC 由小到大排序（AIC 越小代表模型兼顧精準度與簡潔度最佳）
    results.sort(key=lambda item: item["aic"])
    return results


# ==========================================
# 模組 3：誤差傳遞 (Error Propagation) 自動計算
# ==========================================
def calculate_error_propagation(formula_str, variables_dict):
    """
    透過中央差分數值微分計算間接物理量與不確定度
    variables_dict 格式: {'m': (值, 標準差), 'v': (值, 標準差)}
    """
    # 建立安全評估環境
    allowed_names = {k: v[0] for k, v in variables_dict.items()}
    allowed_names.update({"np": np, "sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log, "sqrt": np.sqrt})

    nominal_val = eval(formula_str, {"__builtins__": None}, allowed_names)
    variance_sum = 0.0
    h = 1e-6

    for var, (val, sigma) in variables_dict.items():
        env_plus = allowed_names.copy()
        env_minus = allowed_names.copy()
        env_plus[var] = val + h
        env_minus[var] = val - h

        f_plus = eval(formula_str, {"__builtins__": None}, env_plus)
        f_minus = eval(formula_str, {"__builtins__": None}, env_minus)
        partial_deriv = (f_plus - f_minus) / (2 * h)
        variance_sum += (partial_deriv * sigma) ** 2

    abs_uncertainty = np.sqrt(variance_sum)
    rel_error_pct = (abs_uncertainty / abs(nominal_val)) * 100 if nominal_val != 0 else np.inf
    return nominal_val, abs_uncertainty, rel_error_pct


# ==========================================
# 模組 4：出版級複合圖表與分析報告匯出
# ==========================================
def plot_and_export(x, y, y_err, best_model, x_label="X", y_label="Y", output_prefix="experiment_result"):
    """繪製含誤差線、信賴區間的擬合主圖與殘差圖，並匯出報告"""
    func = best_model["func"]
    popt = best_model["popt"]
    perr = best_model["perr"]
    residuals = best_model["residuals"]

    x_smooth = np.linspace(np.min(x), np.max(x), 300)
    y_smooth = func(x_smooth, *popt)

    # 計算近似 95% 預測/信賴區間帶
    dof = max(1, len(x) - len(popt))
    t_val = stats.t.ppf(0.975, dof)
    ci_band = t_val * best_model["rmse"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)

    # 上圖：數據點、誤差線、擬合線與信賴區間
    ax1.errorbar(x, y, yerr=y_err, fmt='o', color='#1f77b4', ecolor='#7f7f7f', elinewidth=1.2, capsize=4, label='實驗測量數據')
    ax1.plot(x_smooth, y_smooth, '-', color='#d62728', linewidth=2, label=f"最佳擬合: {best_model['name']}")
    ax1.fill_between(x_smooth, y_smooth - ci_band, y_smooth + ci_band, color='#d62728', alpha=0.15, label='95% 信賴區間')
    ax1.set_ylabel(y_label, fontsize=12, fontweight='bold')
    ax1.set_title(f"實驗數據分析與曲線擬合 ($R^2$ = {best_model['r2']:.4f}, RMSE = {best_model['rmse']:.4f})", fontsize=13, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='best', frameon=True)

    # 下圖：殘差圖 (Residual Plot)
    ax2.axhline(0, color='black', linestyle='--', linewidth=1)
    ax2.scatter(x, residuals, color='#2ca02c', edgecolor='black', s=45)
    ax2.set_xlabel(x_label, fontsize=12, fontweight='bold')
    ax2.set_ylabel("殘差 (Residuals)", fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(f"{output_prefix}.png", dpi=300)
    plt.savefig(f"{output_prefix}.svg")
    plt.close()

    # 匯出摘要文字檔
    report_lines = [
        "==========================================",
        "       自動化實驗數據分析摘要報告",
        "==========================================",
        f"最佳推薦模型 : {best_model['name']}",
        f"決定係數 (R²): {best_model['r2']:.6f}",
        f"均方根誤差 (RMSE): {best_model['rmse']:.6f}",
        f"赤池資訊量準則 (AIC): {best_model['aic']:.4f}",
        "------------------------------------------",
        "擬合參數與標準不確定度 (Param ± 1σ):"
    ]
    for i, (p, err) in enumerate(zip(popt, perr)):
        report_lines.append(f"  參數 p[{i}] = {p:.6e} ± {err:.6e}")
    report_lines.append("==========================================")

    report_text = "\n".join(report_lines)
    with open(f"{output_prefix}_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\n[匯出完成] 圖表已儲存為 {output_prefix}.png / .svg，摘要已儲存為 {output_prefix}_report.txt")
    print(report_text)


# ==========================================
# 執行範例 (Demo)
# ==========================================
if __name__ == "__main__":
    # 建立模擬實驗數據 (例如：阻尼振盪或指數衰減實驗)
    np.random.seed(42)
    x_demo = np.linspace(0, 5, 20)
    y_true = 10.0 * np.exp(-0.6 * x_demo) + 1.5
    y_demo = y_true + np.random.normal(0, 0.25, size=len(x_demo))
    y_demo[12] = 18.5  # 刻意加入一筆異常值測試偵測功能
    y_err_demo = np.full_like(y_demo, 0.25)

    df_demo = pd.DataFrame({"Time_s": x_demo, "Voltage_V": y_demo, "Error_V": y_err_demo})
    df_demo.to_csv("sample_experiment.csv", index=False)

    # 1. 讀取與異常值處理
    df_clean = load_data("sample_experiment.csv")
    df_clean = detect_outliers(df_clean, col_name="Voltage_V")

    # 2. 多模型擬合與評估
    models_ranked = evaluate_models(df_clean["Time_s"].values, df_clean["Voltage_V"].values)
    best = models_ranked[0]

    # 3. 誤差傳遞範例計算：動能 K = 0.5 * m * v^2
    val, unc, rel = calculate_error_propagation("0.5 * m * v**2", {"m": (2.50, 0.05), "v": (4.20, 0.10)})
    print(f"\n[誤差傳遞測試] 動能 K = {val:.4f} ± {unc:.4f} J (相對誤差: {rel:.2f}%)")

    # 4. 繪製圖表與匯出報告
    plot_and_export(
        df_clean["Time_s"].values,
        df_clean["Voltage_V"].values,
        df_clean["Error_V"].values,
        best,
        x_label="時間 Time (s)",
        y_label="電壓 Voltage (V)"
    )
