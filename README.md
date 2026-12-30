# term-project
# 實驗數據自動化異常值偵測與多模型曲線擬合分析系統

本專題為一套以 Python 開發的自動化科學數據分析工具，專為理工領域實驗（如普通物理、普通化學、單元操作與流體力學）設計。系統整合了資料清理、統計異常值篩選、多模型非線性迴歸評估、數值微分誤差傳遞計算，以及出版級科學圖表輸出。

---

## (1) 程式的功能與技術原理

1. **多格式數據匯入與統計異常值偵測**
   - **技術原理**：利用 `pandas` 讀取 `.csv`、`.txt` 與 `.xlsx` 檔案並自動偵測缺失值。異常值篩選結合**標準分數法（Z-score）**與**四分位距法（IQR）**，同時捕捉常態分佈下的極端值與偏態分佈下的離群點，並提供使用者「保留、剔除或手動修正」的互動確認機制。
2. **多模型曲線擬合與最佳模型評估**
   - **技術原理**：基於 `NumPy` 與 `SciPy` 的非線性最小平方法（Levenberg-Marquardt 演算法），同步對數據進行線性、二次多項式、指數、對數及自訂函數擬合。系統計算各模型的**決定係數（\(R^2\)）**、**均方根誤差（RMSE）**，並引入**赤池資訊量準則（\(\text{AIC} = n\ln(\text{RSS}/n) + 2k\)）**懲罰過多參數，客觀推薦最佳數學模型以防止過度擬合（Overfitting）。
3. **誤差傳遞（Error Propagation）與不確定度自動計算**
   - **技術原理**：針對間接物理量 \(f(x_1, x_2, \dots, x_n)\)，採用**中央差分法（Central Difference）**進行數值偏微分 \(\frac{\partial f}{\partial x_i} \approx \frac{f(x_i+h) - f(x_i-h)}{2h}\)，並依據高斯誤差傳遞公式 \(\sigma_f = \sqrt{\sum \left(\frac{\partial f}{\partial x_i}\sigma_{x_i}\right)^2}\) 自動求得絕對不確定度與相對誤差。
4. **出版級複合圖表與報告自動匯出**
   - **技術原理**：使用 `Matplotlib` 繪製雙子圖結構，主圖包含原始數據誤差線（Error Bars）、平滑擬合曲線與 95% 信賴區間帶；下方同步繪製殘差圖（Residual Plot）以檢驗殘差是否具備隨機性。支援 300 DPI 高解析度 `.png`、向量圖 `.svg` 與參數摘要 `.txt` 匯出。

---

## (2) 安裝與使用方式

### 環境需求
- Python 3.9 或以上版本

### 安裝步驟
1. 下載或複製本專案至本機：
   ```bash
   git clone <你的GitHub倉庫網址>
   cd <專案資料夾名稱>
   ```
2. 安裝所需套件：
   ```bash
   pip install -r requirements.txt
   ```

### 執行方式
直接執行主程式（內建模擬實驗數據測試流程，亦可替換為實際實驗檔案）：
```bash
python main.py
```

---

## (3) 執行成果展示

*<img width="507" height="337" alt="image" src="https://github.com/user-attachments/assets/8d436da1-4665-41b1-9014-b16bdcba21f7" />
<img width="777" height="636" alt="image" src="https://github.com/user-attachments/assets/806842ae-6155-431a-9c01-b5319b96a55f" />
![執行成果圖表](experiment_result.png)
*

- **終端機互動篩選與模型評估輸出**：
  - 系統自動偵測出離群數據並提示使用者選擇處理方式。
  - 輸出最佳模型的 \(R^2\)、RMSE、AIC 與各參數之 \(\pm 1\sigma\) 不確定度。
- **複合分析圖表 (`experiment_result.png`)**：
  - 上半部呈現實驗數據點、誤差線、紅色最佳擬合曲線及淺紅色 95% 信賴區間。
  - 下半部呈現殘差圖，確認殘差均勻分佈於零基準線兩側。

---

## (4) 程式的架構

```text
├── main.py                  # 主程式（包含四大功能模組與執行範例）
│   ├── load_data()          # 模組 1：多格式檔案讀取與缺失值清理
│   ├── detect_outliers()    # 模組 1：Z-score 與 IQR 雙重異常值互動偵測
│   ├── evaluate_models()    # 模組 2：多模型曲線擬合與 R² / RMSE / AIC 評估
│   ├── calculate_error_propagation() # 模組 3：數值微分誤差傳遞計算
│   └── plot_and_export()    # 模組 4：Matplotlib 複合圖表繪製與文字報告匯出
├── requirements.txt         # Python 第三方套件相依清單
├── README.md                # 專案說明文件
├── DEVELOPMENT.md           # 程式開發歷程紀錄
└── AI_USAGE.md              # AI 協作對話與使用宣告
```

---

## (5) 參考資料來源

1. **SciPy 官方文件 (`scipy.optimize.curve_fit`)**：非線性最小平方法演算法與協方差矩陣參數標準差計算方式。
   - https://scipy.org
2. **NumPy 官方文件**：陣列向量化運算與數值計算基礎。
   - https://numpy.org
3. **Matplotlib 官方文件 (`subplots` & `errorbar`)**：雙子圖版面配置、誤差線與信賴區間填充繪圖方法。
   - https://matplotlib.org
4. **Taylor, J. R. (1997). *An Introduction to Error Analysis* (2nd ed.)**：誤差傳遞公式與實驗數據不確定度分析理論基礎。
