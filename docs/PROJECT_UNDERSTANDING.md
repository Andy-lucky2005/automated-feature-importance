# 现有项目理解与重构映射

## 1. 原始数据与公共流程

实际工作簿 `perovskite_dataset/feature_data.xlsx` 的 `Sheet1` 为 541 行 × 74 列（含表头），即 540 个样本、1 个样本标识列、1 个目标列 `bandgap` 和 72 个特征。原始脚本统一使用：

```python
y = data.iloc[:, 1]
X = data.iloc[:, 2:74]
```

所以原项目真实方向是 `X = samples × features`，不是“第一列的每一行是特征名”。新加载器保留该格式，同时支持第一列为变量名的转置格式；后者要求目标行名可识别为 `target`、`y`、`label`、`response` 或 `bandgap`。

模型方法的共同训练流程是：固定随机种子 1412，10 折 `KFold(shuffle=True)`，每折只在训练集拟合模型/标准化器，在验证集计算 MAE、R² 和重要性，最后对各折重要性向量取平均。快速模式将折数降为 3；完整模式仍使用 10 折。

原项目同时使用两种不能混淆的排序结构：

- `ranking_array = np.argsort(avg_importance).tolist()`：特征索引序列，语义为最不重要到最重要，供汇总热图使用。
- `rank_array[np.argsort(avg_importance)[::-1]] = 1..N`：与原特征顺序等长的名次数组，1 表示最重要，供 `all_sort.xlsx`、GA 和统计检验使用。

## 2. 22 种方法逐项映射

| 方法 | 原脚本 | 重要性生成 | 原训练/预处理 | 原图与输出 | 新系统保持的流程 |
|---|---|---|---|---|---|
| Pearson | `Model_free_analysis/Pearson.py` | 每个特征与目标的 Pearson 绝对相关系数 | 全数据；同时构造目标+特征绝对相关矩阵 | 10×9 离散蓝红相关热图，`pearson.png`；另写 GA Excel | 绝对相关、相关矩阵热图、两类排序 |
| Spearman | `Model_free_analysis/spearman.py` | 对 X、y 秩变换后计算 Pearson，即 Spearman 绝对相关 | 全数据 | 与 Pearson 同配色的 `spearman.png` | 秩相关、相关矩阵热图、两类排序 |
| MI | `Model_free_analysis/MI_analysis.py` | `mutual_info_regression` | 全数据先 `StandardScaler`；种子 1412 | coolwarm 柱图 `MI.png` | 标准化、互信息、两类排序 |
| RF-MDI | `MDI/MDI.py` | 每折 RF `feature_importances_` | 10 折；原最佳参数 176 森林、深度 10、max_features 14 | 与 GBRT/XGB 三联柱图 `MDI.pdf`，独立 GA Excel | 每折 MDI 后平均；参数来自本任务寻优 |
| RF-PFI | `permutation_importance/RF - permutation_importance.py` | 验证集 `permutation_importance(..., n_repeats=50).importances_mean` | 10 折；RF 不标准化 | 蓝色渐变横向柱图 `RF_PFI_custom_order.png` | 验证折置换后平均；快速 5 次/完整 50 次 |
| RF-KernelSHAP | `SHAP/KernelSHAP/RF-KernelSHAP.py` | 每折 `abs(shap_values).mean(0)` | 10 折；训练集为背景；验证集解释 | 橙色渐变横向柱图 | KernelExplainer；快速模式采样背景与验证点 |
| RF-TreeSHAP | `SHAP/TreeSHAP/RandomForestRegressor.py` | 每折 TreeSHAP 绝对值均值 | 10 折；RF 不标准化 | 橙色渐变横向柱图 `RF_TreeSHAP_custom_order.png` | TreeExplainer 后跨折平均 |
| GBRT-MDI | `MDI/MDI.py` | GBRT `feature_importances_` | 10 折；原参数深度 5、250 棵、学习率约 0.1 | `MDI.pdf` | 同原 MDI，参数动态寻优 |
| GBRT-PFI | `permutation_importance/GBRT - permutation_importance.py` | 验证集置换重要性 | 10 折；不标准化 | 蓝色渐变横向柱图 | 同原流程，重复次数按模式 |
| GBRT-KernelSHAP | `SHAP/KernelSHAP/GBRT-KernelSHAP.py` | KernelSHAP 绝对值均值 | 10 折；训练集背景 | 橙色渐变横向柱图 | 同原解释器类型并限制快速模式样本 |
| GBRT-TreeSHAP | `SHAP/TreeSHAP/GradientBoostingRegressor.py` | TreeSHAP 绝对值均值 | 10 折 | 橙色渐变横向柱图 | 同原 TreeSHAP 跨折平均 |
| XGBoost-MDI | `MDI/MDI.py` | XGB `feature_importances_` | 10 折；原参数 206 棵、深度 6 等 | `MDI.pdf` | 同原 MDI，动态寻优 |
| XGBoost-PFI | `permutation_importance/xgboost - permutation_importance.py` | 验证集置换重要性 | 10 折 | 蓝色渐变横向柱图 | 同原流程 |
| XGBoost-KernelSHAP | `SHAP/KernelSHAP/XGBoost-KernelSHAP.py` | KernelSHAP 绝对值均值 | 10 折；训练集背景 | 橙色渐变横向柱图 | 同原解释器类型并采样控制开销 |
| XGBoost-TreeSHAP | `SHAP/TreeSHAP/XGBoost.py` | SHAP 绝对值均值 | 10 折；原代码用 `shap.Explainer` | 橙色渐变横向柱图 | 树模型专用 TreeExplainer，保持 TreeSHAP 算法族 |
| LR-coef | `Linear_regression_coefficient/LinearRegression.py` | 标准化线性回归系数绝对值 | 10 折；每折训练集拟合 scaler | coolwarm 风格柱图 `LinearRegression_coef.pdf` | 每折标准化、绝对系数、跨折平均 |
| LR-PFI | `permutation_importance/LR - permutation_importance.py` | 标准化验证集置换重要性 | 10 折；每折标准化 | 蓝色渐变横向柱图 | 同原流程 |
| LR-KernelSHAP | `SHAP/KernelSHAP/LinearRegression.py` | `LinearExplainer` SHAP 绝对值均值 | 10 折；标准化 | 橙色渐变横向柱图 | 保留原脚本实际使用的 LinearExplainer |
| MLP-KernelSHAP | `SHAP/KernelSHAP/MLPRegressor.py` | KernelSHAP 绝对值均值 | 10 折；标准化；原示例为 `(19,)`、tanh、lbfgs | 橙色渐变横向柱图 | 动态参数、每折标准化、KernelSHAP |
| MLP-PFI | `permutation_importance/MLP - permutation_importance.py` | 标准化验证集置换重要性 | 10 折；原示例 MLP 参数同上 | 蓝色渐变横向柱图 | 同原流程 |
| SVR-PFI | `permutation_importance/SVR-permutation.py` | 标准化验证集置换重要性 | 10 折；原示例 RBF、C≈994.6 | 蓝色渐变横向柱图 | 动态参数、每折标准化、验证折置换 |
| SVR-KernelSHAP | `SHAP/KernelSHAP/SVR-KernelSHAP.py` | KernelSHAP 绝对值均值 | 10 折；每折标准化 | 橙色渐变横向柱图 | 动态参数、每折标准化、KernelSHAP |

所有原方法最终都输出平均重要性、升序索引数组和 1 为最重要的 GA 名次数组。新系统额外统一输出 JSON、CSV、PNG、每折重要性和每折 MAE/R²；文件均位于任务目录。

## 3. 超参数脚本

- `Tree__Hyperparameter_optimization.py`：Optuna 分别搜索 RF 与 GBRT，10 折，优化负 MSE，各 300 trials，写 `RF_best_params.txt`、`GBRT_best_params.txt`。
- `XGBoost_Hyperparameter_optimization.py`：XGB Pipeline，10 折负 MSE，Optuna 300 trials，写 `XGBoost_best_params.txt`。
- `MLP_Hyperparameter_optimization.py`：StandardScaler + MLP Pipeline，搜索 1–2 层、激活、solver、alpha、学习率，10 折负 MSE，300 trials。
- `SVR.py`：StandardScaler + SVR，搜索 kernel/C/epsilon/gamma，10 折负 MSE，300 trials。

新系统以小型 `GridSearchCV` 替代外部 Optuna 依赖，但搜索中心保留原脚本的模型与数量级。默认快速模式为 3 折小网格；完整模式扩大网格和折数。每个模型另用固定种子 1412 的 80/20 留出集记录 MAE、R²、样本数、候选数、最优参数和错误。

## 4. 汇总、GA 与统计脚本

### `feature_importance_summary/summary_of_feature_importance.py`

输入是脚本内写死的 22 个升序索引数组。它把索引位置转成方法×特征排名矩阵，计算 `1 - rank/(N-1)`，按平均相对重要性决定横轴顺序，使用 14 色蓝绿黄红渐变、白色格线、无刻度 high/low 色条，保存 `Feature_Importance_Heatmap.pdf`。新系统由实际方法结果动态构造矩阵，按特征/方法数量自适应尺寸，保留配色与网格风格。

### `GA_algorithm/GA.py` 与 `all_sort.xlsx`

工作簿 `Sheet1` 为 73×23：第一列是 72 个特征名，后 22 列是方法的 GA 名次（1 最重要）。脚本：

1. 计算方法列之间的 Spearman 绝对相关矩阵；
2. 构造以反对角线为中心、每格 0.04 衰减的目标矩阵；
3. 对高于 0.5 与低于 0.5 的区域采用单侧平方惩罚；
4. 默认 600 个体、最多 5000 代、OX crossover、交换突变、80 代停滞早停；
5. 再做交换式 2-opt 精化；
6. 用固定 10 档蓝红色图分别输出目标与实际 Spearman 热图 PNG/PDF。

新系统直接使用本次 22 方法的 GA 名次，不依赖工作簿；完整模式保留原 GA 规模，快速模式缩减为 80 个体/250 代/35 代早停。动态分簇按 GA 顺序比较每个方法与左右邻居的相关性，边界方法归向唯一邻居，再取这些邻接关系的连通分量。

### `Test_statistic/Group_analysis.py`

原输入同 `all_sort.xlsx`，但 9 个方法组和 14 个领域标签写死。每个特征在每个方法上计算：

```text
(其他特征中的最佳名次 - 当前特征名次) / (特征数 - 1)
```

再对“方法维度”的领先幅度做 50,000 次有放回 Bootstrap，取均值和 95% 百分位置信区间。图为 3×3 森林图：深蓝点、灰误差线、虚线网格、反向 x 轴。新系统保持该统计量和绘图语义，分组由 GA 动态产生；快速模式 2,000 次，完整模式 50,000 次。

### `Test_statistic/feature_importance.py`

对全部方法重复同一 Bootstrap 统计，并把平均值最高的 10 个和最低的 10 个特征绘出，中间用省略号与省略数量标注；完整数据仍保留在结果表。新系统保持这一策略，并根据实际特征数动态显示省略数量。

## 5. 原项目依赖与路径问题

原脚本依赖 pandas、NumPy、Matplotlib、Seaborn、SciPy、scikit-learn、SHAP、XGBoost、Optuna 和 Excel 引擎；所有路径均是相对于“脚本所在目录运行”的固定路径，特征数固定为 72，特征 LaTeX 名、分组和输出文件名均写死。新系统不修改这些原文件，而在 `backend/` 下封装；输入、特征数、方法结果、分组和任务输出路径全部动态生成。
