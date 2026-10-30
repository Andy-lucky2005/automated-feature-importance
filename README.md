# Feature Insight

面向回归任务的通用自动化特征重要性分析系统。项目把原有钙钛矿研究脚本整理为可本地运行、可通过 Docker 部署的 FastAPI Web 应用，同时保留原始算法脚本和完整版分析链路。

系统一次运行可完成数据校验、6 类回归模型寻优、22 种特征重要性方法、交叉验证、模型评估、特征排序汇总、遗传算法（GA）排序与动态分簇，以及 Bootstrap 置信区间分析。

> 隐私设计：上传数据和结果只存在于当前临时会话中，不使用数据库或项目内持久目录。原始上传解析后立即删除；结果在用户结束会话、服务关闭或 TTL 到期后清除。刷新页面会丢失会话凭证，请提前下载结果。

## 功能

- 自动识别“样本为行”和“变量为行”的两种表格方向。
- 支持 XLSX、XLS、CSV、TSV，自动检查重复列、非数值列、常量特征、缺失值和无效目标。
- 模型：Random Forest、GBRT、XGBoost、Linear Regression、MLP、SVR。
- 指标：R²、RMSE、MAE、最优参数、候选数、训练/测试样本数和交叉验证折数。
- 22 种方法：Pearson、Spearman、MI、MDI、PFI、KernelSHAP、TreeSHAP、线性回归系数等。
- GA：保留原目标矩阵、单侧平方损失、OX crossover、交换突变、早停和 2-opt 精化思路。
- Bootstrap：对方法维度重采样，输出领先优势和 95% 置信区间。
- 中文响应式界面：系统说明书、每个功能区的解释、移动端适配、受保护文件下载。

## 快速模式与完整版

| 计算环节 | 快速模式 | 完整版模型 |
|---|---:|---:|
| 适用场景 | 在线体验、初步探索、小规模测试 | 正式分析、完整建模、更可靠输出 |
| 寻优交叉验证 | 最多 3 折、精简网格 | 最多 10 折、扩展网格 |
| 方法交叉验证 | 最多 3 折 | 最多 10 折 |
| PFI 重复次数 | 5 | 50 |
| KernelSHAP | 背景最多 12；每折解释最多 8 个样本；最多 40 次采样 | 背景最多 50；每折解释最多 50 个样本；100 次采样 |
| GA | 80 个体、250 代、35 代停滞早停 | 600 个体、5,000 代、80 代停滞早停 |
| Bootstrap | 2,000 次 | 50,000 次 |

两种模式都运行相同的 22 种方法、模型族、排序汇总、GA 和 Bootstrap。快速模式只缩减计算预算，不改变核心方法定义；完整版继续保留原设计的十折方法流程、完整置换重要性、SHAP、GA 与统计分析。

## 数据格式

推荐格式是每行一个样本：

| sample_id | target | feature_a | feature_b |
|---|---:|---:|---:|
| S001 | 1.52 | 0.31 | 12.4 |
| S002 | 1.67 | 0.28 | 11.9 |

- 第 1 列：样本标识。
- 第 2 列：连续数值目标。
- 第 3 列起：数值特征。
- 至少需要 8 个有效样本和 2 个有效特征。

也支持每行一个变量的转置格式。第一列必须是变量名，目标行需命名为 `target`、`y`、`label`、`response` 或 `bandgap`。

缺失目标样本会被删除；缺失特征值使用列中位数填补；常量特征会被移除。重复特征名、全空特征和常量目标会返回明确错误。

## 本地运行

推荐 Python 3.11 或 3.12。完整依赖包含 SHAP 和 XGBoost，首次安装需要一些时间。

```powershell
git clone <your-repository-url>
cd Feature_analysis_perovskite
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000`。Windows 也可运行 `start.ps1` 或双击 `start.bat`。前端由 FastAPI 直接托管，不需要 Node.js 或单独构建。

## Docker 运行

```bash
docker build -t feature-insight .
docker run --rm -p 8000:8000 \
  -e FI_JOB_TTL_SECONDS=3600 \
  -e FI_MAX_CONCURRENT_JOBS=2 \
  feature-insight
```

或使用 `docker compose up --build`。打开 `http://127.0.0.1:8000`。

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---:|---|
| `PORT` | `8000` | 容器监听端口 |
| `FI_JOB_TTL_SECONDS` | `3600` | 最后访问后临时任务最多保留秒数 |
| `FI_MAX_CONCURRENT_JOBS` | `2` | 同一实例并行工作线程数 |
| `FI_MAX_UPLOAD_MB` | `100` | 单文件上传上限 |
| `FI_TEMP_ROOT` | 系统随机临时目录 | 临时父目录；应用只使用其中的 `feature-insight-jobs` 子目录 |
| `FI_CORS_ORIGINS` | 空 | 前后端分离时允许的来源，逗号分隔；同源部署无需设置 |

应用不自动读取 `.env` 文件。可参考 [.env.example](.env.example)，通过 shell、Docker Compose 或部署平台控制台注入变量。应用只清理 `FI_TEMP_ROOT/feature-insight-jobs` 中符合任务 ID 格式的子目录；仍建议将它指向系统临时父目录。

## 会话隔离与数据生命周期

```text
上传 -> 随机 job_id + 随机会话令牌 -> 独立临时目录
     -> 表格解析进内存 -> 立即删除原始上传
     -> 临时图表/表格 -> 仅持令牌的当前页面可访问
     -> 主动结束 / TTL / 服务关闭 -> 递归清理临时目录
```

- 会话令牌只在当前页面 JavaScript 内存中保存，不写入 `localStorage`、Cookie、日志或数据库。
- 服务端只在进程内保存令牌哈希；其他用户即使知道任务 ID 也不能读取状态、日志、结果或文件。
- API 不提供全局任务列表；所有任务接口要求 `X-Session-Token`。
- 所有响应带 `Cache-Control: no-store`；受保护图片先鉴权再生成浏览器内存 Blob URL。
- 原始上传在解析完成后删除，异常退出路径也会兜底删除。
- 进程正常关闭时清除所有任务；启动指定临时根目录时会清除异常退出留下的旧内容。
- 页面刷新无法恢复任务。这是主动的隐私取舍，不是结果持久化系统。

浏览器关闭事件不是绝对可靠，因此服务端 TTL 是最终兜底。若部署在容器平台，请使用临时文件系统，不要挂载持久磁盘。

## 结果说明

- **R²**：解释目标方差的比例，越接近 1 越好；负值表示不如预测均值。
- **RMSE**：均方根误差，对较大误差更敏感，越低越好。
- **MAE**：平均绝对误差，越低越好；与目标变量单位相同。
- **特征重要性**：表示特征与模型预测的关联或依赖，不等同于因果关系。
- **汇总热图**：将各方法转换为相对排名，观察结论是否跨方法一致。
- **GA 方法簇**：把排名行为相近的方法排列和分组，不表示某一簇必然更可靠。
- **Bootstrap 区间**：估计领先优势的不确定性；区间跨越 0 表示证据不稳定。

## 项目结构

```text
backend/
  app.py                      FastAPI、隐私响应头和会话 API
  analysis/                   数据加载、寻优、22 方法、GA、Bootstrap、导出
  jobs/manager.py             临时目录、会话鉴权、并发、TTL 与清理
frontend/                     零构建 HTML / CSS / JavaScript UI
docs/
  DEPLOYMENT.md               多平台部署、配置、成本与安全说明
  PROJECT_UNDERSTANDING.md    原脚本逐项映射与算法依据
tests/                        数据加载、统计与 API 隔离测试
Hyperparameter_optimization/  原始寻优脚本
SHAP/ MDI/ permutation_importance/ ...
                              原始研究脚本，保留作方法溯源
```

原脚本和工程化实现的逐项关系见 [docs/PROJECT_UNDERSTANDING.md](docs/PROJECT_UNDERSTANDING.md)。

## API

除健康检查和创建任务外，均需请求头 `X-Session-Token: <session_token>`。

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health` | 健康、TTL 和并发配置 |
| `POST` | `/api/jobs` | multipart：`file`、`mode=fast/full`；返回临时令牌 |
| `GET` | `/api/jobs/{job_id}` | 会话任务状态 |
| `GET` | `/api/jobs/{job_id}/logs?after=0` | 增量日志 |
| `GET` | `/api/jobs/{job_id}/result` | 结构化结果 |
| `GET` | `/api/jobs/{job_id}/files/{path}` | 下载临时文件 |
| `DELETE` | `/api/jobs/{job_id}` | 结束会话并清除数据 |

## 部署

推荐顺序：

1. **单台 VPS / 云主机 + Docker**：最适合完整版，资源和生命周期最可控。
2. **Render / Railway / Fly.io 的单实例容器**：部署简单，适合快速模式和中小流量。
3. **Google Cloud Run 单实例配置**：按使用付费，适合间歇性体验；冷启动和请求路由需注意。
4. **Hugging Face Spaces Docker**：适合公开演示，免费资源通常只建议快速模式。

详细步骤、平台优缺点、环境变量、反向代理、单实例约束和粗略成本见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

> 当前会话凭证和任务调度都在单个应用进程内。线上请运行一个 Uvicorn worker、单副本；不要直接水平扩容。若未来需要多副本，应引入带 TTL 的外部任务/凭证协调层并重新进行隐私威胁建模。

## 验证

```bash
python -m compileall -q backend tests
python -m pytest -q
```

测试覆盖两种数据方向、GA/Bootstrap 数值、上传与状态、缺失/错误凭证、跨会话隔离和主动删除。

## 常见问题

**为什么刷新后结果消失？**  
会话凭证故意只保存在页面内存中，刷新即不可恢复，以避免浏览器长期保留访问凭证。

**完整版为什么很慢？**  
十折交叉验证会重复训练，KernelSHAP 还会对多个模型和验证样本做采样解释。72 个特征的完整任务可能需要几十分钟到数小时。

**为什么 R² 是负数？**  
说明模型在该留出集上不如直接预测目标均值，常见于样本少、噪声大、分布漂移或特征预测力弱的情况。

**某个方法失败会怎样？**  
失败会记录在结果和日志中，其他方法继续运行；只要成功方法足够，汇总、GA 与 Bootstrap 仍会执行。

**适合分类任务吗？**  
当前模型和指标面向连续目标回归，不支持分类。

**线上可以保存历史结果吗？**  
本版本明确不保存。如果业务需要历史记录，应另行设计账号、加密、授权、删除策略和合规流程，不应直接修改临时目录为持久磁盘。

## 安全边界

本项目提供会话级隔离和临时生命周期，但不是多租户合规认证产品。生产部署仍需 HTTPS、请求大小限制、速率限制、CPU/内存配额、依赖漏洞扫描、访问日志脱敏和平台级监控。不要上传法律或组织政策禁止处理的数据。

## License

[MIT](LICENSE)
