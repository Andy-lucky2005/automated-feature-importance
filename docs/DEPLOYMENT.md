# 部署指南

系统是单容器 FastAPI 应用，前端由同一进程托管，不需要单独的静态站点。

## 部署前决策

| 场景 | CPU | 内存 | 建议模式 |
|---|---:|---:|---|
| 个人演示、小表格 | 1–2 vCPU | 2–4 GB | 快速 |
| 多模型稳定体验 | 2–4 vCPU | 4–8 GB | 快速；限制并发 |
| 72 特征完整版 | 4–8 vCPU | 8–16 GB | 完整 |

SHAP、XGBoost 和交叉验证会同时消耗 CPU 与内存。公开实例建议 `FI_MAX_CONCURRENT_JOBS=1`，压测通过后再提高。

任务凭证、状态索引和线程池存在当前进程内，文件位于当前实例临时目录，因此必须使用一个 Uvicorn worker、一个副本、不挂载持久磁盘。需要水平扩容时，应使用具有 TTL 和加密能力的外部协调层并重新设计授权，不能只调大副本数。

## 通用 Docker 部署

```bash
docker build -t feature-insight:latest .
docker run -d --name feature-insight \
  --restart unless-stopped \
  -p 8000:8000 \
  --tmpfs /tmp:rw,noexec,nosuid,size=8g \
  -e FI_TEMP_ROOT=/tmp \
  -e FI_JOB_TTL_SECONDS=3600 \
  -e FI_MAX_CONCURRENT_JOBS=1 \
  -e FI_MAX_UPLOAD_MB=100 \
  feature-insight:latest
```

生产环境应通过 Caddy、Nginx 或云负载均衡器提供 HTTPS。反向代理上传上限需不小于 `FI_MAX_UPLOAD_MB`。

## 平台比较与成本

以下是截至 2026-07 的粗略月度区间，不含流量、税费、域名、日志和超额费用。价格变化频繁，部署前以官方计算器为准。

| 平台 | 适用场景 | 优点 | 局限 | 粗略月成本 |
|---|---|---|---|---:|
| 自有电脑/局域网 | 个人研究、离线数据 | 无额外云费用、数据可控 | 需保持开机和维护 | ¥0，另计电费 |
| VPS/云主机 | 完整版、固定访问量 | 固定资源、临时盘可控 | 需自行运维 | 2C4G 约 ¥80–300；4C8G 约 ¥200–700 |
| Render | 快速上线、公开演示 | GitHub 自动部署、HTTPS 简单 | 免费实例休眠 | 入门约 US$7–25；4–8 GB 常见 US$25–85+ |
| Railway | 原型和中低流量 | Docker 简单、按量计费 | 费用随资源时长变化 | 低使用约 US$5–20；持续 4–8 GB 常见 US$30–100+ |
| Fly.io | 需要区域选择 | 容器和区域灵活 | 配置和计费更复杂 | 小实例约 US$5–20；计算密集约 US$30–100+ |
| Google Cloud Run | 间歇访问 | 可缩到零、按使用付费 | 冷启动；本项目须单实例 | 低使用可能 US$0–10；持续计算约 US$20–150+ |
| Hugging Face Spaces | 开源公开演示 | 展示方便 | 免费资源只适合快速模式 | CPU Free 可能 US$0；升级常见 US$0.03–1+/小时 |

## Render

1. 推送仓库到 GitHub。
2. Render 选择 **New > Blueprint** 并连接仓库。
3. 平台读取根目录 `render.yaml`。
4. 保持 `numInstances: 1`，不要添加 Persistent Disk。
5. 部署后访问 `/api/health`。

免费实例只适合小数据快速体验。建议设置 `FI_MAX_CONCURRENT_JOBS=1`、`FI_JOB_TTL_SECONDS=1800`。

## Railway

1. 选择 **New Project > Deploy from GitHub repo**。
2. Railway 检测根目录 `Dockerfile`。
3. 添加环境变量，平台自动提供 `PORT`。
4. 生成公开域名，保持一个 Replica，不配置 Volume。

建议设置 Usage Limit，避免公开任务造成意外费用。

## Fly.io

```bash
fly launch --no-deploy
fly secrets set FI_JOB_TTL_SECONDS=3600 FI_MAX_CONCURRENT_JOBS=1 FI_MAX_UPLOAD_MB=100
fly scale count 1
fly scale vm shared-cpu-2x --memory 4096
fly deploy
```

不要创建 volume。内部端口为 8000，健康检查为 `/api/health`。完整版建议 dedicated CPU 和 8 GB 以上内存。

## Google Cloud Run

```bash
gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT/REPOSITORY/feature-insight
gcloud run deploy feature-insight \
  --image REGION-docker.pkg.dev/PROJECT/REPOSITORY/feature-insight \
  --region REGION \
  --allow-unauthenticated \
  --cpu 4 \
  --memory 8Gi \
  --concurrency 4 \
  --max-instances 1 \
  --timeout 3600 \
  --set-env-vars FI_JOB_TTL_SECONDS=3600,FI_MAX_CONCURRENT_JOBS=1,FI_MAX_UPLOAD_MB=100
```

`--max-instances 1` 是关键约束。Cloud Run 可能回收实例，符合临时数据目标，但正在运行的任务也会丢失。需保证长任务完成时优先选固定 VPS。

## Hugging Face Spaces

1. 新建 Space，SDK 选择 **Docker**。
2. 把仓库推送到 Space Git。
3. 在 Settings > Variables 设置并发、TTL 和上传限制。
4. 免费 CPU 实例只建议快速模式小数据体验。

Space 是公开演示平台，不应上传敏感数据。平台运营方仍属于数据处理边界。

## VPS + Caddy

```caddyfile
analysis.example.com {
    request_body {
        max_size 100MB
    }
    reverse_proxy 127.0.0.1:8000
}
```

还应配置防火墙、安全更新、容器资源限制、日志轮转和监控。日志不要记录会话令牌。

## 推荐配置

公开快速体验：

```text
FI_JOB_TTL_SECONDS=1800
FI_MAX_CONCURRENT_JOBS=1
FI_MAX_UPLOAD_MB=30
FI_TEMP_ROOT=/tmp
```

受控完整版：

```text
FI_JOB_TTL_SECONDS=14400
FI_MAX_CONCURRENT_JOBS=1
FI_MAX_UPLOAD_MB=100
FI_TEMP_ROOT=/tmp
```

TTL 从最后一次已授权访问起计算。任务运行时前端轮询会延长 TTL。不要把 TTL 当作任务运行超时，平台仍需设置 CPU、内存和容器生命周期。

## 隐私与安全检查表

- [ ] HTTPS 已启用。
- [ ] 单 worker、单副本，没有持久 Volume。
- [ ] `FI_TEMP_ROOT` 是专用临时目录，不是仓库或主目录。
- [ ] 上传、并发、CPU 和内存有上限，入口配置速率限制。
- [ ] 日志和错误跟踪不记录 `X-Session-Token`、上传或结果正文。
- [ ] 平台备份、快照和日志策略不会捕获临时目录。
- [ ] 定期更新依赖并运行漏洞扫描。
- [ ] 用户知晓基础设施提供商属于数据处理边界。

## 故障排查

- **刷新后找不到任务**：符合设计；刷新会丢失内存凭证。
- **容器重启后任务消失**：符合临时存储设计。
- **502 或进程被杀**：通常是内存不足，降低并发、改用快速模式或升级实例。
- **长时间排队**：线程池已满；先增加资源并压测，不要盲目提高并发。
- **中文图表字体异常**：Docker 已安装 Noto CJK；自建主机需安装中文字体。
- **多副本时随机 404/403**：当前版本不支持多副本，请恢复一个副本。
