# 图 5　语义压缩下的注意力保真度

## ModelArts 单卡验证

将解压后的 `LogKV-Figure5-128K` 目录作为作业代码目录。申请单机一张 80 GB GPU，使用与图 4 相同的镜像和数据挂载。压缩包自带所需的项目代码和 YAML，启动时由 `diag.sh` 激活 `/home/ma-user/anaconda3` 下的 `torch218` 环境。无需拉取仓库、下载权重或训练。

```bash
bash run_figure5_128k.sh
```

默认选择图 4 的第一篇符合 512K 条件的独立 PG19 文档，取前 131,072 个 token 作历史，紧随其后的 32 个 token 作查询。按 128K 档使用 K12 CPT 权重、K24 P3、B′=356、W=P=2,048、YaRN 系数 4、32K 外部分块。全部 36 层正常前向，取第 0、17、35 层的所有 KV 组做诊断，层号从 0 开始，随机种子为 51429。只运行原模型一次。

默认挂载根目录为 `/home/ma-user/work/bucket-pangu-green/lihourun`。可通过下列环境变量覆盖路径。

| 变量 | 默认位置（相对于挂载根目录） |
|---|---|
| `EVAL_CHECKPOINT_DIR` | `ckpt-logKV/qwen8b-256k-ulysses-k12-gb8-2k`。可指向含 `lit_model.pth` 的指定 step 目录 |
| `LONG_PPL_BOOKS` | `data/hf_cache/long_ppl_books_1m/emozilla--pg19` |
| `FIGURE5_OUTPUT` | `figure5/128k-paired-日期-时间-进程号`。可指定已有目录 |

加载器复用图 4 的分层加载逻辑，需要 PyTorch ZIP 格式的单文件 checkpoint 和支持 `mmap` 的挂载。用 `bash run_figure5_128k.sh --plan` 只检查配置。另跑 `bash run_figure5_128k.sh --identity` 可关闭置乱，检查两路成员映射、解量化摘要和指标能否复现，输出目录另建。这项对照会额外执行一次预填充。

## 怎样检查结果

同一输出目录可以重复使用。采集完成时覆盖同名 CSV 和 `run.json`，绘图时覆盖同名图片，其他文件保留。重跑会重新计算全部文档。

作业日志会打印各层的入层批次和改变簇标签的数量。每个目录有以下文件。

| 文件 | 核对内容 |
|---|---|
| `run.json` | 实际权重目录、模型尺寸、配置、各层 `changed/total`、耗时和 CUDA 分配与预留峰值。用 `figure4_prefix_sha256` 对照图 4 的 `document_sha256`，`document_sha256` 和 `query_sha256` 分别记录本次历史和查询的 token 哈希 |
| `fig5a.csv`、`fig5a_documents.csv` | 按质量桶的 logit 绝对误差及逐文档值，`matched` 是匹配后的等效条目数。无共同质量的桶留空 |
| `fig5b.csv`、`fig5b_documents.csv` | 各层输出相对 L₂ 误差及逐文档值。表中用小数，图中显示百分比。参考输出能量为零则留空 |
| `figure5.png`、`figure5.pdf`、`figure5.svg` | 两个面板。单篇、部分层和 128K 结果均标为 SMOKE，关闭置乱时标为 IDENTITY CHECK |

两表的 `delta = shuffled − semantic`，正值表示该点的原路由误差较小。按有效配对文档等权平均。至少两篇有效文档才会计算 5,000 次配对 bootstrap，`lo/hi` 为差值的逐点 95% 区间，阴影显示各路线自己的区间。单篇只适合检查实现和观察方向，不能估计跨文档不确定性。该实验不测答题准确率。

若仅绘图环境缺少 Matplotlib，已保存的数值无需重算。复制结果目录，在具备 Matplotlib 的环境中于代码根目录执行 `python plot_logkv_figure5.py <结果目录>`。

## 计算口径

从同一次前向截取按原位置旋转后的 Q、K 和原始 V。完整历史的 K/V 仅在诊断层临时保存，不写入结果文件。固定原路由的精确池选择、近期窗口、实际入层批次及每批的真实 K/V。每个文档、模型层、KV 组和批次分别置乱有效成员的簇标签，检查每簇流入数不变。两路按原始位置顺序提交，分别执行真实切分、重插、共享层合并和 INT8 量化。只有原路由决定后续隐藏状态。

在查询块写入前读取两路快照。图 5(a) 按实际成员集合计算每个摘要的 `|logsumexp(q·kᵢ/√d) − (q·kₛ/√d + ln w)|`，先对其查询位置和对应查询头平均。每篇文档内按精确 w 取两侧条目数的较小值作为权重，65+ 桶也须匹配精确 w。图 5(b) 的三路读取共享精确池实际读出值、近期窗口和因果可见的查询块。参考读取用原始成员替换归档摘要。按 KV 组及每 8,192 个历史键分块计算，在每篇每层跨组、头、查询汇总平方和后计算 `√(Σ‖O−O₀‖² / Σ‖O₀‖²)`。

## 扩展采集

下例在单机 8 卡上依次采集 8 篇 512K 文档的全部 36 层，每卡承担 4 或 5 层。512K 使用 B′=358 和 YaRN 系数 16，重新预填充。若图 4 选定文档的后续 token 不足，脚本会停止并指出问题。

```bash
out=/home/ma-user/work/bucket-pangu-green/lihourun/figure5/512k-8docs && GLOO_SOCKET_IFNAME=lo bash diag.sh --torchrun --nnodes=1 --nproc-per-node=8 --master-addr=127.0.0.1 --master-port=29675 analyze_logkv_figure5.py --length 512k --documents 8 --output "$out" && bash diag.sh plot_logkv_figure5.py "$out"
```
