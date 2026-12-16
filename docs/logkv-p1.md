# K24 分簇实验 P1

在 Ulysses 仓库根目录、原有 K12 CPT 评测环境下使用单机单卡。沿用 8K smoke 的 checkpoint 解析、K24、recent=2048、P=1024、共享顶层和 post_rope_mean。需要本地有 8K 的 niah_multikey_1 与 niah_single_2。可用 EVAL_CHECKPOINT_DIR 指定 checkpoint。

```bash
python logkv_p1.py run --fresh --with-timing
```

该命令依次启动 9 次 eval.sh，每次使用两条样本。第一次用 niah_multikey_1 校准，随后用 niah_single_2 跑四个诊断组和四个独立计时组。去掉 --with-timing 可只跑前五次。加 --plan 仅生成配置。每次都创建新目录 out/logkv_p1/matrix_*。两个样本的 prefill 包含首次执行开销，不能据此推断长上下文吞吐。

| 组别 | 直连 | 播种 | 有空位且不开簇时的路径 |
|---|---|---|---|
| A | 单位阈值 | 旧规则，关闭 seed_stop | Torch |
| B | 校准 | 旧规则，关闭 seed_stop | Torch |
| C | 校准 | 历史中心加本批种子 | Torch |
| D | 同 C | 同 C | Torch 跳过 FPS，必要时整批回退到完整规划 |

新增参数均为可选。每层每组从非冷启动 flush 的 winner 平方距离中位数再取中位数，得到正的 FP32 尺度 s_h。winner 由语义距离加位置代价选出。直连与播种阈值分别为 s_h 乘 --attach 和 --seed，要求后者不小于前者。实验入口初值为 1 和 3.5，仅供验证。历史中心模式对首个候选也做覆盖检验。空缓存保持原有首种子，已有中心时允许零开簇。未直连的 token 按原逻辑选纯语义最近中心。D 复用 C 的直连胜者和最近中心计算。对有空位的组，只有未直连的有效 token 到最近中心的平方距离严格大于播种阈值才标记回退。标记不进入提交或回放。同批存在完全没有活跃中心的组时直接走 Torch。标记回退会增加一次读回，稳定的零开簇路径复用已有读回。参考路径单独计算到活跃中心的坐标差距离以降低消减误差。

## 从统一阈值 E 运行双阈值 F

```bash
E=out/logkv_p1/matrix_a2d50f8_
python logkv_p1.py resume "$E" --warm-seed 1.75
```

- 输入为已完成且开启 PROD 审计的单阈值 C/D 目录。先核对 E 的 `run.json` 中 `seed=3.0`、`attach=1.0`。追加 `--plan` 可只读预检。实际运行不改 E，只在同级 `${E}_warm1.75` 补缺少的 C/D 诊断，不重复标定。若旧日志未记录权重目录，先设置 `EVAL_CHECKPOINT_DIR` 指向原权重。
- 每个 KV 组按归档前的活跃簇数选择播种阈值。零个中心用 `--seed`，已有中心用 `--warm-seed`，两者都要有限且至少等于 `--attach`。省略后者保持原行为。直接用 `run --table "$E/winner.json" --arms C D --seed 3.0 --warm-seed 1.75` 也可独立运行，但不会自动配对 E。旧版 Triton `diagnose` 只支持单阈值。
- 两次实验各自严格核对 C/D 分配与 PROD 汇总，再按 prompt、层、序列、KV 组和归档次序对齐两次 D 的累计质量。终端末尾与 `report.json` 的 `comparison.rows` 给出各层各次归档后的平均活跃簇数和累计 K/V 实际 SSE。变化率为 `100 × (F − E) / E`，E 为零时留空。首批为 flush 0，应优先检查是否与 E 相同。
- 只重建报告用 `python logkv_p1.py report "${E}_warm1.75"`。请保留原 E 路径。若因没有可跳过 FPS 的观测批次等原因得到 `REVIEW`，保留末尾表格和复核原因。C/D 分配或 PROD 汇总不一致时直接报错。

## 用修复后的 D 复评旧矩阵

```bash
ROOT=out/logkv_p1/matrix_jpw1m7mp
python logkv_p1.py resume "$ROOT" --redo-d --with-timing
```

可加 `--plan` 只读检查。首次运行在同级 `matrix_jpw1m7mp_torch/` 保存配置、标定表副本、新 D、计时和报告。原目录保持只读，A/B/C 直接从原目录复用，请保留原路径。缺少 A/B/C 时停止。C/D 全层分配哈希和观测层 PROD 阶梯汇总严格一致后才运行四组独立计时。重复执行同一命令只补新目录中缺少的组。

查看新目录 `report.json` 中的 `arms.D.paths`。零开簇路径记作 `torch_no_fps`，整批回退记作 `torch_fps_fallback`。旧的 `novelty_fused` 仅用于旧数据与下方历史诊断。原 C 的近距离分歧仍保留为 `REVIEW`，四组计时完成后也可能返回 2。

## 续跑已有实验

在原评测环境中指定已有的矩阵目录。普通续跑适用于只有标定、A、B、C 已完成的实验。已有旧 D 时请用上面的 `--redo-d`。

```bash
ROOT=out/logkv_p1/matrix_example
python logkv_p1.py resume "$ROOT" --with-timing --plan
python logkv_p1.py resume "$ROOT" --with-timing
```

- `resume --plan` 只读检查并列出 `Reuse` 和 `Would run`。上例缺少 D 和四组计时，共 5 次短评。去掉 `--with-timing` 只补诊断。不要加 `--fresh`。
- 续跑从原目录的 `run.json` 和 `winner.json` 恢复组别、任务、尺度与阈值。能从 `eval.log` 读出实际权重目录时会固定该路径。请保持权重文件、tokenizer 和数据与原实验一致。
- 复用时检查原始记录和 prompt 哈希。已有目录不完整或数据冲突时停止，不覆盖旧记录。若任务中断留下了不完整的组，先检查日志并将该组移出矩阵目录备份，再次续跑。已完成的计时组会跳过。
- 单步等价性判定通过、记录完整且分歧仅为 `nearest_tie` 时可以继续。此类分歧或独立镜像分歧会写入最终 `report.json` 并标为 `REVIEW`（退出码 2）。其他单步分歧或底层判定失败会中止。新诊断中两个候选簇均已活跃的直连分歧还会记录位置代价和 FP64 参考总代价，旧记录不会回填。
- 续跑 D 要求同一矩阵包含 C 并启用 PROD 阶梯审计。启动计时前，C/D 的每次分配哈希与 PROD 阶梯汇总必须严格一致。差异会中止实验。全部完成后，独立计时位于原目录 `report.json` 的 `prefill_s_without_probes`。

## 复现旧 Triton D 的分配差异

在含有完整 C、D 诊断结果的原目录上运行。命令会从分配哈希推断需要对照的层。

```bash
ROOT=out/logkv_p1/matrix_jpw1m7mp
python logkv_p1.py diagnose "$ROOT" --plan
python logkv_p1.py diagnose "$ROOT"
```

`--plan` 只读列出原始差异的 (layer, seq, flush) 和选中的层。实际诊断复用原标定表和配置，另起一次 D 短评，不运行计时。结果写入与原目录同级的 `diagnose_*/comparison.json`。该目录不会替换原 D 或改变 `resume` 的严格检查。若 C/D 完全相同则不启动评测。

- 在选中层的每次 `novelty_fused` 提交前，使用相同输入和冻结缓存分别执行完整 Torch planner 与禁用 FPS 的 Torch planner。只有原始 D 的输出会提交。诊断耗时不可用于速度评估。
- `changed_vs_D` 列出本轮未复现原 D 哈希的批次。`torch_matches_C` 检查同状态下完整 Torch 的哈希是否与原 C 相同。前序归档已经分歧时，后续的缓存状态也可能不同。
- `mismatches` 统计同状态下 D 与完整 Torch 的有效 token-group 分配差异。`no_fps_mismatches` 统计跳过 FPS 与完整 Torch 的差异。两项只统计实际对照的批次。后者为零只支持在这些批次上跳过 FPS。
- 有差异时额外运行一次带记录的 Triton kernel。仅当 `replay_exact=true` 时解读其内部决策。每批最多展示 8 条明细，计数覆盖所有差异。`winner`、`admission`、`nearest`、`torch_opened` 分别标记直连候选不同、直连状态不同、未直连最近中心不同、Torch 分给了新簇。间距和阈值余量用于排查数值边界，不能单独证明舍入误差。

## 结果与限制

- winner.json 保存尺度、跨 flush 的 IQR、可用时的批内 IQR 和仅限冷启动的播种回放。用 python logkv_p1.py calibrate 可读取旧 OFF 目录 out/routing_smoke/k24_qcylfjhe，生成 out/logkv_p1/winner.json。旧数据缺少 token 哈希，只支持探索。多次归档需要重新跑模型。
- report.json 汇总实际归档进度、占用、有效簇占比、直连、分派、耗时和 PROD 的 K/V 误差。诊断时长含额外工作，比较 prefill 使用 prefill_s_without_probes。可用 python logkv_p1.py report 加运行目录重新汇总。
- 每组校验截断后 token 哈希、样本与校准集不重复、路由等价、C/D 逐次分配哈希。36 层均记录路由统计。第 0、8、16、24、32 层额外核对独立模拟、实际提交驱动的 PROD 阶梯、共享顶层和副本池。副本不计入归档质量。误差按各样本末次归档汇总，同时单列第 0 层及排除它的结果。PROD 审计会在 CPU 暂存当前序列的原始样本，仅用于短诊断。
- REVIEW 退出码为 2。缺少校准哈希、启用 D 但缺少 C、观测层缺少 CUDA 部分容量零开簇或混合容量证据、关闭阶梯审计都会提示复核。PASS 只验证本次覆盖和一致性。若 8K 输入没有触发混合容量路径，另跑 python -m pytest -q tests/test_log_kv_p1.py -k mixed_lanes 可检查人工构造的 CUDA 边界情形，不能替代实测覆盖。
- 本轮不进行簇回收、迁移或 S1/S3 阶梯对照。旧 ID 的历史摘要和新一代共用标签可能导致跨代合并，严格分代又可能让满载共享层没有可合并的同属条目。该问题留待后续设计。

## Phase 2.7 首批与换文新簇复核

在仓库根目录执行一次。输入为完整的 Phase 2 B/E 目录，包含合并日志和 `stage1/`。脚本只读数据并打印简报，不加载模型，不依赖第三方 Python 包。

```bash
CUDA_VISIBLE_DEVICES="" bash diag.sh phase27.py out/gate_be32k_pair1_8gpu
```

- **冷启动**按层和 KV 组追踪 B、E 首批种子，仅保留两条独立前缀。首批空位按编号依次分配，`1-20` 和 `21-24` 是 FPS 选种顺序。只统计实际开出的簇。后续观察 f=1–7，止于换文前。
- **边界**固定 E 在 d=0 新开的簇，与同层同组在 d=0 前已存在的全部旧簇比较，保留零流入旧簇。后续观察 d=1–6，期间新开的簇不加入这两组。AA、BB 为续写对照。新簇份额以 36 层全部分配为分母，`new > old` 逐组比较平均每簇流入，依次为 d=0、后六批合计、d=6。
- **成员数**中 `first` 为起始批流入量的四分位数，含新簇种子自身。`=1%` 和 `<=4%` 为仅一名和至多四名成员的比例。`tiny` 只跟踪起始批至多四名成员的新簇，四是描述性分组，不是开簇阈值。`later/fed/last` 分别为后续累计流入、有流入批数、末批流入的中位数。`idle%/noDir%` 是后续完全无流入、完全无直连的簇占比。后者仍可能接收孤立 token。
- **重建**只看换文时 E 开簇的层组，单列 L0。每组分别计算新旧簇累计后缀 SSE 除以各自后缀成员数，再汇总新旧比值的中位数，旧簇无成员或零误差时跳过。E−B 使用同一层组各自全部后缀的 NMSE，按组取中位数，负值表示 E 更低，括号为改善数/可用数。d=6 的 `rho` 在每层内比较各组 d=0 新簇的平均累计成员数与整组 E−B 后缀 NMSE 的 Spearman 相关，方括号为组数。负值表示规模较大时差值较低。少于三组或无变化时记为 NA。
- 新旧簇接收的成员不同，E、B 的前缀状态也不同。低误差可能来自小簇尚未压缩。先结合后续复用判断是否值得在固定开簇数下更换选种规则，这些统计不能给出单个新簇的因果收益，也不能推算 K36 的效果。
