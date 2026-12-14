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
| D | 同 C | 同 C | Triton 标记，可能回退到 Torch |

新增参数均为可选。每层每组从非冷启动 flush 的 winner 平方距离中位数再取中位数，得到正的 FP32 尺度 s_h。winner 由语义距离加位置代价选出。直连与播种阈值分别为 s_h 乘 --attach 和 --seed，要求后者不小于前者。实验入口初值为 1 和 3.5，仅供验证。历史中心模式对首个候选也做覆盖检验。空缓存保持原有首种子，已有中心时允许零开簇。未直连的 token 按原逻辑选纯语义最近中心。保守标记只决定是否重跑 FPS，不进入提交或回放。同批存在完全没有活跃中心的组时直接走 Torch。标记回退会增加一次读回，稳定的零开簇路径复用已有读回。参考路径单独计算到活跃中心的坐标差距离以降低消减误差。

## 结果与限制

- winner.json 保存尺度、跨 flush 的 IQR、可用时的批内 IQR 和仅限冷启动的播种回放。用 python logkv_p1.py calibrate 可读取旧 OFF 目录 out/routing_smoke/k24_qcylfjhe，生成 out/logkv_p1/winner.json。旧数据缺少 token 哈希，只支持探索。多次归档需要重新跑模型。
- report.json 汇总实际归档进度、占用、有效簇占比、直连、分派、耗时和 PROD 的 K/V 误差。诊断时长含额外工作，比较 prefill 使用 prefill_s_without_probes。可用 python logkv_p1.py report 加运行目录重新汇总。
- 每组校验截断后 token 哈希、样本与校准集不重复、路由等价、C/D 逐次分配哈希。36 层均记录路由统计。第 0、8、16、24、32 层额外核对独立模拟、实际提交驱动的 PROD 阶梯、共享顶层和副本池。副本不计入归档质量。误差按各样本末次归档汇总，同时单列第 0 层及排除它的结果。PROD 审计会在 CPU 暂存当前序列的原始样本，仅用于短诊断。
- REVIEW 退出码为 2。缺少校准哈希、启用 D 但缺少 C、观测层缺少 CUDA 部分容量零开簇或混合容量证据、关闭阶梯审计都会提示复核。PASS 只验证本次覆盖和一致性。若 8K 输入没有触发混合容量路径，另跑 python -m pytest -q tests/test_log_kv_p1.py -k mixed_lanes 可检查人工构造的 CUDA 边界情形，不能替代实测覆盖。
- 本轮不进行簇回收、迁移或 S1/S3 阶梯对照。旧 ID 的历史摘要和新一代共用标签可能导致跨代合并，严格分代又可能让满载共享层没有可合并的同属条目。该问题留待后续设计。
