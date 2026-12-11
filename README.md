# pretrain-depth-efficiency

**When does pretraining make multi-step reasoning cheap to learn?**
NYU DS-GA 1011（Fundamentals of NLP）期末项目。

我们取 Pythia-160M（deduped）在预训练过程中的 15 个快照，对每个快照分别用 16 / 64 / 256 / 1024 条标注数据做 SFT，学习 bAbI 的 Task 1/2/3（分别需要 1/2/3 条线索），测量"学会每种推理需要多少标注数据"如何随预训练变化。

| 研究问题 | 回答它的分析 |
|---|---|
| RQ1 什么时候：C1/C2/C3 各自在预训练的什么时候变得"便宜"？是先后出现还是同时出现？ | A1 |
| RQ2 真的会吗：后期的进步是真的会推理了，还是靠捷径？ | A2（主）、A4（辅） |
| RQ3 越多越好吗：预训练到最后阶段，模型会不会反而更难微调？ | A3 |

完整动机、文献和设计理由见组内的《项目行动指南》。本 README 只讲**怎么跑**。

## 目录

```
src/pde/            核心代码
  config.py         所有常量：快照、N、seed、学习率候选、训练设置、GPU 分卡
  babi.py           解析 bAbI、按 seed 嵌套抽样、固定 dev 子集
  tracker.py        状态追踪器（规则脚本，不是模型）：谁在哪、东西在谁手上、物体轨迹
  shortcuts.py      三条捷径规则 S1/S2/S3，给测试题打"捷径可解 / 捷径失败"标签
  errors.py         错误类型分类（A4）
  formatting.py     prompt 格式、只在答案上算 loss 的 label、超长时从故事开头整句截断
  evaluate.py       dev：候选排序准确率；test：greedy 生成 exact match（主指标）+ 候选排序
  train.py          一次 SFT（early stopping），写出逐题预测
  metrics.py        AULC、G(t)、t50、N*、bootstrap、logistic 中点
  lrtable.py        读写学习率表
scripts/
  download_babi.sh          下载 bAbI，复制 en-valid-10k 的 Task 1-3 到 data/babi/
  download_checkpoints.py   预下载 15 个快照（约 6 GB）
  check_data.py             E0 数据检查 + 生成测试题的捷径标签
  run_grid.py               跑某个实验在某张卡上的全部 SFT（已完成的自动跳过）
  select_lr.py              E1：选学习率，写 results/lr_table.json
analysis/                   A1-A4（只用 CPU）
tests/                      单元测试 + 端到端冒烟测试（CPU 即可）
results/                    所有输出（不进 git）
```

## 环境

```bash
pip install -r requirements.txt
pip install -e .                 # 可选；脚本本身会把 src/ 加进路径
python -m pytest -q tests        # CPU 上约 1 分钟，全部应通过
```

GPU：A100 / L4 / A10 用 bf16；T4 / V100 自动改用 fp16 + loss scaling。

## 实验步骤（和行动指南的 E0–E3、A1–A4 一一对应）

### E0 准备 + pilot

```bash
bash scripts/download_babi.sh
python scripts/check_data.py              # 必须全部 OK，见下方检查清单
python scripts/download_checkpoints.py    # 或 --card K 只下载自己卡上的快照
python scripts/run_grid.py --exp pilot    # step0 和 step143000，N=1024，lr 1e-4，共 2 次
```

pilot 要看：① step143000 在三个任务上都明显高于 step0；② `results/runs/*.meta.json` 里的 `train_seconds`，用它修正总时间估计；③ 如果 step143000 的 Task 3 只有捷径规则的水平（见 `check_data.py` 第 5 部分），先停下来讨论是否换 410M。

### E1 学习率选择

```bash
python scripts/run_grid.py --exp e1a --card K   # 3 人各跑一张卡，共 36 次
python scripts/select_lr.py                      # 打印 E1a 检查结果，写 lr_table.json
python scripts/run_grid.py --exp e1b --card K   # 其余 12 个快照，N=256，共 48 次
python scripts/select_lr.py                      # 再跑一次，补全学习率表
```

规则：每个快照用 4 个学习率（1e-5、3e-5、1e-4、3e-4），在 N=256、seed 0 上按 dev 准确率选最优。E1a 检查这个选择在 N=16 和 N=1024 上是否也差不多最优（差距不超过 1 个百分点）。如果不是，`select_lr.py` 会提示改为按（快照, N）选，这时运行 `run_grid.py --exp e1b --all-n`。

### E3 删掉问题的基线（E1a 完成后即可跑，可与 E1b、E2 并行）

```bash
python scripts/run_grid.py --exp e3 --card 2     # step0 / step143000，N=1024，3 seed，共 6 次
```

### E2 主实验网格

```bash
python scripts/run_grid.py --exp e2 --card K     # 每张卡 5 个快照 × 4 N × 3 seed = 60 次
```

某个快照的学习率一确定，就可以先跑它的 E2：跑完 `select_lr.py` 后重新执行上面的命令，已完成的会自动跳过。加 `--dry-run` 可以只看待跑列表。

| 卡 | 快照 |
|---|---|
| 1 | 0, 256, 2000, 16000, 100000 |
| 2 | 64, 1000, 8000, 64000, 120000 |
| 3 | 512, 4000, 32000, 80000, 143000 |

三个人的 `results/runs/` 最后合并到一起即可。文件名本身包含全部设置，不会冲突。

### A1–A4 分析（CPU）

```bash
python analysis/a1_timing.py      # RQ1：t50 + 区间、Δ 的区间、N*、主图
python analysis/a2_shortcuts.py   # RQ2：基线表、两组题的曲线和 t50
python analysis/a3_late.py        # RQ3：最后 5 个快照的走势
python analysis/a4_errors.py      # 错误类型 + 线索距离
```

输出在 `results/tables/`（csv）和 `results/figures/`（png + pdf）。默认指标是 greedy 生成的 exact match，加 `--metric rank` 可改看候选排序准确率。

### 时间不够时

`run_grid.py` 的每个实验都可以加 `--reduced`：9 个快照、2 个 seed、3 个学习率，总共约 100 次训练。

## 共用的训练设置（`src/pde/config.py`）

| 项目 | 值 |
|---|---|
| 优化器 | AdamW，weight decay 0.01，梯度裁剪 1.0，全参数微调 |
| batch | 32（显存不够时用 `--micro-batch 8` 做梯度累积，效果等价） |
| 学习率 | warmup 50 步后保持不变；数值由 E1 决定 |
| early stopping | 每 25 步在 dev（每任务 300 题，所有实验共用）上评估；连续 8 次没有提升就停；最少 100 步，最多 3000 步；保留 dev 最好的那一步 |
| 输入长度 | 默认最长 2048 token；超长时从故事开头整句删除，问题始终保留。meta 里会记录截断数和支持句被截掉的数量 |
| 评估 | test 上 greedy 生成（最多 3 个 token，遇到 eos 或换行停止），取第一个词做 exact match；同时记录 6 个候选词里得分最高的 |

## 检查清单

- `check_data.py` 第 2 部分：状态追踪器和官方答案 **100% 一致**（train / valid / test 都要）。如果有不一致，它会打印没覆盖到的句式，补进 `tracker.py` 的正则即可。捷径规则和错误分类都依赖追踪器。
- `check_data.py` 第 3 部分：所有答案词都是**单个 token**（候选排序需要）。
- `check_data.py` 第 4 部分：看 p95 / max 长度，必要时调整 `--max-len`。
- 每次训练的 `meta.json`：`n_support_lost` 应为 0 或接近 0。

## 输出文件格式

`results/runs/{variant}_step{ckpt}_N{N}_s{seed}_lr{lr}.jsonl`：每道测试题一行，字段为 `ckpt, N, seed, lr, variant, task, qid, gold, pred_gen, pred_rank`。
同名的 `.meta.json` 记录 `best_step, dev_acc, test_acc, train_seconds, history` 等。meta 文件最后写入，所以它存在就说明这次训练已完成。
