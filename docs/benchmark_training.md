# Planning a benchmark run

Use `bash train.sh` from the repository root. The default is a preview. It prints one JSON object per job to stdout and the totals to stderr. Previewing creates no files, loads no data and launches no training processes.

## Preview the grid

```bash
bash train.sh --dry-run
bash train.sh --dry-run --seed-pair 2 13 --seed-pair 3 13
bash train.sh --dry-run --algorithms UDT BC --envs hopper-medium-replay-v2 --modes random --tags obs rew --seed-pair 2 13
```

The three examples produce 486, 972 and 4 jobs. Each pair lists the training seed first and the corruption seed second. Repeating a corruption seed holds the dataset corruption fixed across training seeds. Only the specified pairs run. Seeds must be unsigned 32-bit integers. The implicit pair `2 13` is for preview only. Use `bash train.sh --help` to list valid choices.

One full grid covers nine algorithms, nine environments, random and adversarial corruption, and observation, action and reward. Each job saves ten numbered checkpoints. The default preview therefore lists 4,860 checkpoints and zero training scores. For the eight-baseline experiment including Clean, use the seven-condition preview below.

## Execution and results

Execution requires both `--execute` and an explicit `--seed-pair TRAIN CORRUPTION`. Use the same filters as the preview and remove `--dry-run`. The launcher starts one CUDA job at a time, uses the active Python interpreter, disables W&B and enables model saving. Corrupted runs keep the 0.3 training corruption probability. Clean and corrupted runs both skip rollouts. The training command omits `eval_seed`. The learner still uses its original dataset, update schedule, loss and logging.

### Save first, evaluate separately

The benchmark saves the last ten scheduled policies and their SHA-256 digests without choosing a winner. DT, RDT and DeFog save epochs 10 through 100 in increments of 10. BC, RBC, CQL, RIQL and UWMSG save epochs 910 through 1000 at the same interval. The optional historical UDT entry follows the DT schedule. The file format is unchanged.

Keep the whole run directory for [separate evaluation](fixed_eval.md). Future PBC scoring should retain each epoch and target return separately and match the model digest. The current NSAOP evaluator does not implement PBC. Omitting rollouts can change the random draws used by later updates even with identical seeds. Retain the commit and training mode of historical runs such as BENCH-001.

Only use `--training-eval` to reproduce the old diagnostics (Clean for clean runs, NSAOP for corrupted runs). The bounded smoke tests opt in explicitly. Direct calls to algorithm modules keep their previous defaults. For checkpoint-only training outside the launcher, use `--save_model True --checkpoint_only True --eval_attack False` and leave debug evaluation off.

Use `--dataset-path` to override the algorithms' local dataset root. The existing corruption cache lives under that root. Each execution gets a fresh directory under `results/benchmark/` or the supplied `--output-root`. Relative overrides resolve from the caller's directory. Keep the output local.

| File | Contents |
| --- | --- |
| `plan.jsonl` | Entire plan, including argument vectors, both seeds and the console log for each job |
| `progress.jsonl` | Start time, initial Git HEAD when available, job events, exit codes, failure reasons and successful run directories |
| `<job_id>/console.log` | Worker stdout and stderr |
| `<job_id>/<algorithm>/<env>/<run>/` | Parameters, training progress, numbered models and `checkpoints.jsonl` by default |

The worker strictly reloads all ten policies, checks for non-finite parameters and compares the digests. After a zero exit, the launcher checks the saved identity, schedule, index and files. The default run produces no training score files or best-model summaries. A failed job stops the batch. Only a fully successful batch records `batch_completed`. A fresh invocation starts a new batch with the chosen filters. It does not resume or overwrite an old one. No score selection or post-training evaluation runs automatically.

## Seven conditions for the eight baselines

Request `clean` explicitly. The launcher keeps the original nine-algorithm,
six-condition grid when no modes are specified. A request containing `clean`
defaults to DT, RDT, DeFog, BC, RBC, CQL, RIQL and UWMSG. The legacy UDT
entry point remains outside this comparison.

```bash
# Preview only the additional control runs for the first three pairs.
bash train.sh --dry-run --modes clean --seed-pair 0 1000 --seed-pair 1 1001 --seed-pair 2 1002

# Preview all seven conditions for one pair.
bash train.sh --dry-run --modes clean random adversarial --seed-pair 0 1000
```

| Scope | Jobs | Numbered checkpoints | Training score rows |
| --- | ---: | ---: | ---: |
| Clean only, one pair | 72 | 720 | 0 |
| All seven, one pair | 504 | 5,040 | 0 |
| All seven, first three pairs | 1,512 | 15,120 | 0 |
| All seven, five pairs | 2,520 | 25,200 | 0 |

Use the same local input root as the paired corrupted jobs. Each training seed
has one clean job per algorithm and environment. Supply one pair per training
seed. The paired corruption seed identifies the comparison group and generates
no noise. In a mixed grid, `--tags` filters only the two corrupted modes. A
clean-only request rejects `--tags`. To add controls to an existing batch,
request only `clean` and check local progress first. The launcher does not
deduplicate across invocations.

The plan labels the condition `clean`. The worker sets the native training mode
and tag to `none`, the corruption rate and all input perturbation amplitudes to
zero. It skips training corruption and its cache. Dataset fractions, preprocessing, network defaults, epoch schedules,
and per-environment settings follow the original algorithm. Zero amplitudes
are in place before the algorithm resolves any component-dependent settings.
For example, clean RBC uses `wmse_coef=1`, RIQL uses `sigma=1`,
`quantile=0.25` and five critics, and UWMSG uses `uncertainty_ratio=0.7`.
RDT keeps its native environment rules, including the Kitchen correction rule.
The clean control compares training recipes. Some corrupted recipes have
different hyperparameters, so score differences can reflect both the data and
the recipe.

### Reuse the same clean policies

For later independent evaluation, supply the exact training pair and directory
containing `params.json` and the ten numbered policies. The following example
runs the existing checkpoint evaluator when invoked. Replace the three path
and component variables with local values. Supported components are `obs`,
`act` and `rew`.

```bash
python -B clean_baseline.py --algorithm DT --env hopper-medium-replay-v2 \
  --seed 0 --corruption_seed 1000 --eval_seed 2000 \
  --dataset_path "$INPUT_ROOT" --checkpoint_dir "$CLEAN_RUN" \
  --eval-component "$COMPONENT"
```

Repeat with the same checkpoint directory and evaluation seed for each test
component. The evaluator verifies the clean training identity before applying
the test component to a copy. In the evaluation rows, `corruption_mode=none`
identifies clean training and `corruption_tag` identifies the test component.
There is one fresh result directory per invocation. The four existing
conditions are clean, random, adversarial and NSAOP drift. Count the repeated
clean reference once when aggregating by policy. Preserve the separate target
returns and all ten epochs. A future PBC evaluation requires its own protocol.
