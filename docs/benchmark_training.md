# Planning a benchmark run

Use `bash train.sh` from the repository root. The default is a preview. It prints one JSON object per pending job to stdout and the totals to stderr. Previewing creates no files and launches no training processes. A stage preview rechecks earlier successful outputs in the same output root.

## One-command background queue on Linux

Use a dedicated checkout, the existing offline_rl environment and the same local data root throughout. Check that the GPU is free, that the nine inputs and nine IQL models are the approved copies, and that storage and quota cover outputs and the corruption cache. Keep the accepted BENCH-001 run separately. Use one output root for the entire campaign. The commands below use this checkout's `results/benchmark`.

After approval for stage 1, run this once in the checkout. The default data root on a first start is `~/Offline_RL`. If your data lives elsewhere, append `--dataset-path "$INPUT_ROOT"` with the directory that contains `datasets/` and `original/`. Later starts reuse the recorded path.

```bash
python -B train_queue.py start
```

The script checks input files, cache and output access and a single visible CUDA device. It starts the existing two-worker scheduler in a private detached tmux session (`-L offline-rl-queue`, session `training`). When tmux is absent it uses a separate Linux session with redirected standard streams. On an interactive terminal it also displays a read-only dashboard. For a short-lived command from Codex use `python -B train_queue.py start --detach`. Wait for the launch confirmation, then check that both expected jobs appear and the logs advance. The dashboard and SSH client can close without sending a stop signal to the scheduler. The host must remain powered on and permit background user processes after logout.

| Command | Effect |
| --- | --- |
| `python -B train_queue.py check` | Check inputs and CUDA without starting training. Use the same data override as for start. |
| `python -B train_queue.py watch` | Refresh every five seconds. Ctrl+C exits the viewer only. |
| `python -B train_queue.py status` | Print a single snapshot, including the path to the local launcher log. |

The display counts distinct successful job IDs across attempts plus the one previously accepted BENCH-001 job. Stage 1 starts at 1/504, with 0/503 new successes, and the complete plan starts at 1/2,520. Each validated success contributes ten checkpoints. The viewer reads the scheduler records without rehashing model files. Per-worker epoch hints come from the tails of the console logs. Once two new jobs finish, the time estimate extrapolates the current batch's throughput. Different algorithms and environments can change the rate significantly.

The worker writes `queue.json` atomically and keeps one `queue-<token>.log` per launch. A second start for the same live stage shows its status. A failure stops further dispatch and drains any other running job. Inspect the indicated logs first. After resolving a failure or host interruption, repeat the original start command in the same checkout and environment. The scheduler revalidates previous successes and starts unfinished jobs from scratch in a new batch. It rejects inconsistent history. There is no automatic retry or boot service.

Stage 1 stops for review. Only after separate approval, `python -B train_queue.py start --stage 2` requests the remaining four seed pairs. It first rechecks stage 1. Neither stage starts PBC or training-time rollouts.

## Formal benchmark on one RTX 3090

Use one Linux launcher and one persistent output root for all eight baselines. There are two training slots **in total**, shared by DT, RDT, DeFog, BC, RBC, CQL, RIQL and UWMSG. Each slot runs an independent CUDA training process. When a worker exits and its output passes validation, the next pending job can start. A single remaining job runs on its own. Both workers inherit the same GPU selection. The numerical libraries use one thread per worker.

For read-only planning, set `INPUT_ROOT` and `OUTPUT_ROOT` to the intended local directories. Use the same paths and checkout for both stages and any restart.

```bash
bash train.sh --stage 1 --dry-run --dataset-path "${INPUT_ROOT:?}" --output-root "${OUTPUT_ROOT:?}"
bash train.sh --stage 2 --dry-run --dataset-path "${INPUT_ROOT:?}" --output-root "${OUTPUT_ROOT:?}"
```

| Stage | Training and corruption seeds | New jobs before local restarts | New numbered checkpoints |
| --- | --- | ---: | ---: |
| 1 | (0, 1000) | 503 | 5,030 |
| 2 | (1, 1001) through (4, 1004), paired in order | 2,016 | 20,160 |

Stage 1 excludes the accepted BENCH-001 job `DT_hopper-medium-replay-v2_random_obs_s0_c1000`. Keep its ten original checkpoints. Stage 1 then covers 504 jobs in total. Both stages include clean training and both corruption modes on each of the three components, with training evaluation disabled.

To run an authorized stage, replace its `--dry-run` with `--execute`. Stage 1 stops after its own queue. Review all 504 results before separately starting stage 2. Stage 2 execution rechecks the 503 new successes under the same root and refuses to start if any are missing. The human review of BENCH-001 and the stage 1 results remains separate.

Stage attempts live under `stage-1/batch.*` and `stage-2/batch.*`. Only one launcher may execute in an output root at a time. Always use the same root on the experiment host. Different roots do not share a lock or progress. On a failure, the launcher stops dispatching work, waits for any remaining worker and returns a nonzero status. Inspect the logs and resolve the failure before starting the same stage again. Earlier successful jobs are skipped only after matching the recorded plan, Git revision, output identity, training steps, finite logged losses and checkpoint hashes. A missing or damaged record stops the launch for review. Unfinished jobs start from the beginning in a fresh batch. No job is retried automatically.

## Custom previews and diagnostics

```bash
bash train.sh --dry-run
bash train.sh --dry-run --seed-pair 2 13 --seed-pair 3 13
bash train.sh --dry-run --algorithms UDT BC --envs hopper-medium-replay-v2 --modes random --tags obs rew --seed-pair 2 13
```

The three examples produce 486, 972 and 4 jobs. Each pair lists the training seed first and the corruption seed second. Repeating a corruption seed holds the dataset corruption fixed across training seeds. Only the specified pairs run. Seeds must be unsigned 32-bit integers. The implicit pair `2 13` is for preview only. Use `bash train.sh --help` to list valid choices.

One full grid covers nine algorithms, nine environments, random and adversarial corruption, and observation, action and reward. Each job saves ten numbered checkpoints. The default preview therefore lists 4,860 checkpoints and zero training scores. For the eight-baseline experiment including Clean, use the seven-condition preview below.

## Execution and results

Custom runs outside the formal stages require `--execute` and an explicit `--seed-pair TRAIN CORRUPTION`. The launcher defaults to two workers. Only custom runs accept `--workers 1` for serial diagnostics. Custom execution rejects a plan containing BENCH-001. Keep diagnostics outside the formal stage directories.

The launcher uses the active Python interpreter, disables W&B and enables model saving. Corrupted runs keep the 0.3 training corruption probability. Clean and corrupted runs both skip rollouts by default. The training command omits `eval_seed`. The learner still uses its original dataset, update schedule, loss and logging.

### Save first, evaluate separately

The benchmark saves the last ten scheduled policies and their SHA-256 digests without choosing a winner. DT, RDT and DeFog save epochs 10 through 100 in increments of 10. BC, RBC, CQL, RIQL and UWMSG save epochs 910 through 1000 at the same interval. The optional historical UDT entry follows the DT schedule. The file format is unchanged.

Keep the whole run directory for [separate evaluation](fixed_eval.md). Future PBC scoring should retain each epoch and target return separately and match the model digest. The current NSAOP evaluator does not implement PBC. Omitting rollouts can change the random draws used by later updates even with identical seeds. Retain the commit and training mode of historical runs such as BENCH-001.

Only use `--training-eval` to reproduce the old diagnostics (Clean for clean runs, NSAOP for corrupted runs). The bounded smoke tests opt in explicitly. Direct calls to algorithm modules keep their previous defaults. For checkpoint-only training outside the launcher, use `--save_model True --checkpoint_only True --eval_attack False` and leave debug evaluation off.

Use `--dataset-path` to override the algorithms' local dataset root. The existing corruption cache lives under that root. Each execution gets a fresh directory under `results/benchmark/` or the supplied `--output-root`. Relative overrides resolve from the caller's directory. Keep the output local.

| File | Contents |
| --- | --- |
| `plan.jsonl` | Entire plan, including argument vectors, both seeds and the console log for each job |
| `progress.jsonl` | Start time, Git HEAD when available, stage, worker limit, job IDs, exit codes, failure reasons and successful run directories. Match events by job ID because completion order can vary. |
| `<job_id>/console.log` | Worker stdout and stderr |
| `<job_id>/<algorithm>/<env>/<run>/` | Parameters, training progress, numbered models and `checkpoints.jsonl` by default |

The worker strictly reloads all ten policies, checks for non-finite parameters and compares the digests. After a zero exit, the launcher checks the saved identity, schedule, index and files. The default run produces no training score files or best-model summaries. Only a fully successful batch records `batch_completed`. Custom runs create a fresh batch on every invocation. No score selection or post-training evaluation runs automatically.

## Seven conditions for the eight baselines

For custom previews, request `clean` explicitly. The launcher keeps the original nine-algorithm,
six-condition grid when no modes are specified. A request containing `clean`
defaults to DT, RDT, DeFog, BC, RBC, CQL, RIQL and UWMSG. The legacy UDT
entry point remains outside this comparison.

```bash
# Preview the first pair's clean controls.
bash train.sh --dry-run --modes clean --seed-pair 0 1000

# Preview all seven conditions for one pair.
bash train.sh --dry-run --modes clean random adversarial --seed-pair 0 1000
```

| Scope | Jobs | Numbered checkpoints | Training score rows |
| --- | ---: | ---: | ---: |
| Clean only, one pair | 72 | 720 | 0 |
| All seven, one pair | 504 | 5,040 | 0 |
| All seven, last four pairs | 2,016 | 20,160 | 0 |
| All seven, five pairs | 2,520 | 25,200 | 0 |

Use the same local input root as the paired corrupted jobs. Each training seed
has one clean job per algorithm and environment. Supply one pair per training
seed. The paired corruption seed identifies the comparison group and generates
no noise. In a mixed grid, `--tags` filters only the two corrupted modes. A
clean-only request rejects `--tags`. To add controls to an existing batch,
request only `clean` and check local progress first. Only the formal stage
presets check prior batches for reusable jobs.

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
