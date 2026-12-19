# Planning a benchmark run

Use `bash train.sh` from the repository root. The default is a preview. It prints one JSON object per job to stdout and the totals to stderr. Previewing creates no files, loads no data and launches no training processes.

## Preview the grid

```bash
bash train.sh --dry-run
bash train.sh --dry-run --seed-pair 2 13 --seed-pair 3 13
bash train.sh --dry-run --algorithms UDT BC --envs hopper-medium-replay-v2 --modes random --tags obs rew --seed-pair 2 13
```

The three examples produce 486, 972 and 4 jobs. Each pair lists the training seed first and the corruption seed second. Repeating a corruption seed holds the dataset corruption fixed across training seeds. Only the specified pairs run. Seeds must be unsigned 32-bit integers. The implicit pair `2 13` is for preview only. Use `bash train.sh --help` to list valid choices.

One full grid covers nine algorithms, nine environments, random and adversarial corruption, and observation, action and reward. Each job saves ten numbered checkpoints. UDT, RDT, DT and DeFog record both target returns. The other five algorithms record one score row per checkpoint. This gives 4,860 numbered checkpoints and 7,020 training score rows per pair, excluding auxiliary files.

## Execution and results

Execution requires both `--execute` and an explicit `--seed-pair TRAIN CORRUPTION`. Use the same filters as the preview and remove `--dry-run`. The launcher starts one CUDA job at a time, uses the active Python interpreter, disables W&B and enables model saving. It uses the full UDT model, corruption rate 0.3 and the existing NSAOP drift setting for periodic evaluation. Other training hyperparameters follow each algorithm's defaults. The training command omits `eval_seed`. See [checkpoint evaluation](fixed_eval.md) for separate paired evaluation and score retention.

Use `--dataset-path` to override the algorithms' local dataset root. The existing corruption cache lives under that root. Each execution gets a fresh directory under `results/benchmark/` or the supplied `--output-root`. Relative overrides resolve from the caller's directory. Keep the output local.

| File | Contents |
| --- | --- |
| `plan.jsonl` | Entire plan, including argument vectors, both seeds and the console log for each job |
| `progress.jsonl` | Start time, initial Git HEAD when available, job events, exit codes, failure reasons and successful run directories |
| `<job_id>/console.log` | Worker stdout and stderr |
| `<job_id>/<algorithm>/<env>/<run>/` | Parameters, models and per-epoch score files |

The worker verifies all ten policies and their scores. The launcher checks the saved run identity, checkpoint filenames and score counts after a zero exit. A failed job stops the batch. Only a fully successful batch records `batch_completed`. A fresh invocation starts a new batch with the chosen filters. It does not resume or overwrite an old one. No score selection or post-training evaluation runs automatically.
