# Keeping every checkpoint score

The [benchmark launcher](benchmark_training.md) saves ten numbered policies without running training evaluations by default. The existing separate evaluation command measures four conditions on the same policies. PBC scoring is a later step and is not one of these four conditions.

## Keep the three seeds separate

| Python argument | Controls | Use for paired comparisons |
| --- | --- | --- |
| `--seed` | Training run, including learner initialization | Vary this to repeat training on a fixed corrupted dataset. |
| `--corruption_seed` | Selection of training rows, random values and adversarial initialization | Defaults to 0. Match this across methods and repeat it at checkpoint evaluation. |
| `--eval_seed` | Rollouts during separate checkpoint evaluation | Set it explicitly for paired tests. It defaults to the training seed. |

For a given input order, rate and corruption seed, the single-component cases select the same row indices across methods, components and modes. Values depend on the component and corruption rule. Vary the corruption seed independently to draw a new mask. A different seed always uses a separate cache key, though a tiny dataset can produce the same mask by chance. Keep all three seeds in the run record. The score files use `train_seed`, `corruption_seed` and `eval_seed`.

Preview the UDT commands with `bash train_UDT.sh --dry-run --corruption-seed 13`. The number is an example. The Python entry points accept `--corruption_seed 13`. Fixed evaluation checks this value against the saved training parameters when available.

### Local training corruption cache

On the Linux experiment host, new entries go under `log_attack_data/v2/<environment>/`. Older PTH files stay untouched. The cache key includes the seed, the source and ordered clean arrays, the sampling ratio and the corruption settings. Observation and action attacks using IQL also include the critic file digest and optimizer settings. The learner name, training seed and rollout seed do not enter the key. A local log records the key and whether the entry was created, reused or explicitly regenerated.

The loader verifies the metadata, freshly sampled indices, value shape, dtype, finiteness and checksum before applying any cached values. An invalid entry stops loading. Inspect the failure before using the existing Python option `--froce_attack 1` to rebuild only that key. Ordinary launches reuse the verified entry. Cache files and locks stay on the experiment host.

## During training

The benchmark uses ten checkpoints spaced ten epochs apart in the last 100 epochs. Keep `params.json`, `checkpoints.jsonl` (epoch, filename and digest) and every numbered policy. The independent evaluator uses the training configuration and policies directly. No training score file is required.

| Methods | Checkpoint epochs | Training rows per run | Four-condition rows per run |
| --- | --- | ---: | ---: |
| BC, RBC, CQL, RIQL, UWMSG | 910, 920, …, 1000 | 0 | 40 |
| DT, RDT, UDT, DeFog | 10, 20, …, 100 | 0 | 80 |

Each run corresponds to one algorithm, training configuration, environment, training seed, corruption mode and corrupted component. Each target return has its own row. The sequence models use two targets by default.

### Historical runs and optional diagnostics

With the explicit `--training-eval` launcher option the legacy diagnostics produce 10 rows for transition models or 20 for sequence models.

- `training_scores.csv` retains the means and standard deviations of both raw and perturbed returns and their normalized scores. It records the condition actually evaluated during training. The evaluation seed column is empty because this path preserves the training RNG stream.
- `training_scores.jsonl` includes the same fields and each episode's returns and normalized scores. The training loop performs no extra rollouts for these files.
- `train_UDT.sh` concatenates all training score rows into the batch's `UDT_Summary_Scores.csv`. Missing or incomplete logs fail the merge. Legacy best-score files can still exist for compatibility. The new tables do not use them.

## Evaluate all ten checkpoints

After training, set `RUN` to one local training directory. Provide the original training arguments, including any architecture, normalization, data path or ablation overrides. For example, the following command evaluates one UDT run with matching settings.

```bash
python -B algos/UDT.py --eval_only True --checkpoint_dir "$RUN" \
    --env hopper-medium-replay-v2 --seed 2026 --corruption_seed 0 --corruption_mode random --corruption_tag rew \
    --eval_all_checkpoints True --eval_attack True --eval_seed 7
```

The command uses the saved schedule in `params.json` when available and otherwise uses the configured schedule. It checks for ten expected `policy_N.pth` files before preparing data and ignores extra or best-policy files. Omit `--eval_epoch` and `--eval_target_return` in this mode. Use the original data and local IQL attack weights.

For each epoch the evaluator loads the policy once. It runs every configured target under clean, random, adversarial and drift (NSAOP) conditions. Each comparison starts with the same evaluation seed. The training corruption mode and component stay fixed when the test condition changes. For example, a random-corruption training run is tested with both random and adversarial pointwise attacks. The comparison uses the existing pointwise probability, a random reward magnitude of 30 and magnitude 1 for the other pointwise cases.

Each invocation creates a separate `checkpoint_scores/run_*/` under the training directory.

| File | Contents |
| --- | --- |
| `scores.csv` | One row per epoch, target and condition, including training and evaluation seeds, checkpoint SHA-256 and eight metrics |
| `scores.jsonl` | The same rows with individual episode scores |
| `params.json` | Invocation parameters |
| `result.json` | Completion record with the checkpoint list, digests, conditions, targets, attack settings and row count |

Completed rows are flushed after each condition. Without `result.json`, treat the run as incomplete. Repeating the command creates a new directory and preserves partial outputs. Keep all checkpoints, data and result files local. The test in `tests/test_score_history.py` exercises the full workflow with temporary untrained models.

## Evaluate a single checkpoint

Use one saved training run for each comparison. Choose the epoch, evaluation seed and, for return-conditioned policies, a target return before examining test scores. The numbers below illustrate the interface. They do not prescribe a benchmark schedule.

### Run a pair

For a UDT run with the matching training settings, set `RUN` to the local run directory containing `policy_100.pth` and `params.json`. From the repository root, run

```bash
python -B algos/UDT.py --eval_only True --checkpoint_dir "$RUN" \
    --env hopper-medium-replay-v2 --seed 2 --corruption_seed 0 --corruption_mode random --corruption_tag rew \
    --eval_epoch 100 --eval_seed 7 --eval_target_return 1800 \
    --eval_attack True --test_attack_mode nsaop
```

- Supply the same training seed, data path, corruption settings, preprocessing, model architecture and ablation flags as the training run. The evaluator checks key values in the run's `params.json` when present. It does not reconstruct all arguments from the file.
- `--eval_epoch N` selects only `policy_N.pth`. A missing file or incompatible state dictionary fails the run. The evaluator never substitutes another epoch or reads a best-score file. Use checkpoints produced by your own training runs.
- `--eval_seed` defaults to the training seed. The two conditions share the loaded policy and start from the same evaluation seed. Their trajectories can diverge.
- DT, RDT, UDT and DeFog require one finite `--eval_target_return` in original reward units. Omit this argument for BC, RBC, CQL, RIQL and UWMSG.
- `--eval_attack True --test_attack_mode nsaop` evaluates clean and drift conditions. For clean and pointwise conditions use `--eval_attack True` and omit `--test_attack_mode`. Pointwise evaluation follows `--corruption_mode`. Use `--eval_attack False` for a clean-only check.
- To keep the original checkpoint scan, omit all fixed-evaluation options. The default benchmark does not generate best-score files.

### Read the results

Each run gets a new `fixed_eval/epoch_N_*/` directory inside the training run. A completed run writes `result.json` with the checkpoint filename and SHA-256 digest, seeds, target, episode count and scores. The directory also holds the evaluation parameters and log. Keep these files local.

The field `scores.<condition>.normalized_score_mean_raw` measures normalized environment performance. The `_att` fields track returns computed with the reward after any reward perturbation. For DT, RDT and UDT in fixed mode, pointwise reward attacks operate in original units before the environment's reward scaling is reapplied. Do not mix uncorrected legacy pointwise reward scores with this output.

## CPU smoke test

```bash
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_fixed_eval.py' -v
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_score_history.py' -v
```

The test creates tiny randomly initialized policies and temporary checkpoints and uses a synthetic one-step environment. It requires no benchmark data or trained policy.
