# Keeping every checkpoint score

All nine algorithms retain the scores of each scheduled training evaluation. A separate evaluation command measures all four test conditions for the same ten checkpoints. Neither output selects an epoch or target return for the paper.

## During training

Use `--save_model True` for runs you plan to evaluate later. The training schedule evaluates every tenth epoch in the last 100 epochs by default.

| Methods | Default evaluation epochs | Training rows per run | Four-condition rows per run |
| --- | --- | ---: | ---: |
| BC, RBC, CQL, RIQL, UWMSG | 910, 920, …, 1000 | 10 | 40 |
| DT, RDT, UDT, DeFog | 10, 20, …, 100 | 20 | 80 |

Each run corresponds to one algorithm, training configuration, environment, training seed, corruption mode and corrupted component. Each target return has its own row. The sequence models use two targets by default.

- `training_scores.csv` retains the means and standard deviations of both raw and perturbed returns and their normalized scores. It records the condition actually evaluated during training. The evaluation seed column is empty because this path preserves the training RNG stream.
- `training_scores.jsonl` includes the same fields and each episode's returns and normalized scores. The training loop performs no extra rollouts for these files.
- `train_UDT.sh` concatenates all training score rows into the batch's `UDT_Summary_Scores.csv`. Missing or incomplete logs fail the merge. Legacy best-score files can still exist for compatibility. The new tables do not use them.

## Evaluate all ten checkpoints

After training, set `RUN` to one local training directory. Provide the original training arguments, including any architecture, normalization, data path or ablation overrides. For example, the following command evaluates one UDT run with matching settings.

```bash
python -B algos/UDT.py --eval_only True --checkpoint_dir "$RUN" \
    --env hopper-medium-replay-v2 --seed 2026 --corruption_mode random --corruption_tag rew \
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
    --env hopper-medium-replay-v2 --seed 2 --corruption_mode random --corruption_tag rew \
    --eval_epoch 100 --eval_seed 7 --eval_target_return 1800 \
    --eval_attack True --test_attack_mode nsaop
```

- Supply the same training seed, data path, corruption settings, preprocessing, model architecture and ablation flags as the training run. The evaluator checks key values in the run's `params.json` when present. It does not reconstruct all arguments from the file.
- `--eval_epoch N` selects only `policy_N.pth`. A missing file or incompatible state dictionary fails the run. The evaluator never substitutes another epoch or reads a best-score file. Use checkpoints produced by your own training runs.
- `--eval_seed` defaults to the training seed. The two conditions share the loaded policy and start from the same evaluation seed. Their trajectories can diverge.
- DT, RDT, UDT and DeFog require one finite `--eval_target_return` in original reward units. Omit this argument for BC, RBC, CQL, RIQL and UWMSG.
- `--eval_attack True --test_attack_mode nsaop` evaluates clean and drift conditions. For clean and pointwise conditions use `--eval_attack True` and omit `--test_attack_mode`. Pointwise evaluation follows `--corruption_mode`. Use `--eval_attack False` for a clean-only check.
- To keep the original checkpoint scan, omit all fixed-evaluation options. The training loop and its existing best-score files are unchanged.

### Read the results

Each run gets a new `fixed_eval/epoch_N_*/` directory inside the training run. A completed run writes `result.json` with the checkpoint filename and SHA-256 digest, seeds, target, episode count and scores. The directory also holds the evaluation parameters and log. Keep these files local.

The field `scores.<condition>.normalized_score_mean_raw` measures normalized environment performance. The `_att` fields track returns computed with the reward after any reward perturbation. For DT, RDT and UDT in fixed mode, pointwise reward attacks operate in original units before the environment's reward scaling is reapplied. Do not mix uncorrected legacy pointwise reward scores with this output.

## CPU smoke test

```bash
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_fixed_eval.py' -v
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_score_history.py' -v
```

The test creates tiny randomly initialized policies and temporary checkpoints and uses a synthetic one-step environment. It requires no benchmark data or trained policy.
