# Fixed-checkpoint evaluation

Use one saved training run for each comparison. Choose the epoch, evaluation seed and, for return-conditioned policies, a target return before examining test scores. The numbers below illustrate the interface. They do not prescribe a benchmark schedule.

## Run a pair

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
- To keep the original checkpoint scan, omit all three fixed-evaluation options. The training loop and its existing best-score files are unchanged.

## Read the results

Each run gets a new `fixed_eval/epoch_N_*/` directory inside the training run. A completed run writes `result.json` with the checkpoint filename and SHA-256 digest, seeds, target, episode count and scores. The directory also holds the evaluation parameters and log. Keep these files local.

Use `scores.<condition>.normalized_score_mean_raw` to compare environment performance. The `_att` fields track returns computed with the reward after any reward perturbation. For DT, RDT and UDT in fixed mode, pointwise reward attacks operate in original units before the environment's reward scaling is reapplied. Do not mix uncorrected legacy pointwise reward scores with this output.

## CPU smoke test

```bash
CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg python -B -m unittest discover -s tests -p 'test_fixed_eval.py' -v
```

The test creates tiny randomly initialized policies and temporary checkpoints and uses a synthetic one-step environment. It requires no benchmark data or trained policy.
