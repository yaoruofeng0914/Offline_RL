"""Opt-in clean baseline worker. All algorithms use their native, unmodified data loaders."""

import argparse
import json
from importlib import import_module
from pathlib import Path

from train_benchmark import BASELINES, ENVS, TAGS, check_clean_params, seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true")
    action.add_argument("--eval-component", choices=TAGS)
    parser.add_argument("--algorithm", choices=BASELINES, required=True)
    parser.add_argument("--env", choices=ENVS, required=True)
    parser.add_argument("--seed", type=seed, required=True)
    parser.add_argument("--corruption_seed", type=seed, required=True,
                        help="Paired run identifier only. No corruption is generated.")
    parser.add_argument("--training-eval", action="store_true", help="Enable diagnostic clean rollouts")
    parser.add_argument("--dataset_path")
    parser.add_argument("--logdir")
    parser.add_argument("--checkpoint_dir")
    parser.add_argument("--eval_seed", type=seed)
    args = parser.parse_args(argv)
    if args.train:
        if not args.logdir or args.checkpoint_dir is not None or args.eval_seed is not None:
            parser.error("Training requires --logdir and accepts no evaluation parameters")
    elif args.training_eval or args.logdir is not None or not args.checkpoint_dir or args.eval_seed is None:
        parser.error("Evaluation requires --checkpoint_dir and --eval_seed and accepts no --logdir")
    return args


def clean_config(module, args):
    # Several original post-init hooks read these attributes before they exist
    # for a component-free run. Set all three before environment defaults run.
    class CleanConfig(module.TrainConfig):
        def __post_init__(self):
            self.corruption_obs = self.corruption_act = self.corruption_rew = 0.0
            super().__post_init__()

    cfg = CleanConfig(env=args.env, seed=args.seed, corruption_seed=args.corruption_seed,
                      corruption_mode="none", corruption_tag="none", corruption_rate=0.0,
                      device="cuda", use_wandb=0, save_model=True, eval_attack=False)
    if args.dataset_path is not None:
        cfg.dataset_path = args.dataset_path
    if args.train:
        cfg.logdir = args.logdir
        cfg.checkpoint_only = not args.training_eval
    else:
        cfg.eval_only = cfg.eval_attack = cfg.eval_all_checkpoints = True
        cfg.eval_component = args.eval_component
        cfg.eval_seed = args.eval_seed
        cfg.checkpoint_dir = str(Path(args.checkpoint_dir).expanduser())
    return cfg


def main(argv=None):
    args = parse_args(argv)
    module = import_module("algos." + args.algorithm)
    cfg = clean_config(module, args)
    if args.train:
        logger = module.init_logger(cfg)
        try:
            module.train(cfg, logger)
        finally:
            logger.close()
    else:
        params = Path(cfg.checkpoint_dir) / "params.json"
        if not params.is_file():
            raise ValueError("Missing clean training params.json")
        check_clean_params(json.loads(params.read_text(encoding="utf-8")))
        return module.fixed_eval.run(cfg, module.test)


if __name__ == "__main__":
    main()
