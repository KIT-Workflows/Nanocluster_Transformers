from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
import sys

from engine.pipeline.train_from_hparams import train_multitask_contrastive_from_hparams


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-task contrastive pretraining launcher")
    p.add_argument("--hparams_json", required=True, help="Path to Optuna best-trial JSON")
    p.add_argument("--output_dir", required=True, help="Where to save the pre-trained model")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verbose", type=int, default=1)
    p.add_argument("--patience", type=int, default=25)
    # CL knobs (sensible defaults)
    p.add_argument("--contrastive_weight", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--projection_dim", type=int, default=128)
    p.add_argument("--cont_jitter_std", type=float, default=0.05)
    p.add_argument("--cont_dropout_prob", type=float, default=0.1)
    p.add_argument("--cat_replace_prob", type=float, default=0.05)
    p.add_argument("--monitor", type=str, default="total_loss")
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()

    output_dir_path = Path(args.output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    log_file = output_dir_path / f"pretrain_cl_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode="w"),
        ],
    )

    train_multitask_contrastive_from_hparams(
        hparams_path=args.hparams_json,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        verbose=args.verbose,
        patience=args.patience,
        contrastive_weight=args.contrastive_weight,
        temperature=args.temperature,
        projection_dim=args.projection_dim,
        cont_jitter_std=args.cont_jitter_std,
        cont_dropout_prob=args.cont_dropout_prob,
        cat_replace_prob=args.cat_replace_prob,
        monitor=args.monitor,
    )


if __name__ == "__main__":
    main()



