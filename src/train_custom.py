"""Train a NeuralHydrology config with weight decay and/or Huber loss — no NH fork.

NH exposes neither Adam weight_decay nor a Huber loss in its config schema, so this
wrapper monkeypatches the two factory functions before dispatching to the normal
training entry point. Configs stay 100% vanilla NH; the extras arrive via CLI and are
echoed into the run's stdout log for provenance.

Usage:
    python src/train_custom.py configs/bench_cudalstm_h1024_wd1e5.yml --weight-decay 1e-5
    python src/train_custom.py configs/ablate_huber.yml --weight-decay 1e-5 --huber-delta 1.0

Notes:
  * --huber-delta is in *standardized* target units (NH z-normalizes targets over the
    training pool), so 1.0 is a sensible default; sweep {0.5, 1.0, 2.0} in the ablation.
  * VERIFY against the installed NH version once: the patch targets
    neuralhydrology.training.get_loss_obj / get_optimizer and the re-imported names in
    basetrainer. If NH's internals moved, the asserts below will fail loudly rather
    than silently training with the wrong loss.
"""
import argparse
import sys

import torch

import neuralhydrology.training as nh_training
from neuralhydrology.training import basetrainer, loss as nh_loss


class MaskedHuberLoss(nh_loss.BaseLoss):
    """Smooth-L1 (Huber) on valid target entries. Quadratic for |r| < delta, linear beyond:
    caps the gradient contribution of outlier residuals (bad obs, rating-curve blowups,
    extreme peaks) without per-basin variance weighting — robustness fix, not a
    heterogeneity fix."""

    def __init__(self, cfg, delta: float = 1.0):
        super().__init__(cfg, prediction_keys=['y_hat'], ground_truth_keys=['y'])
        self.delta = delta

    def _get_loss(self, prediction, ground_truth, **kwargs):
        mask = ~torch.isnan(ground_truth['y'])
        return torch.nn.functional.huber_loss(
            prediction['y_hat'][mask], ground_truth['y'][mask], delta=self.delta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config_file')
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--huber-delta', type=float, default=None,
                    help='If set, use MaskedHuberLoss with this delta (config loss key ignored).')
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()

    # --- patch optimizer factory (adds weight_decay) ---
    orig_get_optimizer = nh_training.get_optimizer

    def get_optimizer_wd(model, cfg):
        opt = orig_get_optimizer(model, cfg)
        if args.weight_decay > 0:
            for group in opt.param_groups:
                group['weight_decay'] = args.weight_decay
            print(f'[train_custom] weight_decay={args.weight_decay:g} applied to '
                  f'{len(opt.param_groups)} param group(s)', flush=True)
        return opt

    # --- patch loss factory (adds Huber) ---
    orig_get_loss = nh_training.get_loss_obj

    def get_loss_huber(cfg):
        if args.huber_delta is not None:
            print(f'[train_custom] MaskedHuberLoss delta={args.huber_delta:g}', flush=True)
            return MaskedHuberLoss(cfg, delta=args.huber_delta)
        return orig_get_loss(cfg)

    # Patch both the package namespace and basetrainer's re-imported references.
    nh_training.get_optimizer = get_optimizer_wd
    nh_training.get_loss_obj = get_loss_huber
    assert hasattr(basetrainer, 'get_optimizer') and hasattr(basetrainer, 'get_loss_obj'), \
        'NH internals moved: adapt patch targets for this NH version.'
    basetrainer.get_optimizer = get_optimizer_wd
    basetrainer.get_loss_obj = get_loss_huber

    from neuralhydrology.nh_run import start_run
    from pathlib import Path
    print(f'[train_custom] starting {args.config_file} '
          f'(wd={args.weight_decay:g}, huber_delta={args.huber_delta})', flush=True)
    start_run(config_file=Path(args.config_file), gpu=args.gpu)


if __name__ == '__main__':
    sys.exit(main())
