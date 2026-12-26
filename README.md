# L²P-AHIL

Code for [Forming Auxiliary High-confident Instance-level Loss to Promote Learning from Label Proportions](https://arxiv.org/abs/2411.10364) (CVPR 2025).

## Update (December 2026)

The codebase has been updated to be more concise and easier to use. The original code is kept in [`legacy/`](legacy).

All methods in the paper were compared fairly under the same experimental settings. A few of these settings are stated differently in Sections 4.1 and 4.2, as listed below. The differences were found through an AI-assisted check of the paper against the code.

| Setting | Paper | Experiments |
| --- | --- | --- |
| Training steps K | 2²⁰ | One pass over the bags per epoch for 1024 epochs: 49,152 (CIFAR-10, CIFAR-100, MiniImageNet), 59,392 (Fashion-MNIST), 72,704 (SVHN) |
| Learning rate schedule | η = η₀ cos(7πk / 16K) | η = η₀ cos(πk / 2K) |
| Optimizer | SGD with momentum 0.9 and weight decay | SGD with Nesterov momentum 0.9; weight decay is not applied to batch normalization parameters |
| MiniImageNet split, per class | 80 training and 20 test images | 500 training and 100 test images |
| SVHN weak augmentation | Random cropping and translation of up to 12.5% | Random cropping, translation of up to 12.5%, rotation of up to 15°, and scaling between 0.9 and 1.1 |

## Installation

```bash
pip install -r requirements.txt
```

CIFAR-10, CIFAR-100, SVHN and Fashion-MNIST are downloaded to `--data-root` on first use. For MiniImageNet, place `mini-imagenet-cache-{train,val,test}.pkl` in `<data-root>/miniimagenet/`.

## Usage

```bash
python main.py --method ahil --dataset cifar100 --bag-size 64 --seed 0
```

| `--method` | Method | Instance-level supervision |
| --- | --- | --- |
| `ahil` | L²P-AHIL | hard labels weighted by the dual entropy-based weight |
| `dllp` | DLLP | none |
| `vat` | LLP-VAT | virtual adversarial consistency |
| `rot` | ROT | hard labels from optimal transport |
| `softmatch` | SoftMatch | hard labels weighted by the truncated Gaussian function |
| `supervised` | Fully supervised | ground-truth labels on the weak and strong views |

`--dataset` accepts `cifar10`, `cifar100`, `svhn`, `fmnist` and `miniimagenet`. All methods that use pseudo-labels generate them from the weakly augmented view and train on the strongly augmented view.

`python main.py --help` lists all options. Each run writes `args.json`, `log.jsonl` and `checkpoint.pt` to `outputs/<dataset>/<method>/bag<size>_seed<seed>/`. The log contains the test accuracy of every epoch and the highest value so far. No validation set is used.

## Settings

| Dataset | Backbone | Learning rate | Weight decay | Steps |
| --- | --- | --- | --- | --- |
| CIFAR-10 | WRN-28-2 | 0.03 | 5e-4 | 49,152 |
| CIFAR-100 | WRN-28-8 | 0.03 | 1e-3 | 49,152 |
| SVHN | WRN-28-2 | 0.03 | 5e-4 | 72,704 |
| Fashion-MNIST | WRN-28-2 | 0.03 | 5e-4 | 59,392 |
| MiniImageNet (64×64, 500 training and 100 test images per class) | ResNet-18 | 0.05 | 1e-4 | 49,152 |

- Each step uses 1,024 instances, and each of the 1,024 epochs is one pass over the bags.
- The optimizer is SGD with Nesterov momentum 0.9. Batch normalization parameters are not decayed.
- The learning rate at step k of K is η₀ cos(πk / 2K).
- λ = 0.5. β_b = β_i = 1, and 5 for CIFAR-100 and MiniImageNet.

## Structure

```
main.py                    entry point
llp/config.py              per-dataset settings
llp/data/                  datasets, bag construction and augmentation
llp/models/                Wide ResNet and ResNet-18
llp/methods/               one file per method
llp/engine.py              training loop, evaluation and checkpoints
tests/                     unit tests
legacy/                    original code
```

## Citation

```bibtex
@inproceedings{ma2025forming,
  title     = {Forming Auxiliary High-confident Instance-level Loss to Promote Learning from Label Proportions},
  author    = {Ma, Tianhao and Chen, Han and Hu, Juncheng and Zhu, Yungang and Li, Ximing},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2025}
}
```
