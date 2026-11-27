# MetaDebias

*Addressing Hidden Confounding with Heterogeneous Observational Datasets for Recommendation* and its multi-task journal extension. [NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/eb5254c4ee813d05af9c098f2d9c5708-Paper-Conference.pdf)

## Run

Use Python 3.11 or 3.12.

```sh
python -m pip install -r requirements.txt
python train.py --method metadebias-bilevel --dataset coat
python train.py --method metadebias-mtl --dataset coat
```

**Bi-level** pretrains propensity and differentiates through two inner updates. Independent user/item masks target a 1∶1 source ratio. **Multi-task** jointly trains five heads and assigns pairs 1∶1 to complete and partial sources.

Use `--quick` for a smoke test or `--rq1 --output results.csv` for ten seeds.

Each [baseline](baselines/) has its own file. Run `python train.py --method bal-ips --dataset coat`. List all methods with `python train.py --help`. Use `--baseline-protocol mtl` for the multi-task split. The default is `bilevel`.

`bal-ips` and `bal-dr` use class-based propensities and balance against observed ratings from the complete-feature source. `naive-complete` is the journal extension’s Naive†, trained only on that source. [Balancing paper](https://arxiv.org/abs/2304.09085)

## Data and utilities

Only [Coat](datasets/coat/) is bundled. `user.txt` contains user-selected training ratings. `random.txt` contains randomized ratings (5% validation, 95% test). `features.npz` holds the user and item embeddings for this project.

[utils/](utils/) contains the data loader, evaluation metrics and training loop.

[MIT](LICENSE) covers the authors’ code. [Coat](https://www.cs.cornell.edu/~schnabts/mnar/) (Schnabel, Swaminathan, Singh, Chandak and Joachims, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). [Yahoo! R3](datasets/yahoo/README.md) is listed in the [Yahoo! Webscope catalog](https://webscope.sandbox.yahoo.com/catalog.php?datatype=r&did=3).
