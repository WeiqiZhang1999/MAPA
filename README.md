<h1 align="center">MAPA: Mode-Aware Prototype Allocation</h1>
<p align="center"><b>for Latent Dataset Distillation in 3D Medical Classification</b></p>

<p align="center">
  Weiqi Zhang &nbsp;&nbsp; Hiroyuki Kubo<br>
  Chiba University &nbsp;·&nbsp; <b>WACV 2027</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.09956">Paper</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2611.09956">PDF</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/demo.md">Demo guide</a> &nbsp;·&nbsp;
  <a href="#citation">BibTeX</a>
</p>

<p align="center"><img src="assets/readme-3d-overview.png" width="1000" alt="MAPA schematic: full 3D scans are encoded into compact latents, prototypes are allocated across anchors from real scans, and prototypes are decoded into 3D volumes for classifier training."></p>

MAPA builds small synthetic training sets for 3D medical classification. It uses anchors estimated from real scans to help the distilled set cover uncommon patterns within each class. The overview is a schematic and uses the CT cube from the paper illustration.

## Quick start

Requires Python 3.10 or newer. This repository includes a CPU demo and selected training and evaluation routines.

~~~bash
git clone https://github.com/WeiqiZhang1999/MAPA.git
cd MAPA
python -m pip install -r requirements.txt
python demo/examples/run_organmnist3d.py --simulate --device cpu
~~~

The demo uses simulated binary volumes in the OrganMNIST3D data format. It exercises the pipeline and writes decoded prototypes, allocation diagnostics, and storage accounting. The [demo guide](docs/demo.md) explains the output files, optional baselines, and reproduction scope.

## Method

1. **Encode scans.** Use a frozen autoencoder to compress 3D training volumes into latent tensors.
2. **Allocate prototypes.** Fit fixed anchors to real latents within each class. Retain class-level matching while using soft assignments and an anti-collapse term to spread prototypes across anchors.
3. **Train a classifier.** Decode the optimized prototypes to obtain the synthetic 3D training set.

<details>
<summary>Full method diagram and allocation results</summary>

<p align="center"><img src="assets/pipeline.svg" width="1000" alt="MAPA pipeline with a frozen autoencoder, fixed real-latent anchors, soft allocation, and anti-collapse regularization."></p>

<p align="center"><img src="assets/allocation.png" width="900" alt="Per-anchor prototype allocation, prototype concentration, and effective modes on MosMedData at IPC 10."></p>

*On MosMedData at IPC 10, MAPA allocates a greater share of the same prototype budget to under-covered anchors.*

</details>

## Paper results

| Balanced accuracy | MAPA | Latent baseline |
| :-- | --: | --: |
| Mean across 5 datasets and 11 settings | **74.06%** | 69.91% (strongest latent baseline) |
| MosMedData at IPC 10 | **73.42%** | 69.64% (Latent-DM) |

See the [paper](https://arxiv.org/abs/2611.09956) for the complete comparisons, storage budgets, and variation across runs.

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@misc{zhang2026mapa,
  title         = {{MAPA}: Mode-Aware Prototype Allocation for Latent Dataset Distillation in {3D} Medical Classification},
  author        = {Weiqi Zhang and Hiroyuki Kubo},
  year          = {2026},
  eprint        = {2611.09956},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  note          = {Accepted at WACV 2027},
  url           = {https://arxiv.org/abs/2611.09956}
}
```
