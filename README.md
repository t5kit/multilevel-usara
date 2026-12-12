# multilevel-usara

Unofficial PyTorch implementation of the multilevel acceleration of uSARA for
radio-interferometric (RI) imaging, from

> Guillaume Lauga, Audrey Repetti, Elisa Riccietti, Nelly Pustelnik, Paulo Gonçalves,
> Yves Wiaux. *A multilevel framework for accelerating uSARA in radio-interferometric
> imaging.* EUSIPCO 2024. arXiv:2403.13385.

This project is not affiliated with the authors.

**Status: work in progress.** Nothing here is validated yet.

## Goal

- Solve the uSARA problem (reweighted-ℓ1 in the SARA wavelet dictionary, positivity) with
  forward-backward, FISTA and IML-FISTA, where the coarse levels are built in the
  **visibility domain** by keeping the shortest baselines.
- Run on CPU, Apple GPUs (MPS) and NVIDIA GPUs (CUDA), and report wall-clock speed-ups on
  each.
- Build on [DeepInverse](https://github.com/deepinv/deepinv) (its `RadioInterferometry`
  operator, based on `torchkbnufft`).

## Related work

- [basp-group/Small-scale-RI-imaging](https://github.com/basp-group/Small-scale-RI-imaging):
  the BASP group's Python implementation of uSARA, AIRI and cAIRI (single level).
- [laugaguillaume/IMLFISTA](https://github.com/laugaguillaume/IMLFISTA): the first author's
  IML FISTA for general image restoration (multilevel in the image domain).

## Install

```
uv sync
uv run pytest -q
```

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{lauga2024multilevel,
  title     = {A multilevel framework for accelerating {uSARA} in radio-interferometric imaging},
  author    = {Lauga, Guillaume and Repetti, Audrey and Riccietti, Elisa and Pustelnik, Nelly
               and Gon{\c{c}}alves, Paulo and Wiaux, Yves},
  booktitle = {32nd European Signal Processing Conference (EUSIPCO)},
  year      = {2024},
  doi       = {10.23919/EUSIPCO63174.2024.10715263}
}
```

## License

MIT
