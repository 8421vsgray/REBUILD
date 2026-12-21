# Third-party notices

## CorreGen

The training and data-loading code descends from [CorreGen](https://github.com/XLearning-SCU/2026-ICLR-CorreGen).

## STRIDE

The GW training design follows [STRIDE](https://github.com/8421vsgray/STRIDE).

## Euclidean projection

The implementation under `solver/` derives from [FASTNEWTON](https://github.com/8421vsgray/FASTNEWTON). The FP64 regression fixtures in `solver/tests/reference_plans.json` were generated using [the original STRIDE projection](https://github.com/8421vsgray/STRIDE/blob/12b6d3cd813d5573492c0fd22c700bd01e7b8783/projection.py) with SHA-256 `0dc1f43a04d5189e9ff5f85b9b88e8f23f8b7b1e448abb7bdf1ec817d9cd6d3a`.

The fixtures use PyTorch 2.8.0 on CPU with FP64 input matrices of size 2, 4 and 8. For each size `n`, call `torch.manual_seed(100 + n)` followed by `torch.randn(n, n, dtype=torch.float64)`. The reference uses marginal mass `1 / n`, a relative tolerance of `1e-3` and at most 50 iterations.

## Licensing status

No root-level project license is included. The upstream CorreGen, STRIDE, and FASTNEWTON repositories did not provide a `LICENSE` file at the inspected default branches when this notice was prepared. This notice records source attribution; it does not grant rights to redistribute upstream-derived code. Confirm licensing and redistribution terms with the relevant authors before treating this repository as an OSI-licensed open-source release.
