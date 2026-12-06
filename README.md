# Numerical checks for reference states in linearised null-cone gravity

This repository holds the code and numerical data behind [main paper] and [companion paper]. The first asks when two Gaussian reference states for the linearised radiative data on an incoming null cone give unitarily equivalent quantum theories, and the second what this means for the quadratic part of the cone's "clock"; every proof in the papers is analytic, and the computations here were run to catch errors in those proofs by checking each exact formula against an independent discretisation.

> **Papers.** `[main paper]` is S. Malik, *Inequivalent Gaussian states on the incoming algebra of null-cone gravity at linear order* (in preparation, 2026): Theorem C, the corner theorem, Theorem E and the zero-mode analysis. `[companion paper]` is S. Malik, *The clock of a null-cone quantisation of gravity at linear order: a one-way flow and no lower bound* (in preparation, 2026): the one-way flow, the absence of a lower bound, the constant c_K and Lemma L. In the inventory, `MP`/`CP` refer to them, and labels such as `thm:C` or `lem:G` are LaTeX labels of the drafts; they may change in the published numbering. The papers and these checks were produced with substantial AI assistance and checked by AI only; no human has independently verified them yet.

No result in either paper depends on a computation in this repository. A computation that agrees with a theorem is evidence that no algebra slipped, not a proof.

## Layout

```
code/                    numerical checks (Python, NumPy/SciPy); run from anywhere
  ncmodel.py             shared finite-mode model: symplectic form, focusing form, polar complex structures, Shale norm
  blind_ThmC/            an independent re-derivation of Theorem C written without access to the proof (two methods)
  independent_checks/    a second, independent implementation of the clock-energy computations (Legendre basis)
results/                 shipped outputs of the scripts (JSON or captured standard output)
  independent_checks/    outputs of code/independent_checks/
figures/                 figure scripts, the vendored style helper plot_style.py, figure data and the figure PDFs
  manuscripts/           the versions of five figures as printed in the two manuscripts
explorer/index.html      self-contained interactive page: move epsilon and every closed-form slope, weight and bound re-reads
reproduce_fast.py        re-runs all fast checks in a temporary copy and compares them with results/
requirements.txt         pinned versions used for the shipped results
LICENSE, LICENSE-DATA    MIT (code) and CC BY 4.0 (data and figures); see "Licence"
CITATION.cff             citation metadata
```

Conventions used throughout the code: hbar = 1, kappa = 1, and epsilon = 0.1 unless a script says otherwise. The model is one null generator, one angular harmonic and one polarisation, at linear order. `x(v)` on `[eps, 1]` is the radiative datum, `s = v^2`, and `J_v`, `J_s`, `J_K` are the flat vacuum in `v`, the flat vacuum in `s`, and the ground state of the corner focusing form (the polar complex structure of the symplectic form relative to that quadratic form).

## Environment

Python 3.12 with the packages in `requirements.txt`:

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

The shipped results were produced with Python 3.12.16, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2 and SymPy 1.14.0 (mpmath 1.4.1) on macOS. Only `code/logs_identity_check.py` needs SymPy, and only `figures/` needs Matplotlib. No GPU, no network access and no other data are needed.

## Quick check

```
python reproduce_fast.py
```

runs every fast check (under about two minutes each; about 11 minutes in total on a laptop) in a temporary directory and compares each output with the file in `results/`. The comparison is number by number: text outputs must agree to the last printed digit, JSON outputs to a relative 1e-6. Printed round-off residuals (such as `|J^2+1|max=`) and a few JSON entries that are pure round-off are skipped; they are listed in the script. See "Verification" below for what agreement looked like on a clean copy and for the known exceptions.

## Inventory: which script supports which claim

Runtimes were measured on a laptop with two BLAS threads per process and five processes at once, so a quiet machine is faster. "Fast" in `reproduce_fast.py` means under about two minutes. Leave the BLAS thread count at its default when reproducing (see "Verification").

`MP` = [main paper], `CP` = [companion paper]. All runs use epsilon = 0.1 unless stated.

| script | what it computes | output | claim it supports | class |
|---|---|---|---|---|
| `code/ncmodel.py` | library: Dirichlet-sine model, symplectic and focusing forms, polar complex structures, Shale norm, Williamson spectrum | (imported) | used by most checks | - |
| `code/logs_identity_check.py` | symbolic check of the six form identities behind the log-s paragraph (SymPy) | `logs_identity_check.txt` | MP lem:forms, sec:logs (the log s objection) | s |
| `code/width_check.py` | variance of Fourier coefficients in the flat vacuum J_v | `width_check.txt` | MP prop:width | s |
| `code/hardy_constant_fem.py` | finite-element sup of the potential over the kinetic form, against the closed-form Hardy constant c_H | `hardy_constant_fem.txt` | MP lem:hardy | s (43 s) |
| `code/bessel_check.py` | exact-mode Bogoliubov sum for J_K against J_s, partial sums to M = 600 | `bessel_check.json` | MP thm:C (J_K ≅ J_s) | s |
| `code/proofcheck.py` | finite-element traces (1/8) tr(J_K - J_s)^2 etc. for N = 32..1024 | `proofcheck.json` | MP thm:C (FE value 0.005855), numerics table | s |
| `code/beta_asymptotics.py` | leading asymptotics 16 eps^2 abs(beta_mn) sqrt(k q)(k+q) -> 1 | `beta_asymptotics.txt` | MP prop:asym | s |
| `code/corner_check.py` | partial sums of the corner theorem's kernel for v -> v^2, with smooth and equal-slope controls | `corner_check.json` | corner theorem (prior work: Del Vecchio-Iovieno-Tanimoto), MP thm:corner, thm:A; data for `fig_hs` | s |
| `code/glue.py` | Shale sums on N sine modes for J_K vs J_s and J_s vs J_v, eps = 0.1, 0.3 | `glue_corner.txt` | MP (size of the divergence), Fig. `fig_hs`(c) | s |
| `code/soft.py` | spectrum of the L2-polar J_0 against J_K and a soft test vector | `soft_direction.txt` | MP (the L2-polar J_0 is an artefact) | s |
| `code/v3_vs_K_check.py` | per-mode variance ratios of J_s and J_K to J_v | `v3_vs_K_check.txt` | MP thm:E, lem:T2 | s |
| `code/zeromode_check.py` | v3's zero-mode pair; FE trace for the reduced clock | `zeromode_check.json` | MP prop:split(iv), lem:G | s |
| `code/reduced_modes_check.py` | exact free-end Bessel modes for the reduced clock, mode sum to M = 600 | `reduced_modes_check.json` | MP lem:G | s |
| `code/clock_split_galerkin.py` | closed form and Galerkin solution for the split adapted to Xi | `clock_split_galerkin.json` | MP lem:clocksplit | s |
| `code/clock_split_check.py` | Chebyshev-collocation check of the finite-dimensional algebra of that transfer | `clock_split_check.txt` | MP, split adapted to Xi | s |
| `code/silva_packet_ratio.py` | ratio g_3/g_v on localised packets for several widths c | `silva_packet_ratio.txt` | MP sec:scope (ii); CP (time-sampled clock) | s |
| `code/experiments.py` | the first computational programme E1-E5 (focusing spectrum, reparametrised vacua, constant rescaling, displacement, renormalised clock) | `E1_*.json` ... `E5_*.json` | only E3 is cited: MP (width normalisation, uniform rescaling); E1, E2, E4, E5 are background from the first exploratory phase | s |
| `code/clock_form_fem.py` | the clock's quadratic form with a Dirichlet wall at v_max = 1 - e^-T; low symplectic frequencies | `clock_form_fem_eps0.1_h0.02.json` | CP (regulated ground states, omega_m ≈ pi m/(2L)) | s |
| `code/clock_form_normcheck.py` | generalised eigenvalues of the clock form against its kinetic part | `clock_form_normcheck.txt` | CP (clock's own form) | s |
| `code/clock_spectral.py` | clock energy normal-ordered to J_v on coordinate vacua: Bogoliubov sum against the point-splitting formula | `clock_spectral.json`, `.txt` | CP (spectral test; slope 1/(48 eps)) | m (9 min) |
| `code/clock_spectral_controls.py` | controls for the above via the formula (reversed sign, Xi weight, flat weight) | `clock_spectral_controls.json`, `.txt` | CP | s |
| `code/clock_squeezed_min.py` | exact minimum of the normal-ordered clock over states equal to J_v above mode N | `clock_squeezed_min.txt` | CP (-3.6 ... -58.7, linear in N) | l (13 min) |
| `code/clock_squeezed_min_controls.py` | smooth-weight controls for the above | `clock_squeezed_min_controls.txt` | CP | s (55 s) |
| `code/clock_squeezed_refs.py` | the same minimum relative to J_s, J_K and J_v | `clock_squeezed_refs.txt`, `clock_squeezed_refs_eps0.1.json` | CP (unbounded relative to J_s and J_K) | l (11 min) |
| `code/clock_squeezed_refs_large.py` | large-N and eps = 0.3 extension, fit a N + b ln N + c | `clock_squeezed_refs_large.json`, `.txt` | CP | l (17 min) |
| `code/clock_glue_renorm.py` | part A: rate law for a weight jump; part B: tapered clocks | `clock_glue_renorm_{A,B}.{json,txt}` | CP (glue-point renormalisation) | l (13-14 min per part) |
| `code/clock_glue_renorm_diag.py` | which potential piece drives the tapered clock's decrease; positive-bump control | `clock_glue_renorm_diag.txt` | CP (mechanism: x unpinned at the glue point) | l (15 min) |
| `code/clock_glue_unpin_check.py` | unpinning check: positive bump far from the glue point with a vanishing weight | `clock_glue_unpin_check.txt` | CP, same paragraph | l (11 min) |
| `code/clock_glue_matched.py` | clocks whose weight is made continuous at the glue point | `clock_glue_matched.txt` | CP (bound depends on the change) | l (13 min) |
| `code/clock_glue_powers.py` | weights abs(sin(phi/2))^p: exact minimum against the circle Fewster-Hollands bound | `clock_glue_powers.txt` | CP, Fig. `fig_pswitch` | l (11 min) |
| `code/fh_circle_checks.py` | Cayley identity, c = 1 normalisation and the bound against exact infima | `fh_circle_checks.txt` | CP (circle Fewster-Hollands bound; not new) | m (6 min) |
| `code/converse_kink.py` | one-sided converse: energy of kinked coordinate vacua | `converse_kink.txt` | CP (one-sided converse) | s |
| `code/converse_kink_potential.py` | potential part along the same family, by the Bogoliubov route | `converse_kink_potential.txt` | CP, same | m (4.5 min) |
| `code/form_correspondence_check.py` | transport identity for J_s's kinked coordinate; corrected J_s row of the converse table | `form_correspondence_check.txt` | CP (form correspondence) | s |
| `code/jk_fourier_kernel.py` | Fourier kernel of omega_K's current two-point difference relative to omega_s | `jk_fourier_kernel.txt` | CP (clock relative to J_K, Theorem K) | s |
| `code/jk_modesum.py` | J_K kinetic constant with a sharp Fourier cutoff (`M log2grid Ns`) | `jk_modesum_M6000.txt`, `jk_modesum_gridcheck.txt` | CP (c_K, sharp cutoff) | h |
| `code/jk_legendre_split.py` | the same constant in a Legendre basis, kinetic and potential parts | `jk_legendre_split.txt` | CP (c_pot = -0.252) | s |
| `code/jk_weights_fourier.py`, `code/jk_weights_legendre.py` | regulator dependence for four weights, Fourier vs Legendre | `jk_weights_fourier.txt`, `jk_weights_legendre.txt` | CP (point mass behind the regulator dependence) | m (95 s), s |
| `code/jk_pointsplit_eps.py` | point-split J_K constant with Gaussian smearing in J_s's coordinate (`M log2grid [eps]`) | `jk_pointsplit_M6000.txt`, `jk_pointsplit_eps0.3_M6000.txt` | CP (c_K exists; psi-smearing) | h |
| `code/jk_phismear.py` | the same with smearing in the clock coordinate (`M log2grid [eps]`) | `jk_phismear_M12000.txt`, `jk_phismear_eps0.3_M6000.txt` | CP (phi-smearing shift) | h |
| `code/jk_phismear_predict.py` | predicted phi-smearing shift from the leading kernel; lambda_+ by two quadratures | `jk_phismear_predict.txt` | CP, Fig. `fig_spike` | m (3 min) |
| `code/jk_lambda_even_shapes.py`, `code/jk_lambda_even_extremes.py` | lambda_+ over even mollifiers: named shapes, and extremes over even measures | `jk_lambda_even_shapes.txt`, `jk_lambda_even_extremes.txt` | Lemma L, CP | s, m (66 s) |
| `code/jk_bspline_shapes.py` | three even B-spline test mollifiers and their lambda_+ | `jk_bspline_shapes.txt` | CP appendix (shape test) | s |
| `code/jk_shapes_modesum.py` | J_K constant for the non-Gaussian shapes (`phi|psi M log2grid eps`) | `jk_shapes_{phi,psi}_eps*_M*.txt` | CP appendix, Figs. `fig_ck`, `fig_shapes` | h |
| `code/jk_shapes_analyse.py`, `code/jk_shapes_shift.py` | extrapolation of those mode sums and the per-shape shift against Lemma L | `jk_shapes_analysis*.txt`, `jk_shapes_shift.txt` | CP appendix | s |
| `code/blind_ThmC/galerkin.py`, `modes.py`, `coef.py`, `supbound.py` | blind re-derivation of Theorem C: Galerkin trace, exact-mode sum, the ln N coefficient c(eps) for J_s vs J_log s, sup-norm bound | `results/blind_ThmC/*.txt` (new, see Verification) | MP thm:C (independent confirmation, 5.825e-3 / 5.848e-3); c(0.1) = 0.06835 is not quoted in either paper | s; modes.py m (100 s) |
| `code/independent_checks/trdiff.py` | tr C(Gamma_K - Gamma_s) in a Legendre basis, K = 300..2000 (`eps`) | `independent_checks/trdiff_eps0.1.txt` | CP (clock relative to J_K) | s (54 s) |
| `code/independent_checks/poly.py` | squeezed-state minimum relative to J_s and J_K by a second route (Legendre basis, eigenproblem, Omega-projection) (`eps K Ns`) | `independent_checks/k2000_e03.txt`, `k3000_e01.txt` | CP (clock relative to J_s and J_K, reproduced independently) | m for eps 0.3, K 2000 (2.6 min); K 3000 not timed |
| `code/independent_checks/poly_v.py` | the same relative to J_v (`eps K Ns`) | none shipped | CP (the J_v value -28.77) | h |
| `code/independent_checks/controls.py` | smooth and jump-only control weights relative to J_s | `independent_checks/controls.txt` (new) | CP (control weights) | s |
| `figures/bessel_data.py` | exact-mode coefficients and partial sums for the figures (`M`, default 600) | `figures/bessel_data.npz`, `bessel_data.txt` | MP Figs. `fig_bessel`, `fig_hs` | s (20 s) |
| `figures/make_figures.py`, `figures/make_figures2.py` | all matplotlib figures of both papers | `figures/fig_*.pdf` | MP and CP figures (see Figures) | s |

Classes: **s** under 1 min, **m** 1-10 min, **l** 10-20 min, **h** hours (not re-run for this release).

### How to regenerate each output

Commands are written relative to the release root, but every script resolves its own paths, so it can be run from any directory. Scripts that write JSON put it into `results/` themselves; the others print their result, which was captured into the named file.

Fast checks are all run, and compared, by `python reproduce_fast.py`. Individually:

```
# writes its own JSON into results/
python code/bessel_check.py            python code/proofcheck.py          python code/corner_check.py
python code/zeromode_check.py          python code/reduced_modes_check.py python code/clock_split_galerkin.py
python code/experiments.py             python code/clock_form_fem.py      # [eps h], default 0.1 0.02
python code/clock_spectral.py          # also prints results/clock_spectral.txt
python code/clock_spectral_controls.py # also prints results/clock_spectral_controls.txt
python code/clock_squeezed_refs.py     # [eps]; also prints results/clock_squeezed_refs.txt
python code/clock_squeezed_refs_large.py
python code/clock_glue_renorm.py A > results/clock_glue_renorm_A.txt     # also writes the JSON
python code/clock_glue_renorm.py B > results/clock_glue_renorm_B.txt

# stdout captured into results/<file>
python code/X.py > results/X.txt   for X in logs_identity_check, width_check, hardy_constant_fem, beta_asymptotics,
                                   v3_vs_K_check, clock_split_check, silva_packet_ratio, clock_form_normcheck,
                                   clock_squeezed_min, clock_squeezed_min_controls, clock_glue_renorm_diag,
                                   clock_glue_unpin_check, clock_glue_matched, clock_glue_powers, converse_kink,
                                   converse_kink_potential, form_correspondence_check, fh_circle_checks,
                                   jk_fourier_kernel, jk_legendre_split, jk_weights_fourier, jk_weights_legendre,
                                   jk_phismear_predict, jk_lambda_even_shapes, jk_lambda_even_extremes, jk_bspline_shapes,
                                   jk_shapes_shift
python code/soft.py               > results/soft_direction.txt
python code/glue.py               > results/glue_corner.txt
python code/jk_shapes_analyse.py  > results/jk_shapes_analysis.txt
python code/blind_ThmC/X.py       > results/blind_ThmC/X.txt          for X in coef, galerkin, modes, supbound
python code/independent_checks/controls.py   > results/independent_checks/controls.txt
python code/independent_checks/trdiff.py 0.1 # results/independent_checks/trdiff_eps0.1.txt holds the same four numbers on one line

# slow (hours); arguments recovered from the headers of the shipped files
python code/jk_modesum.py 6000 17 400,800,1600,3200   > results/jk_modesum_M6000.txt     # header: M = 6000, grid 2^17
python code/jk_modesum.py 3000 15 400,800,1600        # first block of results/jk_modesum_gridcheck.txt (second block: 3000 16)
python code/jk_pointsplit_eps.py 6000 17       > results/jk_pointsplit_M6000.txt
python code/jk_pointsplit_eps.py 6000 17 0.3   > results/jk_pointsplit_eps0.3_M6000.txt
python code/jk_phismear.py 12000 17            > results/jk_phismear_M12000.txt
python code/jk_phismear.py 6000 17 0.3         > results/jk_phismear_eps0.3_M6000.txt
python code/jk_shapes_modesum.py psi 6000 17 0.3   > results/jk_shapes_psi_eps0.3_M6000.txt
python code/jk_shapes_modesum.py psi 12000 17 0.1  > results/jk_shapes_psi_eps0.1_M12000.txt
python code/jk_shapes_modesum.py phi 12000 17 0.3  > results/jk_shapes_phi_eps0.3_M12000.txt
python code/jk_shapes_modesum.py phi 24000 17 0.1  > results/jk_shapes_phi_eps0.1_M24000.txt
python code/independent_checks/poly.py 0.3 2000 50,100,200,400   > results/independent_checks/k2000_e03.txt
python code/independent_checks/poly.py 0.1 3000 400,800          > results/independent_checks/k3000_e01.txt
```

The arguments of the slow runs are read off the headers of the shipped files (M, grid size 2^k, eps and the N values); they were not recorded separately, so treat them as a reconstruction.

## Figures

The figure PDFs in `figures/` are the matplotlib figures of the two papers: `fig_glue`, `fig_bessel` and `fig_hs` belong to [main paper], the others to [companion paper]. To regenerate them:

```
python figures/bessel_data.py 600      # writes figures/bessel_data.npz (exact Bessel-mode coefficients, M = 600); about 20 s
python figures/make_figures.py         # fig_glue, fig_bessel, fig_weights
python figures/make_figures2.py        # fig_hs, fig_ck, fig_spike, fig_pswitch, fig_flow, fig_shapes
```

| figure | content | data |
|---|---|---|
| `fig_glue.pdf` | the glued circle and the map from J_v's to J_s's flat coordinate, with its one-sided slopes ([main paper], corner theorem) | closed form |
| `fig_bessel.pdf` | Theorem C: exact Bogoliubov coefficients along rays and their partial Hilbert-Schmidt sums | `figures/bessel_data.npz` |
| `fig_hs.pdf` | J_K against J_s (summable) versus J_s against J_v (log-divergent), mode by mode, and the Shale sums | `bessel_data.npz`, `results/glue_corner.txt`, construction of `code/corner_check.py` |
| `fig_weights.pdf` | kinetic weights of the corner focusing and of the clock ([companion paper]) | closed form |
| `fig_flow.pdf` | the clock's linearised flow on the circle ([companion paper]) | closed form |
| `fig_pswitch.pdf` | where boundedness switches for weights vanishing like |phi|^p ([companion paper]) | `results/clock_glue_powers.txt` |
| `fig_ck.pdf`, `fig_spike.pdf` | the J_K point-split constant under each regulator, and why smearing in the clock coordinate shifts it ([companion paper], Lemma L) | `results/jk_shapes_*.txt`, `results/jk_phismear_predict.txt`, and values quoted from [main paper] (marked `SRC` in the script) |
| `fig_shapes.pdf` | the non-Gaussian mollifier shape test ([companion paper], appendix) | `results/jk_shapes_*.txt` |

### Versions printed in the manuscripts

Five figures were redrawn for the manuscripts with the same data; only text sizes and labels differ (for example "cut side" for "eps side", and legends without lemma numbers). The scripts in `figures/manuscripts/` reproduce the printed versions exactly (checked pixel by pixel against the manuscript PDFs):

```
python figures/manuscripts/paper/make_fig_hs.py         # fig_hs as printed in [main paper]
python figures/manuscripts/companion/make_fig_ck.py     # fig_ck as printed in [companion paper]
python figures/manuscripts/companion/make_fig_extra.py  # fig_spike, fig_flow, fig_shapes as printed in [companion paper]
```

A few plotted reference values are typed into `make_figures*.py` from the text of [companion paper]; each such value is marked `SRC` or "quoted" in the script, next to where it is used.

## The epsilon explorer

`explorer/index.html` is a single self-contained HTML file with no external requests; open it in any browser. It evaluates closed forms from the two papers (the one-sided slopes of the glued map, the jump of the clock's weight, and Lemma L's range for lambda_+) for any epsilon between 0.02 and 0.9. The two measured values of the J_K constant it shows exist only at epsilon = 0.1 and 0.3 and are copied from `results/`.

## What was excluded, and why

The project folder also held scripts and outputs that are not part of this release:

| item | reason |
|---|---|
| `ml_probe.py`, `ML_probe.json` | machine-learning probe (gradient search over Gaussian states, model selection on scaling laws). It reproduces the Williamson bound and adds nothing; the authors' own assessment was that it should be dropped. It also needed PyTorch. |
| `figure.py`, `summary_figure.{pdf,png}` | an early four-panel summary of E1-E5; not used in either paper |
| `slopes.py`, `slopes_largeN.json` | large-N log slopes for the E2 kink family; supports a candidate constant that the analysis labels "not established", and is not cited in either paper |
| `clock_form_richardson.py` and its outputs | Richardson extrapolation for a first-pass conjecture (T/(192 pi kappa)) that was later withdrawn |
| `clock_potential_closedform.py` | exploratory; no output file, not cited |
| `jk_pointsplit.py` | the eps = 0.1-only version of `jk_pointsplit_eps.py`, which with its default arguments runs the same computation |
| `jk_phismear_eps.py` | byte-for-byte identical to `jk_phismear.py` |
| `referee_refs/js800.py` | one-off convergence probe of the quadrature size, no output file, not cited |
| `referee_refs/jk/*` (7 scripts) | intermediate scripts of an independent check of the J_K constant; they read and write arrays in a temporary directory that no longer exists, and `fit.py` fits hand-typed numbers. The values they produced appear only as quoted text |
| `results/jk_shapes_analysis_eps0.3.txt` | an earlier run of `jk_shapes_analyse.py` (eps = 0.3 only, older lambda_+ values), superseded by `jk_shapes_analysis.txt` |
| `results/RESULTS.md`, notes, reports, LaTeX sources, `*.bak` copies, `__pycache__/` | internal working documents and caches; the manuscripts are published separately |
| `figures/fig_*.tex` | TikZ figures that are part of the manuscript source, not computed |

## Verification

**End-to-end test.** `python reproduce_fast.py` was run on a fresh copy of this folder with the default BLAS thread count: all 41 comparisons (36 scripts) agreed with the shipped files to every printed digit, in about 11 minutes.

**Wider re-run.** Before that, every script in classes s, m and l was re-run from a clean copy of this folder (Python 3.12.16, NumPy 2.5.4, SciPy 1.18.1, macOS, 6 December 2026), and each output was compared with the shipped file number by number. The figure scripts were re-run as well, and every figure PDF rendered pixel-identical to the shipped one; `figures/bessel_data.npz` was regenerated bit-identically.

* **Agree to every printed digit (or identical JSON):** every script that was run (54 runs, including the two figure scripts and bessel_data.py), apart from the items listed next. Where a JSON value differs at all, the relative difference is at most 2e-7 (most are below 1e-9), which is floating-point round-off.
* **Round-off diagnostics only.** In `clock_squeezed_refs.txt` and `independent_checks/k2000_e03.txt` the only differing numbers are the diagnostic residuals (`inv ...`, `cross/|G| ...`, at the 1e-14 level) and a smallest eigenvalue of order 1e-7 in its tenth digit; in `clock_squeezed_min.txt` one printed zero changes sign (`-0.0000` versus `0.0000`); in `clock_glue_renorm_A.txt` the full-precision floats differ in their 12th digit. In `E5_renormalised_clock.json` the field `frame_err` (a round-off residual of order 1e-11) differs.
* **Ill-conditioned entries in `clock_form_fem_eps0.1_h0.02.json`.** With two BLAS threads (identical with the default), for the three largest walls (T = 16, 20, 24, where v_max is within 1e-7 of the corner) the energy differences `dE_K`, `dE_s` differ by up to 8% between runs and the `J_ok` flags change. These entries are dominated by round-off (the polar decomposition fails its own check there in both runs) and are not used in either paper; the quantities [main paper] does use (the low symplectic frequencies) agree to every digit.
* **Thread-count sensitivity.** `jk_legendre_split.py`, `jk_weights_legendre.py` and `independent_checks/trdiff.py` reproduce the shipped files exactly with the default BLAS thread count. Run with one or two BLAS threads, their K = 600 and 1200 values move in the fourth significant digit (for example -0.086059 becomes -0.085733), and `trdiff.py`'s K = 2000 value moves from -0.0858 to -0.0948. The Legendre basis is ill-conditioned at large K; the papers quote these constants only to two or three digits (c_pot = -0.252, tr C(Gamma_K - Gamma_s) ≈ -0.086), which is stable.
* **Annotations.** `results/jk_fourier_kernel.txt` ends with two comment lines (starting `#`) that were added after the run; `reproduce_fast.py` ignores comment lines. `results/independent_checks/trdiff_eps0.1.txt` holds the four printed numbers reformatted onto one line. `converse_kink_potential.py` also prints the table of `converse_kink.py` (it imports that module); the shipped file holds only its own last four lines.
* **New result files.** `results/blind_ThmC/*.txt` and `results/independent_checks/controls.txt` did not exist before; they are the outputs of this verification run. (`galerkin.txt` was regenerated with the default thread count; only its printed |J^2+1| residuals depend on it). They agree with the values recorded when these checks were first run (5.8247e-3 and 5.8481e-3 at eps = 0.1, N = 400, bracketing the exact-mode value 5.8538e-3 of [main paper]; c(0.1) = 0.06835).

**Not re-run (class h, hours each):** `jk_modesum.py` (both runs), `jk_pointsplit_eps.py` (both), `jk_phismear.py` (both), `jk_shapes_modesum.py` (all four), `independent_checks/poly.py` at eps = 0.1, K = 3000, and `independent_checks/poly_v.py` (no shipped output). Their shipped outputs are from the original runs; the downstream analyses (`jk_shapes_analyse.py`, `jk_shapes_shift.py`, the figures) were re-run from them and agree.

## Licence

The code (`code/`, `figures/*.py`, `explorer/`, `reproduce_fast.py`) is released under the MIT licence (`LICENSE`). The numerical data and generated figures (`results/`, `figures/bessel_data.npz`, `figures/bessel_data.txt`, `figures/*.pdf`) are released under CC BY 4.0 (`LICENSE-DATA`). These two licences are defaults chosen for this release; the authors should confirm them before publication.

## Citation

If you use this code or data, please cite [main paper] and [companion paper]. Machine-readable metadata is in `CITATION.cff` (to be completed; no DOI has been minted yet).
