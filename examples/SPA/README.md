# SPA examples

Notebooks on state preparation A (SPA), the microwave adiabatic passage of TlF from J=0 to J=2.

The simulations in the accepted SPA paper (PRA, 2026) are **not** here. They are in
`CeNTREX-Argonne-SPA-testing`, folder `referee_response/`, which used this package at the commits tagged
`spa-paper` (pinned environment) and `spa-paper-s20` (joint fit shown in Figs. 6 and 7(a)).

| Notebook, in `Experimental verification/` unless noted | Status |
|---|---|
| `SPA2 for paper.ipynb` | AP2 scan simulation of the **submitted** paper; replaced by the joint fit |
| `SPA - singlet vs triplet, no background.ipynb`, `SPA - singlet vs triplet report.md` | Comparison of the hyperfine sublevels. Figures and numbers come from `scripts/make_singlet_triplet_report_figures.py` |
| `SPA basic idea.ipynb` (this folder), `Naive SPA - *.ipynb` | Introductory examples |
| `SPA1 - *.ipynb`, `SPA1 parameter scan data analysis.ipynb`, `SPA2 - *.ipynb`, `SPA - J23 RC background.ipynb` | Exploratory scans of power, detuning, velocity and background microwaves |
| `State evolution for experimental testing of SPA - *.ipynb` | Exploratory state evolution, with and without the field shield |

`Experimental verification/results/` holds the scan output of the exploratory notebooks.
`scripts/analyze_spa2_bg_feature.py` and `scripts/plot_spa2_right_bg_feature.py` study the
high-frequency background feature of the AP2 scan.
