# SPA examples

Notebooks on state preparation A (SPA), the microwave adiabatic passage of TlF from J=0 to J=2.

The simulations in the accepted SPA paper (PRA, 2026) are **not** here. They are in
`CeNTREX-Argonne-SPA-testing`, folder `referee_response/`, which used this package at the commits tagged
`spa-paper` (pinned environment) and `spa-paper-s20` (joint fit shown in Figs. 6 and 7(a)).

| Example | What it shows |
|---|---|
| `SPA basic idea.ipynb` | **Start here.** Transfer from J = 0 to 2 with two ideal microwave beams |
| `SPA1 and SPA2 with background fields and RC leakage.ipynb` | Several background fields, including RC tones with their own carriers: final populations, their evolution along the path, and a frequency scan. Runs on CPU or GPU |
| `Experimental verification/SPA - singlet vs triplet, no background.ipynb` and its report | A complete study comparing the hyperfine sublevels. Figures and numbers come from `scripts/make_singlet_triplet_report_figures.py` |
| `Experimental verification/State evolution for experimental testing of SPA - J = 2.ipynb` | Evolution without microwaves while the electric field ramps down |

The saved outputs of all but the background-field notebook are from the original runs, before the same-J correction and
the centrex-tlf 0.4.3 constants.

The SPA1 horn is horizontal (k along x) and the SPA2 horn vertical (k along y). `SPA basic idea.ipynb` and the
background-field notebook leave out the field component along each beam; `state_prep.BeamPolarization` includes it.

Exploratory scan notebooks, near-duplicate variants and their saved results were removed on 2026-12-30. They are in the
git history up to commit `7cd26c3`.

`scripts/analyze_spa2_bg_feature.py` and `scripts/plot_spa2_right_bg_feature.py` study the
high-frequency background feature of the AP2 scan.
