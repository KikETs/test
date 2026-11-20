# Revision code (iScience, November 2026)

This folder holds the code used for the revised manuscript "Endpoint-aware generative prioritization of polymer electrolytes with molecular dynamics reassessment". The input files and compact results of the simulations are deposited on Zenodo (see the Data and code availability statement of the manuscript).

## Endpoint audit correction

`MY_PAPER_RELATED/selfies-psmiles/common/repr_utils.py` (`insert_two_endpoints`) reinserted the second endpoint after, instead of before, the token at its recorded index, which shifted interior endpoints by one token. The function is corrected here, and `data/filters.py` now accepts a structure only if the reconstructed string and its SELFIES-PSMILES round trip have the same RDKit canonical graph as the input. `analysis/endpoint_audit/` contains the audit scripts used for the corrected corpus.

## Layout

| Folder | Contents | Manuscript |
|---|---|---|
| `md_pipeline/` | Polymer building (PySoftK, vendored), packing, topology generation, equilibration, and production phases | STAR Methods, generated-candidate MD |
| `campaigns/uniform_100ns/` | Continuation and re-equilibration of the original 60 candidates to 100 ns under the uniform protocol | Figure 9, Table 2 |
| `campaigns/independent_packings/` | Preparation of the second and third independent packings | Document S1, Table S25 |
| `campaigns/equal_budget_p4/` | Matched training, generation, PI1M library sampling, ranking, and selection for the equal-budget comparison (`protocol.json` records seeds and rules) | Figure 8B, Table S27 |
| `campaigns/five_target_p5_and_peo/` | Registration of the five-target candidates and the PEO reference | Figure 8A, Table S27 |
| `campaigns/extension_300ns/` | Continuation of seven systems to 300–500 ns | Document S1, Figure S2 |
| `campaigns/reference_rerun/` | Rebuild of 26 reference polymers and production with the original and uniform settings | Figure 12, Table S24 |
| `postprocessing/` | Static cluster Nernst–Einstein (cNE0) analysis, association-definition variants, collective conductivity, and diffusion fits | STAR Methods, harmonized static cNE0 analysis |
| `analysis/md_and_figures/` | Candidate-level statistics, applicability domain, surrogate diagnostics, transference, figures | Figures 8–11, Tables S15–S28 |
| `analysis/extension_300ns/` | Long-trajectory and Li–chain coupling analysis | Figure 11B, Table S25b |
| `analysis/reference_rerun/` | Reference comparison and Figure 12 | Figure 12, Tables S23–S24 |
| `analysis/ionization_potential/` | GFN2-xTB screen and ωB97X/def2-SVP recalculation of oligomer ionization potentials | Table 4, Table S30 |

Scripts keep the absolute paths of the machines on which they were run; private network addresses were replaced by `<private-host>`. Queue, archive, and node-management utilities that only moved files between machines are not included.
