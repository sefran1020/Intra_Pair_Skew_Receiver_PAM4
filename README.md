# Receiver-margin uncertainty in 53.125-GBd PAM-4 striplines

Data and code for a numerical study of 250-mm differential striplines on Megtron 6 and FR-4. The study compares numerical resolution, material-model choice and fabrication tolerances in receiver units, namely signed eye height (EH, mV) and channel operating margin (COM, dB), and examines how their order changes when intra-pair skew is restricted.

The repository is independent of any journal, hosting service, operating system or local path.

## Quick start

Python 3.11 or later.

```
python -m pip install -r requirements.txt
python reproduce.py figures
```

This reads the archived data, recomputes the reported spreads, ratios and 3-dB crossings, compares them with the stored summaries and writes `sensitivity.pdf` and `threshold.pdf`. It needs no simulator.

## What can be repeated, and with what

| Level | Requires | Command |
| --- | --- | --- |
| 1. Reported values and figures | NumPy, Matplotlib | `python reproduce.py figures` |
| 2. 2-D field solver, eye height and tests | `requirements-simulation.txt` | `python -m pytest` |
| 3. COM values | Level 2, GNU Octave with the `io` package, COM 3.70 source | see below |
| 4. 3-D cells | Windows, CST Studio Suite, `pywin32` | `campana.correr_oe1_convergencia`, `campana.correr_oe2_factorial` |

Tests that need a missing tool are skipped and reported as such. The suite was run in clean environments on Windows 11 (Python 3.14, with Octave) and Ubuntu 24.04 (Python 3.12, without external tools). The LTspice test was skipped in both, and level 4 was not rerun from this copy. `requirements-lock.txt` lists the versions used for the archived results.

## External tools

Nothing is tied to a local path. Tools are taken from an environment variable or, if it is not set, from `PATH`.

| Variable | Tool |
| --- | --- |
| `OCTAVE_CLI` | GNU Octave command-line executable (11.3.0 was used) |
| `LTSPICE_EXE` | LTspice executable (optional pulse-response check) |
| `CST_WORK_DIR` | Short working folder for CST |

The COM code and its configuration workbook are third-party files and are not redistributed. Download COM 3.70 and the draft 3.1 KR configuration from the [IEEE P802.3ck tools page](https://www.ieee802.org/3/ck/public/tools/index.html) and run:

```
python analisis/com/prueba/parchear_octave.py <com_ieee8023_93a_370.m> <config_KR_d3p1.xlsx>
```

The SHA-256 of the source file used is `b756baf4fbd73ac1d9917e104b8cffba33eb6c1de9b47d5627c2d1a8f6424ac9`. The script leaves the original untouched and writes an Octave-compatible copy. `parche_octave.diff` shows every change. `analisis/com/referencia` holds one of our channels and the MATLAB R2023a results used to check the adaptation. The other channel listed there is a third-party file and is not included.

## Repeating the simulations

Run from `analisis`, for example `python -m campana.correr_oe4_regimen_mitigado`. **The campaign scripts write to `datos/` and replace the archived results**, so work on a copy. Order: OE1, OE2, OE3, OE4 and then `correr_complementaria_cruce`. The last one also needs the summaries and Touchstone files produced by OE4.

## Contents

| Path | Content |
| --- | --- |
| `reproduce.py` | Reported values and figures from archived data |
| `datos/registro_de_corridas.csv` | Register of the 1,071 main cases |
| `datos/campana/oe1` to `oe4` | Results per experiment |
| `datos/campana/complementaria_cruce` | 102 complementary cases, outside the register |
| `analisis/solver2d` | 2-D finite-element solver, material models, reference receiver |
| `analisis/campana` | Sampling, surrogates, Sobol indices, drivers |
| `analisis/entorno.py` | Location of external tools |
| `tests` | Integrity and recomputation checks |
| `SHA256SUMS` | Checksums of the archived data |

Touchstone files are not stored because of their size. The register keeps the SHA-256 of each one.

## Data dictionary

Code and field names are in Spanish.

| Name | Meaning |
| --- | --- |
| `OE1`, `OE2`, `OE3`, `OE4` | Convergence; material-model factorial; skew 0-39 ps; skew 0-4 ps plus threshold sweep |
| `id_corrida`, `laminado`, `conjunto` | Case identifier, laminate, subset (`train`, `val` or sweep) |
| `umbral_nom`, `umbral_peorforma` | 2-ps skew sweep, nominal and adverse model form |
| `cruce_*`, `transferencia_*`, `control_*` | 0.25-ps refinement, paired tolerance sets at 17 ps, repeated cases |
| `w_um`, `rz_um`, `skew_ps` | Trace width and foil Rz (micrometres), intra-pair skew (ps) |
| `delta_dk`, `rel_df` | Additive permittivity offset, relative loss-tangent offset |
| `modelo_dielectrico` | `djordjevic_1t`, `djordjevic_2t`, `tabulado` (tabulated) |
| `modelo_rugosidad` | `hammerstad`, `huray`, `gradiente` (gradient), `erd` (effective roughness dielectric) |
| `EH_mV`, `COM_dB`, `il_nyq_db` | Eye height, COM (package case 2), differential insertion loss at 26.5625 GHz |
| `causalidad_ok`, `pasividad_ok` | Causality and passivity checks |

## Scope

The results are numerical and describe an isolated pair without crosstalk. The available 3-D mesh did not establish convergence for every metric.

## License

| Material | License |
| --- | --- |
| Code, tests and documentation | MIT, see `LICENSE` |
| Data in `datos/` and `analisis/com/referencia/` | Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-DATA` |

The COM source code and its configuration workbook belong to third parties and are not included. The short excerpts of that code quoted in `parche_octave.diff` and `parchear_octave.py`, shown only to document the changes, are not covered by these licenses.

## Authors

| Name | Affiliation | ORCID |
| --- | --- | --- |
| Segundo Francisco Segura Altamirano | Universidad Nacional Pedro Ruiz Gallo, Lambayeque, Peru | [0000-0002-0103-7222](https://orcid.org/0000-0002-0103-7222) |
| Diana Mercedes Castro Cárdenas | Universidad Nacional Pedro Ruiz Gallo, Lambayeque, Peru | [0000-0001-8489-9671](https://orcid.org/0000-0001-8489-9671) |
| Roy Sigueñas Fernández | Universidad Nacional de Jaén, Jaén, Peru | [0000-0002-6205-574X](https://orcid.org/0000-0002-6205-574X) |
| Dolores Sánchez García | Universidad Nacional Pedro Ruiz Gallo, Lambayeque, Peru | [0000-0001-6902-6231](https://orcid.org/0000-0001-6902-6231) |
| Merly Liliana Yataco Bernaola | Universidad Nacional San Luis Gonzaga, Ica, Peru | [0000-0002-9874-4758](https://orcid.org/0000-0002-9874-4758) |
| Lucía Isabel Chamán Cabrera | Universidad Nacional Pedro Ruiz Gallo, Lambayeque, Peru | [0000-0003-2901-1427](https://orcid.org/0000-0003-2901-1427) |
| Nilton César Germán Reyes | Universidad Nacional Pedro Ruiz Gallo, Lambayeque, Peru | [0000-0003-0232-2129](https://orcid.org/0000-0003-0232-2129) |
| Carlos Leonardo Oblitas Vera | Universidad Nacional Pedro Ruiz Gallo, Lambayeque, Peru | [0000-0003-0272-9375](https://orcid.org/0000-0003-0272-9375) |

## Citation

Please cite the Zenodo deposit:

> S. F. Segura Altamirano, D. M. Castro Cárdenas, R. Sigueñas Fernández, D. Sánchez García, M. L. Yataco Bernaola, L. I. Chamán Cabrera, N. C. Germán Reyes and C. L. Oblitas Vera. Receiver-Margin Uncertainty in 53.125-GBd PAM-4 Striplines: Data and Code. Zenodo, 2026. https://doi.org/10.5281/zenodo.25705026

The working copy is on [GitHub](https://github.com/sefran1020/Intra_Pair_Skew_Receiver_PAM4).
