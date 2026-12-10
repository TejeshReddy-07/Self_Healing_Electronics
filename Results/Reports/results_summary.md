# Results summary (auto-generated)
Generated 2026-11-25T11:47:24. All numbers are read from Results/Tables.

* Files inventoried: 36 (read errors: 0).
* Tensile tests analysed: 22; rupture detected in 22.
* Figures generated: 47.

## Pristine tensile means by material
| metric                             |     MA5 |    MI5 |    MA25 |    MI25 |
|:-----------------------------------|--------:|-------:|--------:|--------:|
| Max. tensile stress (MPa)          |   0.512 |  0.353 |   0.473 |   0.285 |
| Secant modulus at 50 % (MPa)       |   0.469 |  0.751 |   0.158 |   0.286 |
| Strain at break (%)                | 137.332 | 49.215 | 528.83  | 114.003 |
| Toughness, area to break (MJ m^-3) |   0.395 |  0.092 |   1.25  |   0.174 |
| Young's modulus 2-10 % (MPa)       |   0.878 |  0.788 |   0.274 |   0.435 |

## Healing / condition ratios (%)
| material   | condition                 | reference                     |   n_reference |   ratio_max_stress_MPa_pct |   ratio_strain_at_break_pct_pct |   ratio_toughness_MJ_per_m3_pct | note                                                         |
|:-----------|:--------------------------|:------------------------------|--------------:|---------------------------:|--------------------------------:|--------------------------------:|:-------------------------------------------------------------|
| MA5        | unconfirmed_shwb          | all pristine of same material |             6 |                       83.8 |                            67.3 |                            56.4 | ratio only - condition unconfirmed, not a healing efficiency |
| MA5        | unconfirmed_shwb          | same-date pristine            |             2 |                       66.1 |                            71.2 |                            47.6 | ratio only - condition unconfirmed, not a healing efficiency |
| MA5        | healed_24h_RT             | all pristine of same material |             6 |                      113.4 |                            82.6 |                            94.8 | healing efficiency (n=1 healed test)                         |
| MA5        | healed_24h_RT             | same-date pristine            |             2 |                       91.6 |                            70.8 |                            69.3 | healing efficiency (n=1 healed test)                         |
| MA5        | healed_1h_75C             | all pristine of same material |             6 |                       61.5 |                            68.5 |                            43.3 | healing efficiency (n=1 healed test)                         |
| MA5        | healed_1h_75C             | same-date pristine            |             1 |                      117.5 |                           101.1 |                           112   | healing efficiency (n=1 healed test)                         |
| MA25       | healed_24h_RT             | all pristine of same material |             5 |                      100.3 |                            79.9 |                            84.3 | healing efficiency (n=1 healed test)                         |
| MA25       | healed_24h_RT             | same-date pristine            |             1 |                       81.8 |                            88.8 |                            77.1 | healing efficiency (n=1 healed test)                         |
| MA25       | healed_1h_75C             | all pristine of same material |             5 |                       36.1 |                            51.2 |                            21.4 | healing efficiency (n=1 healed test)                         |
| MA25       | healed_1h_75C             | same-date pristine            |             0 |                      nan   |                           nan   |                           nan   | no pristine test on this date                                |
| MA25       | unconfirmed_heat120C15min | all pristine of same material |             5 |                       77.8 |                            55.9 |                            48.5 | ratio only - condition unconfirmed, not a healing efficiency |
| MA25       | unconfirmed_heat120C15min | same-date pristine            |             1 |                       63.5 |                            62.1 |                            44.4 | ratio only - condition unconfirmed, not a healing efficiency |

## Electrical breakdown (Weibull)
| material   |   n |   mean_kV_per_mm |   sd_kV_per_mm |   weibull_scale_MLE |   weibull_shape_MLE | scale_95CI   |
|:-----------|----:|-----------------:|---------------:|--------------------:|--------------------:|:-------------|
| MA5        |  10 |            66.23 |          16.28 |               72.3  |                5.19 | 62.0-80.1    |
| MI5        |  10 |            76.34 |          26.3  |               85.27 |                3.29 | 67.7-102.1   |
| MA25       |  10 |            64.26 |           9.39 |               68.13 |                8.53 | 61.8-72.7    |
| MI25       |  10 |            93.35 |          15.59 |               99.33 |                8.72 | 90.2-104.7   |

## Dielectric values at 20 °C
| material   |   temperature_C |   frequency_Hz |   eps_real |   eps_imag |   tan_delta |   sigma_real_S_per_cm |
|:-----------|----------------:|---------------:|-----------:|-----------:|------------:|----------------------:|
| MA5        |              20 |          0.1   |     11.618 |    8.801   |    0.7575   |             4.896e-13 |
| MA5        |              20 |          1     |      7.156 |    2.829   |    0.3954   |             1.574e-12 |
| MA5        |              20 |       1000     |      4.014 |    0.2113  |    0.05264  |             1.176e-10 |
| MA5        |              20 |          1e+06 |      3.39  |    0.07677 |    0.02264  |             4.271e-08 |
| MI5        |              20 |          0.1   |      5.369 |    4.888   |    0.9104   |             2.719e-13 |
| MI5        |              20 |          1     |      4.605 |    0.6412  |    0.1392   |             3.567e-13 |
| MI5        |              20 |       1000     |      4.19  |    0.09505 |    0.02269  |             5.288e-11 |
| MI5        |              20 |          1e+06 |      3.782 |    0.06949 |    0.01838  |             3.866e-08 |
| MA25       |              20 |          0.1   |      3.213 |    0.1323  |    0.04116  |             7.359e-15 |
| MA25       |              20 |          1     |      3.178 |    0.02535 |    0.007977 |             1.411e-14 |
| MA25       |              20 |       1000     |      3.117 |    0.0203  |    0.006512 |             1.129e-11 |
| MA25       |              20 |          1e+06 |      3.03  |    0.01297 |    0.004281 |             7.218e-09 |
| MI25       |              20 |          0.1   |      3.515 |    1.153   |    0.3281   |             6.415e-14 |
| MI25       |              20 |          1     |      3.453 |    0.135   |    0.03909  |             7.51e-14  |
| MI25       |              20 |       1000     |      3.386 |    0.0159  |    0.004696 |             8.845e-12 |
| MI25       |              20 |          1e+06 |      3.311 |    0.01531 |    0.004622 |             8.515e-09 |

## FTIR carbonyl band
| sample          |   carbonyl_max_cm1 |   carbonyl_height_rel_SiCH3 |   carbonyl_area_rel |
|:----------------|-------------------:|----------------------------:|--------------------:|
| APDMS           |             1653.7 |                      0.0123 |               1.193 |
| MA5_prepolymer  |             1709.1 |                      0.0413 |               1.299 |
| MI5_prepolymer  |             1714   |                      0.0799 |               4.131 |
| MA5_network_0d  |             1734.2 |                      0.2832 |              14.778 |
| MA5_network_30d |             1735.2 |                      0.1577 |               9.422 |
| MI5_network_0d  |             1711.5 |                      0.0455 |               3.612 |
| MI5_network_30d |             1738.5 |                      0.0547 |               4.534 |

## Electrical self-healing evidence audit
| criterion                                                           | present   | evidence_and_comment                                                                                                           |
|:--------------------------------------------------------------------|:----------|:-------------------------------------------------------------------------------------------------------------------------------|
| Electrical resistance measurements                                  | No        | No resistance column or file anywhere in the dataset.                                                                          |
| Electrical conductivity measurements                                | Partial   | BDS gives AC conductivity sigma' (0.1 Hz-1 MHz) of intact films only.                                                          |
| Resistance / conductivity before and after damage                   | No        | Healing codes (sh24hrt, 1h75csh, shwb) occur only in tensile files; no electrical file refers to a damaged or healed specimen. |
| Recovery of an electrical property over time                        | No        | BDS/EBD files have no time axis; 'time' hits come only from tensile files.                                                     |
| Repeated damage-and-repair cycles                                   | No        | No cycle data of any kind.                                                                                                     |
| Dielectric or impedance measurements                                | Yes       | Novocontrol BDS temperature sweeps (eps', eps'', tan delta) for MA5, MA25, MI5, MI25.                                          |
| Electrical breakdown measurements                                   | Yes       | 10 breakdown values per material (kV/mm) on intact films; no repeated breakdown on the same spot.                              |
| Measured electrical-healing file added (Dataset/Electrical_Healing) | No        | Not yet; protocol and analysis module are ready (PROTOCOL.md)                                                                  |

## Comparison with source paper
| quantity                             | source_paper   | this_reanalysis                                                  |
|:-------------------------------------|:---------------|:-----------------------------------------------------------------|
| EBD MA5 (kV/mm)                      | 65 ± 16        | 66.2 ± 16.3                                                      |
| EBD MI5 (kV/mm)                      | 77 ± 27        | 76.3 ± 26.3                                                      |
| EBD MA25 (kV/mm)                     | 64 ± 9         | 64.3 ± 9.4                                                       |
| EBD MI25 (kV/mm)                     | 93 ± 16        | 93.3 ± 15.6                                                      |
| Healing efficiency MA5, 24 h RT (%)  | 85             | stress 91.6, strain 70.8, toughness 69.3 (vs same-date pristine) |
| Healing efficiency MA25, 24 h RT (%) | 85             | stress 81.8, strain 88.8, toughness 77.1 (vs same-date pristine) |