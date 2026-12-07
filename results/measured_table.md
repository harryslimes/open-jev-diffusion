# Measured experiment table

Generated from `results/aggregate.json`; raw episode paths are included there. Intervals are episode bootstrap intervals; three episodes give weak uncertainty estimates. Different observation/vision/control conditions are separate rows, not a ranked leaderboard.

| Policy / run | Scenario | Input | Mode | Ticks / chunk / execute / steps | Vision | n | Reward mean ± SD | Kills | Median / p95 ms | CUDA GiB | Device GiB |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| cycle / fixed-cycle | defend_the_center | pixels | direct | 4 / 2 / 2 / 1 | default | 3 | 4.000 ± 0.000 | 5.00 | 0.0 / 0.0 | 0.00 | CPU control |
| cycle / fixed-cycle-confirmation | defend_the_center | pixels | direct | 4 / 2 / 2 / 1 | default | 3 | 1.667 ± 2.082 | 2.67 | 0.0 / 0.0 | 0.00 | CPU control |
| diffusiongemma / gemma-direct-three-scenarios-sampling | deadly_corridor | pixels | direct | 8 / 1 / 1 / 1 | default | 3 | 168.778 ± 234.796 | 0.67 | 201.4 / 210.4 | 0.00 | 30.34 |
| diffusiongemma / checked-diffusiongemma-budgets | defend_the_center | pixels | direct | 8 / 1 / 1 / 1 | default | 3 | 1.000 ± 2.000 | 2.00 | 202.3 / 211.3 | 0.00 | 23.42 |
| diffusiongemma / evaluated-diffusiongemma-budgets | defend_the_center | pixels | direct | 8 / 1 / 1 / 1 | default | 3 | 0.667 ± 0.577 | 1.67 | 212.3 / 236.9 | 0.00 | 31.73 |
| diffusiongemma / gemma-direct-three-scenarios-sampling | defend_the_center | pixels | direct | 8 / 1 / 1 / 1 | default | 3 | 0.333 ± 1.155 | 1.33 | 200.4 / 213.2 | 0.00 | 30.32 |
| diffusiongemma / checked-diffusiongemma-budgets | defend_the_center | pixels | direct | 8 / 1 / 1 / 4 | default | 3 | 0.667 ± 1.155 | 1.67 | 333.6 / 345.3 | 0.00 | 23.42 |
| diffusiongemma / checked-diffusiongemma-budgets | defend_the_center | pixels | direct | 8 / 1 / 1 / 48 | default | 1 | 2.000 ± n/a | 3.00 | 2261.9 / 2340.0 | 0.00 | 23.28 |
| diffusiongemma / gemma-direct-three-scenarios-sampling | my_way_home | pixels | direct | 8 / 1 / 1 / 1 | default | 3 | -0.210 ± 0.000 | 0.00 | 199.7 / 209.2 | 0.00 | 30.34 |
| dream_vla / evaluated-dream_vla-ablations | deadly_corridor | pixels | direct | 8 / 1 / 1 / 1 | default | 3 | -24.868 ± 143.317 | 0.33 | 66.3 / 70.7 | 15.56 | 19.05 |
| dream_vla / confirmed-dream_vla-hidden-head | defend_the_center | pixels | adapted | 4 / 1 / 1 / 1 | default | 3 | 3.333 ± 1.155 | 4.33 | 58.9 / 62.9 | 15.58 | 18.42 |
| dream_vla / evaluated-dream_vla-head | defend_the_center | pixels | adapted | 4 / 1 / 1 / 1 | default | 3 | 1.000 ± 1.000 | 2.00 | 58.7 / 66.9 | 15.55 | 18.52 |
| dream_vla / confirmed-dream_vla-hidden-head | defend_the_center | pixels | direct | 4 / 1 / 1 / 1 | default | 3 | -0.333 ± 1.155 | 0.67 | 59.0 / 64.0 | 15.58 | 18.42 |
| dream_vla / dream-direct-combat | defend_the_center | pixels | direct | 4 / 1 / 1 / 1 | default | 3 | -0.333 ± 1.155 | 0.67 | 58.3 / 62.4 | 15.55 | 0.00 |
| dream_vla / evaluated-dream_vla-ablations | defend_the_center | pixels | direct | 4 / 1 / 1 / 1 | default | 3 | -0.333 ± 1.155 | 0.67 | 58.6 / 63.3 | 15.55 | 18.45 |
| dream_vla / evaluated-dream_vla-ablations | defend_the_center | pixels | direct | 4 / 4 / 2 / 1 | default | 3 | -1.000 ± 0.000 | 0.00 | 61.2 / 67.3 | 15.55 | 19.03 |
| dream_vla / evaluated-dream_vla-ablations | defend_the_center | pixels | direct | 4 / 4 / 2 / 4 | default | 3 | -0.667 ± 0.577 | 0.33 | 151.4 / 156.9 | 15.56 | 19.04 |
| dream_vla / evaluated-dream_vla-ablations | defend_the_center | pixels | direct | 4 / 4 / 4 / 1 | default | 3 | 0.000 ± 0.000 | 1.00 | 65.4 / 71.8 | 15.55 | 19.04 |
| dream_vla / evaluated-dream_vla-ablations | defend_the_center | pixels | direct | 4 / 8 / 4 / 1 | default | 3 | 2.000 ± 2.000 | 3.00 | 66.0 / 71.2 | 15.55 | 19.04 |
| dream_vla / evaluated-dream_vla-ablations | defend_the_center | pixels | direct | 4 / 16 / 4 / 1 | default | 3 | 1.333 ± 0.577 | 2.33 | 66.1 / 70.3 | 15.56 | 19.04 |
| dream_vla / evaluated-dream_vla-ablations | defend_the_center | pixels | direct | 16 / 1 / 1 / 1 | default | 3 | 0.667 ± 0.577 | 1.67 | 58.2 / 66.6 | 15.55 | 19.04 |
| dream_vla / evaluated-dream_vla-ablations | defend_the_center | pixels | generate (strict) | 4 / 1 / 1 / 4 | default | 3 | -0.333 ± 1.155 | 0.67 | 214.7 / 222.5 | 15.70 | 19.03 |
| dream_vla / evaluated-dream_vla-ablations | defend_the_center | pixels_state | direct | 4 / 1 / 1 / 1 | default | 3 | -0.333 ± 0.577 | 0.67 | 69.7 / 76.5 | 15.57 | 18.51 |
| dream_vla / evaluated-dream_vla-ablations | my_way_home | pixels | direct | 8 / 1 / 1 / 1 | default | 3 | -0.210 ± 0.000 | 0.00 | 60.7 / 65.1 | 15.55 | 19.05 |
| llada_v / llada-direct-three-scenarios | deadly_corridor | pixels | direct | 8 / 1 / 1 / 1 | anyres_max_4 | 3 | -115.925 ± 0.048 | 0.00 | 773.9 / 786.8 | 16.63 | 0.00 |
| llada_v / confirmed-llada_v-hidden-head | deadly_corridor | pixels | direct | 8 / 1 / 1 / 1 | pad | 3 | -115.925 ± 0.048 | 0.00 | 111.2 / 115.7 | 16.13 | 24.99 |
| llada_v / evaluated-llada_v-ablations | deadly_corridor | pixels | direct | 8 / 1 / 1 / 1 | pad | 3 | -115.925 ± 0.048 | 0.00 | 482.9 / 499.8 | 16.13 | 25.02 |
| llada_v / confirmed-llada_v-hidden-head | defend_the_center | pixels | adapted | 4 / 1 / 1 / 1 | pad | 3 | -0.667 ± 0.577 | 0.33 | 106.4 / 110.9 | 16.13 | 19.51 |
| llada_v / evaluated-llada_v-head | defend_the_center | pixels | adapted | 4 / 1 / 1 / 1 | pad | 3 | -1.000 ± 0.000 | 0.00 | 473.2 / 488.3 | 16.13 | 19.57 |
| llada_v / confirmed-llada_v-hidden-head | defend_the_center | pixels | direct | 4 / 1 / 1 / 1 | pad | 3 | 0.333 ± 0.577 | 1.33 | 105.7 / 109.3 | 16.13 | 19.51 |
| llada_v / evaluated-llada_v-ablations | defend_the_center | pixels | direct | 4 / 1 / 1 / 1 | pad | 3 | 0.000 ± 0.000 | 1.00 | 473.2 / 492.3 | 16.13 | 19.66 |
| llada_v / evaluated-llada_v-ablations | defend_the_center | pixels | direct | 4 / 4 / 2 / 1 | pad | 3 | 4.000 ± 0.000 | 5.00 | 477.3 / 493.5 | 16.13 | 24.96 |
| llada_v / evaluated-llada_v-ablations | defend_the_center | pixels | direct | 4 / 4 / 2 / 4 | pad | 3 | 2.333 ± 1.528 | 3.33 | 734.3 / 753.3 | 16.13 | 24.98 |
| llada_v / evaluated-llada_v-ablations | defend_the_center | pixels | direct | 4 / 4 / 4 / 1 | pad | 3 | 3.000 ± 2.000 | 4.00 | 477.7 / 493.2 | 16.13 | 24.98 |
| llada_v / evaluated-llada_v-ablations | defend_the_center | pixels | direct | 4 / 8 / 4 / 1 | pad | 3 | 1.333 ± 0.577 | 2.33 | 478.6 / 495.2 | 16.13 | 24.99 |
| llada_v / evaluated-llada_v-ablations | defend_the_center | pixels | direct | 4 / 16 / 4 / 1 | pad | 3 | 1.333 ± 0.577 | 2.33 | 482.5 / 501.6 | 16.13 | 24.99 |
| llada_v / llada-direct-three-scenarios | defend_the_center | pixels | direct | 8 / 1 / 1 / 1 | anyres_max_4 | 3 | 0.000 ± 0.000 | 1.00 | 762.7 / 781.9 | 16.63 | 0.00 |
| llada_v / evaluated-llada_v-ablations | defend_the_center | pixels | direct | 16 / 1 / 1 / 1 | pad | 3 | 0.000 ± 0.000 | 1.00 | 477.7 / 494.7 | 16.13 | 25.00 |
| llada_v / confirmed-llada_v-hidden-head | defend_the_center | pixels | generate (leading) | 4 / 1 / 1 / 4 | pad | 3 | 0.000 ± 0.000 | 1.00 | 548.7 / 552.9 | 19.32 | 24.98 |
| llada_v / evaluated-llada_v-ablations | defend_the_center | pixels | generate (strict) | 4 / 1 / 1 / 4 | pad | 3 | 0.000 ± 0.000 | 1.00 | 1000.7 / 1020.0 | 19.32 | 24.94 |
| llada_v / evaluated-llada_v-ablations | defend_the_center | pixels_state | direct | 4 / 1 / 1 / 1 | pad | 3 | 0.000 ± 0.000 | 1.00 | 491.6 / 508.2 | 16.13 | 19.45 |
| llada_v / llada-direct-three-scenarios | my_way_home | pixels | direct | 8 / 1 / 1 / 1 | anyres_max_4 | 3 | -0.210 ± 0.000 | 0.00 | 769.0 / 783.9 | 16.63 | 0.00 |
| llada_v / confirmed-llada_v-hidden-head | my_way_home | pixels | direct | 8 / 1 / 1 / 1 | pad | 3 | -0.210 ± 0.000 | 0.00 | 106.7 / 111.3 | 16.13 | 24.99 |
| llada_v / evaluated-llada_v-ablations | my_way_home | pixels | direct | 8 / 1 / 1 / 1 | pad | 3 | -0.210 ± 0.000 | 0.00 | 476.7 / 490.1 | 16.13 | 25.02 |
| openjev / openjev-combat | defend_the_center | privileged_labels | direct | 4 / 1 / 1 / 1 | default | 3 | 0.000 ± 0.000 | 1.00 | 314.3 / 396.7 | 8.87 | 0.00 |
| oracle / oracle-combat | defend_the_center | privileged_labels | direct | 4 / 1 / 1 / 1 | default | 3 | 18.333 ± 2.309 | 19.33 | 0.0 / 0.0 | 0.00 | CPU control |

Device 0 means not sampled in early runs, not zero GPU use. CUDA is caller-process allocation; for vLLM it excludes the model worker. Device-wide memory includes display/driver overhead. All gameplay uses synchronous simulation; videos use simulation time.
