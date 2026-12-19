# SD-JEPA v2 results

## Development (validation split, bracketed, r = 0)
| Method | Brier ↓ | Log ↓ | Acc ↑ | F1 (9) ↑ | F1 (groups) ↑ | ECE ↓ | Contact F1 ↑ | Rock MAE (m) ↓ | Rock 90% cover | Rock width (m) | SPT RMSE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Depth prior | 0.774 | 1.685 | 0.335 | 0.196 | 0.348 | 0.012 | 0.431 | 7.31 | 0.89 | 23.8 | 0.741 |
| Nearest neighbour | 0.575 | 1.297 | 0.623 | 0.601 | 0.707 | 0.047 | 0.545 | 3.89 | 0.90 | 16.5 | 0.681 |
| IDW indicators | 0.486 | 1.041 | 0.648 | 0.648 | 0.769 | 0.038 | 0.539 | 3.33 | 0.90 | 14.2 | 0.591 |
| Indicator kriging | 0.481 | 1.034 | 0.652 | 0.656 | 0.772 | 0.051 | 0.545 | 3.27 | 0.92 | 14.7 | 0.591 |
| Layer correlation (GC) | 0.478 | 1.019 | 0.652 | 0.652 | 0.776 | 0.028 | 0.545 | 3.50 | 0.90 | 15.4 | 0.591 |
| Supervised, no distance | 0.529 | 1.054 | 0.593 | 0.613 | 0.736 | 0.013 | 0.484 | 4.81 | 0.91 | 21.6 | 0.791 |
| SD-JEPA, no distance | 0.528 | 1.055 | 0.593 | 0.616 | 0.743 | 0.011 | 0.479 | 4.81 | 0.91 | 21.4 | 0.787 |
| Supervised control | 0.447 | 0.880 | 0.670 | 0.676 | 0.787 | 0.006 | 0.556 | 3.84 | 0.92 | 18.7 | 0.733 |
| SD-JEPA | 0.450 | 0.889 | 0.667 | 0.674 | 0.788 | 0.006 | 0.544 | 3.88 | 0.92 | 18.7 | 0.734 |

2663 queries in 665 projects; depth to rock scored on 1529 queries with a known capped value; SPT on 13410 exact tests.

## Development test (exploratory, bracketed, r = 0)
| Method | Brier ↓ | Log ↓ | Acc ↑ | F1 (9) ↑ | F1 (groups) ↑ | ECE ↓ | Contact F1 ↑ | Rock MAE (m) ↓ | Rock 90% cover | Rock width (m) | SPT RMSE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Depth prior | 0.789 | 1.734 | 0.309 | 0.181 | 0.323 | 0.020 | 0.436 | 7.99 | 0.85 | 23.8 | 0.719 |
| Nearest neighbour | 0.575 | 1.304 | 0.628 | 0.541 | 0.574 | 0.056 | 0.535 | 3.91 | 0.90 | 16.2 | 0.642 |
| IDW indicators | 0.494 | 1.081 | 0.641 | 0.554 | 0.590 | 0.038 | 0.528 | 3.38 | 0.89 | 14.1 | 0.565 |
| Indicator kriging | 0.492 | 1.076 | 0.643 | 0.555 | 0.591 | 0.047 | 0.523 | 3.36 | 0.90 | 14.6 | 0.565 |
| Layer correlation (GC) | 0.486 | 1.064 | 0.649 | 0.559 | 0.597 | 0.027 | 0.536 | 3.52 | 0.90 | 15.2 | 0.565 |
| Supervised, no distance | 0.547 | 1.104 | 0.576 | 0.489 | 0.554 | 0.009 | 0.457 | 5.09 | 0.91 | 21.4 | 0.774 |
| SD-JEPA, no distance | 0.546 | 1.107 | 0.577 | 0.492 | 0.555 | 0.009 | 0.454 | 5.06 | 0.91 | 21.3 | 0.778 |
| Supervised control | 0.453 | 0.906 | 0.663 | 0.571 | 0.608 | 0.007 | 0.540 | 3.92 | 0.91 | 18.5 | 0.697 |
| SD-JEPA | 0.456 | 0.917 | 0.663 | 0.573 | 0.608 | 0.011 | 0.530 | 3.94 | 0.90 | 18.6 | 0.705 |

1305 queries in 345 projects; depth to rock scored on 768 queries with a known capped value; SPT on 7403 exact tests.

## Selections
```json
{
 "comparator": "gc",
 "comparator_val_brier": {
  "gc": 0.4780604864631919,
  "idw": 0.48625452106883316,
  "ik": 0.48141987831285205,
  "nearest": 0.5753410789083724,
  "prior": 0.774003394465543
 },
 "lr_table": {
  "jepa_dist": {
   "0.0003": 1.5575701908080677,
   "0.001": 1.558277119937211
  },
  "jepa_nodist": {
   "0.0003": 1.6380975065122307,
   "0.001": 1.6427644266990797
  },
  "sup_dist": {
   "0.0003": 1.5573525458500965,
   "0.001": 1.554483823195598
  },
  "sup_nodist": {
   "0.0003": 1.6410094301109557,
   "0.001": 1.644179559044841
  }
 },
 "neural": {
  "jepa_dist": {
   "lr": 0.0003,
   "runs": [
    "/vol/sdjepa/v2/v2-20261218/train/jepa_dist_lr0.0003_s0",
    "/vol/sdjepa/v2/v2-20261218/train/jepa_dist_lr0.0003_s1",
    "/vol/sdjepa/v2/v2-20261218/train/jepa_dist_lr0.0003_s2"
   ]
  },
  "jepa_nodist": {
   "lr": 0.0003,
   "runs": [
    "/vol/sdjepa/v2/v2-20261218/train/jepa_nodist_lr0.0003_s0",
    "/vol/sdjepa/v2/v2-20261218/train/jepa_nodist_lr0.0003_s1",
    "/vol/sdjepa/v2/v2-20261218/train/jepa_nodist_lr0.0003_s2"
   ]
  },
  "sup_dist": {
   "lr": 0.001,
   "runs": [
    "/vol/sdjepa/v2/v2-20261218/train/sup_dist_lr0.001_s0",
    "/vol/sdjepa/v2/v2-20261218/train/sup_dist_lr0.001_s1",
    "/vol/sdjepa/v2/v2-20261218/train/sup_dist_lr0.001_s2"
   ]
  },
  "sup_nodist": {
   "lr": 0.0003,
   "runs": [
    "/vol/sdjepa/v2/v2-20261218/train/sup_nodist_lr0.0003_s0",
    "/vol/sdjepa/v2/v2-20261218/train/sup_nodist_lr0.0003_s1",
    "/vol/sdjepa/v2/v2-20261218/train/sup_nodist_lr0.0003_s2"
   ]
  }
 }
}
```

### Validation: 2x2 ablation (Brier, r = 0)
| Objective | Brk: distance | Brk: no distance | 1-s: distance | 1-s: no distance |
|---|---|---|---|---|
| JEPA + supervised | 0.450 | 0.528 | 0.505 | 0.572 |
| Supervised only | 0.447 | 0.529 | 0.504 | 0.571 |

### Validation: Brier by thinning radius (bracketed)
| Method | r=0 m | r=50 m | r=100 m | r=200 m |
|---|---|---|---|---|
| Depth prior | 0.774 | 0.774 | 0.774 | 0.774 |
| Nearest neighbour | 0.575 | 0.648 | 0.697 | 0.741 |
| IDW indicators | 0.486 | 0.570 | 0.630 | 0.688 |
| Indicator kriging | 0.481 | 0.563 | 0.625 | 0.683 |
| Layer correlation (GC) | 0.478 | 0.564 | 0.625 | 0.686 |
| Supervised, no distance | 0.529 | 0.572 | 0.616 | 0.662 |
| SD-JEPA, no distance | 0.528 | 0.572 | 0.617 | 0.664 |
| Supervised control | 0.447 | 0.530 | 0.591 | 0.640 |
| SD-JEPA | 0.450 | 0.533 | 0.592 | 0.640 |
Queries per radius: 2663, 2663, 2663, 2663

### Validation: Brier by realised nearest-context distance (r = 0, all queries)
| Method | 0-25 m | 25-50 m | 50-100 m | 100-200 m | >200 m |
|---|---|---|---|---|---|
| Depth prior | 0.784 | 0.777 | 0.782 | 0.782 | 0.752 |
| Nearest neighbour | 0.559 | 0.599 | 0.646 | 0.681 | 0.662 |
| IDW indicators | 0.479 | 0.527 | 0.579 | 0.604 | 0.626 |
| Indicator kriging | 0.475 | 0.521 | 0.573 | 0.597 | 0.613 |
| Layer correlation (GC) | 0.473 | 0.521 | 0.570 | 0.603 | 0.622 |
| Supervised, no distance | 0.528 | 0.545 | 0.597 | 0.587 | 0.610 |
| SD-JEPA, no distance | 0.527 | 0.545 | 0.598 | 0.585 | 0.610 |
| Supervised control | 0.441 | 0.487 | 0.547 | 0.581 | 0.590 |
| SD-JEPA | 0.445 | 0.489 | 0.548 | 0.585 | 0.591 |
| Queries (projects) | 1415 (458) | 1725 (535) | 803 (339) | 462 (236) | 428 (182) |

### Development test: 2x2 ablation (Brier, r = 0)
| Objective | Brk: distance | Brk: no distance | 1-s: distance | 1-s: no distance |
|---|---|---|---|---|
| JEPA + supervised | 0.456 | 0.546 | 0.498 | 0.577 |
| Supervised only | 0.453 | 0.547 | 0.495 | 0.578 |

### Development test: Brier by thinning radius (bracketed)
| Method | r=0 m | r=50 m | r=100 m | r=200 m |
|---|---|---|---|---|
| Depth prior | 0.789 | 0.789 | 0.789 | 0.789 |
| Nearest neighbour | 0.575 | 0.666 | 0.721 | 0.764 |
| IDW indicators | 0.494 | 0.594 | 0.655 | 0.712 |
| Indicator kriging | 0.492 | 0.593 | 0.653 | 0.709 |
| Layer correlation (GC) | 0.486 | 0.588 | 0.652 | 0.711 |
| Supervised, no distance | 0.547 | 0.602 | 0.643 | 0.690 |
| SD-JEPA, no distance | 0.546 | 0.601 | 0.645 | 0.691 |
| Supervised control | 0.453 | 0.556 | 0.613 | 0.662 |
| SD-JEPA | 0.456 | 0.558 | 0.616 | 0.665 |
Queries per radius: 1305, 1305, 1305, 1305

### Development test: Brier by realised nearest-context distance (r = 0, all queries)
| Method | 0-25 m | 25-50 m | 50-100 m | 100-200 m | >200 m |
|---|---|---|---|---|---|
| Depth prior | 0.790 | 0.784 | 0.797 | 0.791 | 0.811 |
| Nearest neighbour | 0.580 | 0.593 | 0.651 | 0.644 | 0.715 |
| IDW indicators | 0.498 | 0.523 | 0.576 | 0.575 | 0.672 |
| Indicator kriging | 0.492 | 0.520 | 0.567 | 0.572 | 0.651 |
| Layer correlation (GC) | 0.493 | 0.516 | 0.572 | 0.571 | 0.675 |
| Supervised, no distance | 0.542 | 0.554 | 0.607 | 0.596 | 0.671 |
| SD-JEPA, no distance | 0.542 | 0.555 | 0.607 | 0.598 | 0.668 |
| Supervised control | 0.462 | 0.482 | 0.548 | 0.556 | 0.635 |
| SD-JEPA | 0.470 | 0.484 | 0.551 | 0.561 | 0.638 |
| Queries (projects) | 725 (229) | 831 (246) | 378 (149) | 190 (93) | 145 (74) |

### Seeds (bracketed Brier, r = 0)
| Variant | Val seed 0 | Val seed 1 | Val seed 2 | Dev-test seed 0 | Dev-test seed 1 | Dev-test seed 2 | Val ensemble | Dev-test ensemble |
|---|---|---|---|---|---|---|---|---|
| SD-JEPA | 0.4507 | 0.4534 | 0.4527 | 0.4582 | 0.4584 | 0.4571 | 0.4499 | 0.4555 |
| Supervised control | 0.4499 | 0.4508 | 0.4484 | 0.4565 | 0.4551 | 0.4563 | 0.4466 | 0.4530 |
| SD-JEPA, no distance | 0.5291 | 0.5304 | 0.5300 | 0.5477 | 0.5486 | 0.5451 | 0.5284 | 0.5459 |
| Supervised, no distance | 0.5315 | 0.5302 | 0.5303 | 0.5482 | 0.5486 | 0.5481 | 0.5289 | 0.5466 |

### Learned attention bias (relative to a hole 1 m away, same depth; per head)
```json
{
 "jepa_dist": {
  "rel_bias_at_m": {
   "10": [
    -1.0089999437332153,
    -0.7910000085830688,
    -0.36399999260902405,
    -0.3190000057220459
   ],
   "50": [
    -3.640000104904175,
    -2.9820001125335693,
    -2.2200000286102295,
    -1.1299999952316284
   ],
   "100": [
    -5.348999977111816,
    -4.418000221252441,
    -3.7100000381469727,
    -1.6059999465942383
   ],
   "200": [
    -7.331999778747559,
    -6.013999938964844,
    -5.539000034332275,
    -2.1019999980926514
   ],
   "500": [
    -10.03600025177002,
    -7.928999900817871,
    -8.114999771118164,
    -2.624000072479248
   ],
   "1000": [
    -12.628000259399414,
    -9.288000106811523,
    -10.631999969482422,
    -2.8359999656677246
   ]
  }
 },
 "sup_dist": {
  "rel_bias_at_m": {
   "10": [
    -0.8980000019073486,
    -0.625,
    -0.09099999815225601,
    -0.08299999684095383
   ],
   "50": [
    -3.8540000915527344,
    -3.4670000076293945,
    -1.7949999570846558,
    -0.9670000076293945
   ],
   "100": [
    -5.892000198364258,
    -5.498000144958496,
    -3.1700000762939453,
    -1.6399999856948853
   ],
   "200": [
    -8.246999740600586,
    -7.752999782562256,
    -4.743000030517578,
    -2.3949999809265137
   ],
   "500": [
    -11.314000129699707,
    -10.38700008392334,
    -6.665999889373779,
    -3.2869999408721924
   ],
   "1000": [
    -13.937000274658203,
    -12.107999801635742,
    -8.095000267028809,
    -3.8519999980926514
   ]
  }
 }
}
```
### Example queries (development test, fixed rule)
```json
[{"row": 669, "nn": 14.996779441833496, "left_m": 31.994239807128906, "right_m": 14.996779441833496}, {"row": 1678, "nn": 35.00631332397461, "left_m": 41.82864761352539, "right_m": 35.00631332397461}, {"row": 278, "nn": 69.48638153076172, "left_m": 69.48638153076172, "right_m": 94.46259307861328}, {"row": 786, "nn": 130.94113159179688, "left_m": 268.47760009765625, "right_m": 130.94113159179688}]
```

## Confirmatory test (fresh pool, bracketed, r = 0)
| Method | Brier ↓ | Log ↓ | Acc ↑ | F1 (9) ↑ | F1 (groups) ↑ | ECE ↓ | Contact F1 ↑ | Rock MAE (m) ↓ | Rock 90% cover | Rock width (m) | SPT RMSE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Depth prior | 0.759 | 1.662 | 0.355 | 0.190 | 0.350 | 0.021 | 0.423 | 8.39 | 0.82 | 23.8 | 0.750 |
| Nearest neighbour | 0.537 | 1.195 | 0.657 | 0.626 | 0.743 | 0.083 | 0.559 | 3.53 | 0.92 | 16.6 | 0.642 |
| IDW indicators | 0.461 | 0.980 | 0.671 | 0.640 | 0.757 | 0.049 | 0.547 | 3.16 | 0.90 | 14.2 | 0.564 |
| Indicator kriging | 0.456 | 0.970 | 0.675 | 0.645 | 0.765 | 0.058 | 0.550 | 3.14 | 0.92 | 14.8 | 0.564 |
| Layer correlation (GC) | 0.448 | 0.945 | 0.681 | 0.650 | 0.768 | 0.037 | 0.553 | 3.26 | 0.91 | 15.4 | 0.564 |
| Supervised, no distance | 0.514 | 1.014 | 0.611 | 0.583 | 0.698 | 0.014 | 0.482 | 4.78 | 0.92 | 21.5 | 0.765 |
| SD-JEPA, no distance | 0.512 | 1.013 | 0.614 | 0.606 | 0.730 | 0.015 | 0.474 | 4.81 | 0.92 | 21.4 | 0.761 |
| Supervised control | 0.412 | 0.804 | 0.696 | 0.681 | 0.794 | 0.008 | 0.571 | 3.69 | 0.92 | 18.6 | 0.691 |
| SD-JEPA | 0.414 | 0.809 | 0.694 | 0.683 | 0.795 | 0.005 | 0.561 | 3.72 | 0.92 | 18.7 | 0.695 |

3220 queries in 878 projects; depth to rock scored on 1824 queries with a known capped value; SPT on 22295 exact tests.

H1 (SD-JEPA vs gc): skill 0.0763, 97.5% CI [0.0648, 0.0877], supported=True
H2 (SD-JEPA vs supervised control): skill -0.0056, 97.5% CI [-0.0101, -0.0013], supported=False

## Test, one-sided queries (exploratory)
| Method | Brier ↓ | Log ↓ | Acc ↑ | F1 (9) ↑ | F1 (groups) ↑ | ECE ↓ | Contact F1 ↑ | Rock MAE (m) ↓ | Rock 90% cover | Rock width (m) | SPT RMSE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Depth prior | 0.755 | 1.645 | 0.360 | 0.199 | 0.353 | 0.022 | 0.451 | 7.59 | 0.87 | 23.8 | 0.765 |
| Nearest neighbour | 0.557 | 1.230 | 0.632 | 0.575 | 0.674 | 0.053 | 0.552 | 3.80 | 0.90 | 16.4 | 0.724 |
| IDW indicators | 0.501 | 1.066 | 0.639 | 0.588 | 0.698 | 0.011 | 0.534 | 3.53 | 0.88 | 14.1 | 0.646 |
| Indicator kriging | 0.501 | 1.067 | 0.638 | 0.582 | 0.685 | 0.025 | 0.531 | 3.53 | 0.90 | 14.7 | 0.646 |
| Layer correlation (GC) | 0.494 | 1.045 | 0.644 | 0.592 | 0.705 | 0.025 | 0.537 | 3.71 | 0.90 | 15.3 | 0.646 |
| Supervised, no distance | 0.536 | 1.069 | 0.591 | 0.531 | 0.651 | 0.011 | 0.464 | 5.37 | 0.90 | 21.5 | 0.864 |
| SD-JEPA, no distance | 0.535 | 1.071 | 0.593 | 0.544 | 0.671 | 0.012 | 0.461 | 5.42 | 0.89 | 21.3 | 0.859 |
| Supervised control | 0.462 | 0.919 | 0.656 | 0.615 | 0.729 | 0.012 | 0.536 | 4.49 | 0.88 | 18.5 | 0.820 |
| SD-JEPA | 0.462 | 0.921 | 0.657 | 0.611 | 0.722 | 0.014 | 0.534 | 4.48 | 0.88 | 18.6 | 0.812 |

2514 queries in 960 projects; depth to rock scored on 1346 queries with a known capped value; SPT on 16613 exact tests.

### Test: 2x2 ablation (Brier, r = 0)
| Objective | Brk: distance | Brk: no distance | 1-s: distance | 1-s: no distance |
|---|---|---|---|---|
| JEPA + supervised | 0.414 | 0.512 | 0.462 | 0.535 |
| Supervised only | 0.412 | 0.514 | 0.462 | 0.536 |

### Test: Brier by thinning radius (bracketed)
| Method | r=0 m | r=50 m | r=100 m | r=200 m |
|---|---|---|---|---|
| Depth prior | 0.759 | 0.759 | 0.759 | 0.759 |
| Nearest neighbour | 0.537 | 0.631 | 0.697 | 0.745 |
| IDW indicators | 0.461 | 0.576 | 0.650 | 0.705 |
| Indicator kriging | 0.456 | 0.569 | 0.644 | 0.702 |
| Layer correlation (GC) | 0.448 | 0.568 | 0.645 | 0.703 |
| Supervised, no distance | 0.514 | 0.580 | 0.630 | 0.673 |
| SD-JEPA, no distance | 0.512 | 0.578 | 0.629 | 0.673 |
| Supervised control | 0.412 | 0.524 | 0.598 | 0.645 |
| SD-JEPA | 0.414 | 0.525 | 0.597 | 0.646 |
Queries per radius: 3220, 3220, 3220, 3220

### Test: Brier by realised nearest-context distance (r = 0, all queries)
| Method | 0-25 m | 25-50 m | 50-100 m | 100-200 m | >200 m |
|---|---|---|---|---|---|
| Depth prior | 0.761 | 0.753 | 0.750 | 0.736 | 0.736 |
| Nearest neighbour | 0.534 | 0.550 | 0.567 | 0.604 | 0.648 |
| IDW indicators | 0.455 | 0.479 | 0.510 | 0.566 | 0.619 |
| Indicator kriging | 0.452 | 0.475 | 0.505 | 0.556 | 0.611 |
| Layer correlation (GC) | 0.447 | 0.471 | 0.498 | 0.556 | 0.614 |
| Supervised, no distance | 0.509 | 0.506 | 0.521 | 0.565 | 0.591 |
| SD-JEPA, no distance | 0.507 | 0.506 | 0.520 | 0.563 | 0.591 |
| Supervised control | 0.416 | 0.437 | 0.469 | 0.527 | 0.557 |
| SD-JEPA | 0.419 | 0.438 | 0.472 | 0.528 | 0.557 |
| Queries (projects) | 1856 (568) | 2189 (635) | 848 (358) | 395 (193) | 402 (152) |

### Test: Brier by distance from the query to the nearest development site (bracketed, r = 0)
| Method | $\le$50 m | 50--200 m | 200--1000 m | >1000 m |
|---|---|---|---|---|
| Depth prior | 0.758 | 0.763 | 0.748 | 0.777 |
| Nearest neighbour | 0.589 | 0.531 | 0.527 | 0.544 |
| IDW indicators | 0.484 | 0.458 | 0.460 | 0.463 |
| Indicator kriging | 0.478 | 0.450 | 0.454 | 0.458 |
| Layer correlation (GC) | 0.478 | 0.443 | 0.444 | 0.457 |
| Supervised, no distance | 0.494 | 0.504 | 0.538 | 0.465 |
| SD-JEPA, no distance | 0.493 | 0.503 | 0.537 | 0.456 |
| Supervised control | 0.451 | 0.403 | 0.405 | 0.424 |
| SD-JEPA | 0.449 | 0.408 | 0.407 | 0.427 |
| Queries (projects) | 702 (279) | 1320 (466) | 937 (334) | 261 (117) |

### Test seeds (bracketed Brier, r = 0)
| Variant | Test seed 0 | Test seed 1 | Test seed 2 | Test ensemble |
|---|---|---|---|---|
| SD-JEPA | 0.4155 | 0.4161 | 0.4169 | 0.4140 |
| Supervised control | 0.4156 | 0.4150 | 0.4133 | 0.4117 |
| SD-JEPA, no distance | 0.5128 | 0.5137 | 0.5127 | 0.5118 |
| Supervised, no distance | 0.5162 | 0.5149 | 0.5158 | 0.5140 |

### Test: exploratory paired comparisons (95% unadjusted)
| Radius | A | B | Support | Skill of A | 95% CI | Projects A better/worse | Projects |
|---|---|---|---|---|---|---|---|
| 0 m | SD-JEPA | Layer correlation (GC) | bracketed | +0.0763 | [+0.0663, +0.0862] | 686/191 | 877 |
| 0 m | SD-JEPA | Layer correlation (GC) | one-sided | +0.0644 | [+0.0556, +0.0729] | 716/244 | 960 |
| 0 m | SD-JEPA | SD-JEPA, no distance | bracketed | +0.1910 | [+0.1706, +0.2121] | 714/163 | 877 |
| 0 m | SD-JEPA | SD-JEPA, no distance | one-sided | +0.1363 | [+0.1198, +0.1522] | 684/276 | 960 |
| 0 m | SD-JEPA | Supervised control | bracketed | -0.0056 | [-0.0094, -0.0018] | 392/485 | 877 |
| 0 m | SD-JEPA | Supervised control | one-sided | -0.0005 | [-0.0038, +0.0028] | 470/490 | 960 |
| 0 m | Supervised control | Layer correlation (GC) | bracketed | +0.0815 | [+0.0716, +0.0911] | 695/182 | 877 |
| 0 m | Supervised control | Layer correlation (GC) | one-sided | +0.0648 | [+0.0562, +0.0734] | 705/255 | 960 |
| 0 m | Supervised control | Supervised, no distance | bracketed | +0.1989 | [+0.1782, +0.2196] | 710/167 | 877 |
| 0 m | Supervised control | Supervised, no distance | one-sided | +0.1381 | [+0.1217, +0.1539] | 696/264 | 960 |
| 50 m | SD-JEPA | Layer correlation (GC) | bracketed | +0.0758 | [+0.0678, +0.0838] | 704/173 | 877 |
| 50 m | SD-JEPA | Layer correlation (GC) | one-sided | +0.0633 | [+0.0553, +0.0712] | 703/257 | 960 |
| 50 m | SD-JEPA | SD-JEPA, no distance | bracketed | +0.0918 | [+0.0788, +0.1056] | 639/238 | 877 |
| 50 m | SD-JEPA | SD-JEPA, no distance | one-sided | +0.0747 | [+0.0624, +0.0872] | 635/325 | 960 |
| 50 m | SD-JEPA | Supervised control | bracketed | -0.0014 | [-0.0045, +0.0016] | 409/468 | 877 |
| 50 m | SD-JEPA | Supervised control | one-sided | +0.0002 | [-0.0025, +0.0029] | 489/471 | 960 |
| 50 m | Supervised control | Layer correlation (GC) | bracketed | +0.0771 | [+0.0692, +0.0852] | 692/185 | 877 |
| 50 m | Supervised control | Layer correlation (GC) | one-sided | +0.0632 | [+0.0549, +0.0711] | 687/273 | 960 |
| 50 m | Supervised control | Supervised, no distance | bracketed | +0.0953 | [+0.0819, +0.1097] | 620/257 | 877 |
| 50 m | Supervised control | Supervised, no distance | one-sided | +0.0746 | [+0.0624, +0.0872] | 645/315 | 960 |
| 100 m | SD-JEPA | Layer correlation (GC) | bracketed | +0.0739 | [+0.0662, +0.0817] | 680/197 | 877 |
| 100 m | SD-JEPA | Layer correlation (GC) | one-sided | +0.0718 | [+0.0649, +0.0792] | 709/251 | 960 |
| 100 m | SD-JEPA | SD-JEPA, no distance | bracketed | +0.0503 | [+0.0415, +0.0600] | 581/296 | 877 |
| 100 m | SD-JEPA | SD-JEPA, no distance | one-sided | +0.0444 | [+0.0359, +0.0529] | 600/360 | 960 |
| 100 m | SD-JEPA | Supervised control | bracketed | +0.0009 | [-0.0019, +0.0037] | 435/442 | 877 |
| 100 m | SD-JEPA | Supervised control | one-sided | -0.0001 | [-0.0024, +0.0022] | 477/483 | 960 |
| 100 m | Supervised control | Layer correlation (GC) | bracketed | +0.0730 | [+0.0654, +0.0809] | 673/204 | 877 |
| 100 m | Supervised control | Layer correlation (GC) | one-sided | +0.0720 | [+0.0650, +0.0796] | 699/261 | 960 |
| 100 m | Supervised control | Supervised, no distance | bracketed | +0.0501 | [+0.0409, +0.0605] | 567/310 | 877 |
| 100 m | Supervised control | Supervised, no distance | one-sided | +0.0442 | [+0.0352, +0.0531] | 591/369 | 960 |
| 200 m | SD-JEPA | Layer correlation (GC) | bracketed | +0.0811 | [+0.0732, +0.0889] | 677/200 | 877 |
| 200 m | SD-JEPA | Layer correlation (GC) | one-sided | +0.0828 | [+0.0758, +0.0900] | 735/225 | 960 |
| 200 m | SD-JEPA | SD-JEPA, no distance | bracketed | +0.0405 | [+0.0337, +0.0476] | 578/299 | 877 |
| 200 m | SD-JEPA | SD-JEPA, no distance | one-sided | +0.0351 | [+0.0285, +0.0417] | 592/368 | 960 |
| 200 m | SD-JEPA | Supervised control | bracketed | -0.0011 | [-0.0035, +0.0015] | 425/452 | 877 |
| 200 m | SD-JEPA | Supervised control | one-sided | -0.0013 | [-0.0035, +0.0010] | 496/464 | 960 |
| 200 m | Supervised control | Layer correlation (GC) | bracketed | +0.0821 | [+0.0739, +0.0901] | 674/203 | 877 |
| 200 m | Supervised control | Layer correlation (GC) | one-sided | +0.0840 | [+0.0767, +0.0913] | 729/231 | 960 |
| 200 m | Supervised control | Supervised, no distance | bracketed | +0.0419 | [+0.0351, +0.0493] | 559/318 | 877 |
| 200 m | Supervised control | Supervised, no distance | one-sided | +0.0354 | [+0.0290, +0.0420] | 586/374 | 960 |

Seed sensitivity: {"H1": {"hi": 0.08260816467973497, "level": 0.975, "lo": 0.060008033254527346, "reps": 2000, "seeds_a": 3, "seeds_b": 1}, "H2": {"hi": 0.0020446744471490108, "level": 0.975, "lo": -0.011025241233910361, "reps": 2000, "seeds_a": 3, "seeds_b": 3}}

