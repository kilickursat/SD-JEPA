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

2663 queries in 665 projects.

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

1305 queries in 345 projects.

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

