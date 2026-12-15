# xBD run v1: validation (300 hold images) every 4 epochs

| epoch | score | building F1 | damage F1 | no / minor / major / destroyed |
|---|---|---|---|---|
| 3 | 0.483 | 0.790 | 0.351 | 0.581 / 0.170 / 0.429 / 0.685 |
| 7 | 0.689 | 0.829 | 0.629 | 0.839 / 0.451 / 0.642 / 0.719 |
| 11 | 0.702 | 0.830 | 0.648 | 0.840 / 0.462 / 0.699 / 0.720 |
| 15 | 0.707 | 0.842 | 0.649 | 0.862 / 0.481 / 0.662 / 0.709 |
| 19 | 0.714 | 0.846 | 0.657 | 0.836 / 0.474 / 0.698 / 0.741 |
| 23 | 0.719 | 0.848 | 0.663 | 0.839 / 0.470 / 0.721 / 0.753 |
| 27 | 0.749 | 0.852 | 0.705 | 0.867 / 0.533 / 0.756 / 0.756 |
| 31 | 0.743 | 0.851 | 0.696 | 0.852 / 0.521 / 0.742 / 0.766 |
| 35 | 0.749 | 0.852 | 0.705 | 0.862 / 0.535 / 0.750 / 0.761 |
| 39 (best) | 0.756 | 0.853 | 0.714 | 0.870 / 0.552 / 0.753 / 0.763 |

Run 1 was killed (out of memory) in epoch 26; resumed from epoch 26 with the xbd-ckpt dataset.

Memory leak NOT fixed: after the resume, main-process RAM still grew about 1 GB per epoch (4.8 GB at epoch 26 to 17.4 GB at epoch 39). It only finished because 14 epochs were left. Before any v2 run longer than about 20 epochs, find the leak (main process, not the loader workers).
