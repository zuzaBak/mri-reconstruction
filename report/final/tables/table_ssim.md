SSIM, mean over 6 test volumes (supervised is trained with an SSIM loss, so its SSIM is inflated).

| Condition | R | zero-filled | CS | SSDU | zero-shot | supervised | SSDU-mm4 |
|---|---|---|---|---|---|---|---|
| In-dist | 4 | 0.495 | 0.605 | 0.612 | 0.678 | 0.887 | 0.592 |
| In-dist | 8 | 0.414 | 0.567 | 0.536 | 0.734 | 0.845 | 0.584 |
| AXFLAIR | 4 | 0.446 | 0.505 | 0.528 | 0.580 | 0.760 | 0.515 |
| AXFLAIR | 8 | 0.375 | 0.487 | 0.455 | 0.544 | 0.716 | 0.481 |
| Random mask | 4 | 0.497 | 0.598 | 0.610 | 0.693 | 0.881 | 0.589 |
| Random mask | 8 | 0.418 | 0.562 | 0.532 | 0.706 | 0.837 | 0.582 |
| Gaussian mask | 4 | 0.521 | 0.605 | 0.618 | 0.716 | 0.901 | 0.596 |
| Gaussian mask | 8 | 0.427 | 0.571 | 0.555 | 0.689 | 0.862 | 0.600 |
