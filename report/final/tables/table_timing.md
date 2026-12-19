Clean timing run (one process, one GPU, warm-up + CUDA sync, in-distribution, 6 volumes). ESPIRiT prep (about 12 s/volume) is excluded. The PSNR here is from the timing re-run (zero-shot was re-fitted: 32.03/30.53 dB vs 32.00/30.72 dB in the main matrix).

| R | Method | PSNR (dB) | Recon time / volume (s) |
|---|---|---|---|
| 4 | zero-filled | 27.33 | 0.01 |
| 4 | CS | 30.24 | 1.06 |
| 4 | SSDU | 31.29 | 0.18 |
| 4 | supervised | 34.23 | 0.19 |
| 4 | zero-shot | 32.03 | 71.91 |
| 8 | zero-filled | 24.44 | 0.01 |
| 8 | CS | 28.41 | 1.06 |
| 8 | SSDU | 29.25 | 0.18 |
| 8 | supervised | 30.82 | 0.19 |
| 8 | zero-shot | 30.53 | 69.49 |
