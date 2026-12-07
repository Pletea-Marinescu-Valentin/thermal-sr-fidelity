# Model comparison (realistic degradation, x4)

Test split, cluster-bootstrap 95% CI over videos. n_frames=1143, videos=17.

| metric | bicubic | EDSR-lite (L1) | RRDB (L1) | SwinIR-lite (L1) | ESRGAN (adversarial) |
|---|---|---|---|---|---|
| PSNR (dB) | 49.882 | 52.677 | 52.659 | 52.671 | 50.909 |
| SSIM | 0.991 | 0.995 | 0.995 | 0.995 | 0.992 |
| LPIPS | 0.102 | 0.045 | 0.045 | 0.046 | 0.021 |
| M0 RMSE (K) | 0.617 | 0.438 | 0.439 | 0.438 | 0.520 |
| M0 max err (K) | 25.875 | 20.037 | 19.977 | 20.046 | 19.977 |
| M1 IoU@10K | 0.773 | 0.839 | 0.839 | 0.835 | 0.815 |
| M1 peak err (K) | 17.769 | 14.051 | 14.130 | 14.233 | 13.162 |
| M2 halluc/frame | 0.000 | 0.001 | 0.000 | 0.000 | 0.001 |
| M2 miss rate | 0.274 | 0.178 | 0.179 | 0.184 | 0.202 |
| M3 ordering rho | 0.692 | 0.833 | 0.830 | 0.827 | 0.811 |
| M3 top-1 kept | 0.740 | 0.848 | 0.849 | 0.843 | 0.837 |
| M4 texture ratio | 0.486 | 0.492 | 0.492 | 0.494 | 1.164 |
| M5 gradient ratio | 0.555 | 0.716 | 0.711 | 0.713 | 0.766 |
| M6 delta Hurst | 0.661 | 0.626 | 0.627 | 0.624 | -0.048 |
| M6 box dim | 1.864 | 1.899 | 1.897 | 1.901 | 2.573 |
| M7 texture corr | 0.112 | 0.130 | 0.130 | 0.130 | 0.035 |
| M7 texture amp | 0.356 | 0.332 | 0.331 | 0.333 | 1.175 |
