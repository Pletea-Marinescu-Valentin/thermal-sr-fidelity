# Model comparison (classic degradation, x4)

Test split, cluster-bootstrap 95% CI over videos. n_frames=1143, videos=17.

| metric | bicubic | EDSR-lite (L1) | RRDB (L1) | SwinIR-lite (L1) | ESRGAN (adversarial) |
|---|---|---|---|---|---|
| PSNR (dB) | 50.261 | 53.169 | 53.169 | 53.178 | 50.962 |
| SSIM | 0.991 | 0.995 | 0.995 | 0.995 | 0.992 |
| LPIPS | 0.094 | 0.033 | 0.034 | 0.034 | 0.015 |
| M0 RMSE (K) | 0.591 | 0.416 | 0.416 | 0.415 | 0.521 |
| M0 max err (K) | 25.093 | 18.702 | 18.603 | 18.801 | 19.075 |
| M1 IoU@10K | 0.784 | 0.854 | 0.853 | 0.849 | 0.822 |
| M1 peak err (K) | 16.571 | 12.173 | 12.063 | 12.469 | 11.614 |
| M2 halluc/frame | 0.000 | 0.001 | 0.001 | 0.000 | 0.002 |
| M2 miss rate | 0.244 | 0.137 | 0.143 | 0.146 | 0.163 |
| M3 ordering rho | 0.715 | 0.875 | 0.873 | 0.874 | 0.846 |
| M3 top-1 kept | 0.765 | 0.905 | 0.905 | 0.900 | 0.873 |
| M4 texture ratio | 0.434 | 0.424 | 0.423 | 0.425 | 1.114 |
| M5 gradient ratio | 0.584 | 0.780 | 0.773 | 0.778 | 0.835 |
| M6 delta Hurst | 0.766 | 0.745 | 0.748 | 0.741 | -0.044 |
| M6 box dim | 1.759 | 1.780 | 1.777 | 1.783 | 2.569 |
| M7 texture corr | 0.143 | 0.173 | 0.173 | 0.173 | 0.039 |
| M7 texture amp | 0.323 | 0.279 | 0.278 | 0.280 | 1.142 |
