# Texture-loss ablation (classic, x4)

n=1143 frames / 17 videos. Checkpoint runs/edsr_tex_x4_classic/last.pt at step 15000.

| metric | Bicubic | EDSR (L1) | ESRGAN | EDSR + texture loss | p vs EDSR (L1) |
|---|---|---|---|---|---|
| PSNR (dB) | 50.261 | 53.169 | 50.962 | 51.613 [49.775, 53.553] | 1.2e-04 |
| LPIPS | 0.094 | 0.033 | 0.015 | 0.026 [0.019, 0.033] | 1.2e-04 |
| M0 RMSE (K) | 0.591 | 0.416 | 0.521 | 0.479 [0.392, 0.564] | 1.2e-04 |
| M4 texture ratio | 0.434 | 0.424 | 1.114 | 1.408 [1.310, 1.537] | 1.2e-04 |
| M6 delta Hurst | 0.766 | 0.745 | -0.044 | -0.141 [-0.183, -0.110] | 1.2e-04 |
| M6 box dimension | 1.759 | 1.780 | 2.569 | 2.666 [2.596, 2.731] | 1.2e-04 |
| M7 texture amplitude | 0.323 | 0.279 | 1.142 | 1.685 [1.494, 1.926] | 1.2e-04 |
| M7 texture correspondence | 0.143 | 0.173 | 0.039 | 0.032 [0.027, 0.037] | 1.2e-04 |
