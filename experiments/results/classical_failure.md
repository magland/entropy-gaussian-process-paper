## Classical formula, approximation and estimate at delta = sigma/4

| process | band with S < v | classical | approximation | estimate |
| :--- | ---: | ---: | ---: | ---: |
| lowpass, cutoff 0.45 fs | 0.04 | 3.781 | 3.849 | 3.850 +/- 0.002 |
| AR(1), rho = 0.95 | 0.00 | 2.369 | 2.437 | 2.439 +/- 0.002 |
| moving average, w = 8 | 0.08 | 2.547 | 2.731 | 2.733 +/- 0.003 |
| lowpass, cutoff 0.36 fs | 0.21 | 2.166 | 3.279 | 3.280 +/- 0.003 |
| Gaussian, tau = 1.3 | 0.36 | 1.174 | 2.393 | 2.393 +/- 0.003 |
| lowpass, cutoff 0.25 fs | 0.43 | 0.088 | 2.541 | 2.536 +/- 0.004 |
| lowpass, cutoff 0.12 fs | 0.68 | -3.073 | 1.594 | 1.571 +/- 0.003 |

## Lowpass stopband relative to the quantization noise power v

| cutoff | delta/sigma | median S/v beyond cutoff + 0.06 | band with S < v | band with S < 1e-3 v |
| ---: | ---: | ---: | ---: | ---: |
| 0.12 | 0.25 | 6.0e-05 | 0.68 | 0.60 |
| 0.12 | 1 | 3.7e-06 | 0.71 | 0.66 |
| 0.25 | 0.25 | 4.1e-04 | 0.43 | 0.38 |
| 0.25 | 1 | 2.5e-05 | 0.46 | 0.40 |
