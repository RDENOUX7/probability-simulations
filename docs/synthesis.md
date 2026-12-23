# Synthèse : formules exactes contre Monte Carlo

Graine 0. Généré par `scripts/convergence.py`.

| Simulation | Formule | Exact | Estimation | IC à 95 % | z | Dans l'IC | N |
|---|---|---|---|---|---|---|---|
| Monty Hall, rester | $`1/3`$ | 0.3333 | 0.3338 | ± 0.0021 | +0.48 | oui | 200 000 |
| Monty Hall, changer | $`2/3`$ | 0.6667 | 0.6662 | ± 0.0021 | -0.48 | oui | 200 000 |
| Monty Hall ignorant, changer | $`1/2`$ | 0.5000 | 0.4989 | ± 0.0027 | -0.78 | oui | 133 255 |
| Anniversaires, n = 23 | $`1 - \prod_{k<n} (365-k)/365`$ | 0.5073 | 0.5087 | ± 0.0022 | +1.25 | oui | 200 000 |
| Secrétaire, n = 100, r = 37 | $`\frac{r}{n} \sum_{i>r} \frac{1}{i-1}`$ | 0.3710 | 0.3702 | ± 0.0021 | -0.74 | oui | 200 000 |
| Coupons, n = 50 | $`n H_n`$ | 224.9603 | 224.8537 | ± 0.2708 | -0.77 | oui | 200 000 |
| Buffon, π (l = d) | $`2l / (d\,P)`$ | 3.1416 | 3.1388 | ± 0.0046 | -1.18 | oui | 1 000 000 |
