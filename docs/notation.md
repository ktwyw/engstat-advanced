# Glossary, Notation, and Conventions

This appendix opens with a plain-English glossary explaining the core ideas introduced across Volume II (`Chapters 01–16`), followed by a standardized reference table of symbols and units.

---

## Plain-English Glossary of Core Terms

- **Autocorrelation & Innovation Residual $e_t = x_t - \hat x_{t\mid t-1}$:** When a continuous tank or furnace is sampled faster than its residence time, consecutive readings stay close together under positive autocorrelation $\phi_1 > 0$. An *innovation residual* subtracts what we already expected from the previous reading so only the fresh, independent surprise $e_t$ is plotted on a control chart.
- **Hotelling's $T^2$ vs. Squared Prediction Error $Q$ (SPE):** In PCA multivariate monitoring, $T^2$ measures how far an operating point moves *within* the normal physical correlation plane (for example, running the extruder hotter and faster than usual), whereas $Q$ measures how far a point breaks *out* of the normal physical plane (for example, die-screen clogging or a broken thermocouple).
- **Interval Censoring vs. Competing Risks:** An observation is *interval-censored* when periodic inspections only tell us failure occurred somewhere between $t_{k-1}$ and $t_k$. *Competing risks* occur when a part can fail from two or more distinct mechanisms (such as thermal sintering vs. weld creep); treating other failure causes as ordinary right-censoring overstates single-cause failure probability, whereas Cumulative Incidence Functions (CIF) add up properly to total unreliability.
- **Accelerated Failure Time (AFT) & Activation Energy $E_a$:** An AFT model assumes elevated temperature or voltage speeds up the internal chemical/mechanical clock by an acceleration factor $\mathrm{AF}$ without changing the underlying Weibull or lognormal shape. In thermal aging, the Arrhenius slope sets activation energy $E_a$ measured in $\mathrm{eV}$ or $\mathrm{kJ/mol}$, governing how steeply lifetime grows when cooled back to service temperature.
- **Remaining Useful Life (RUL):** For a specific battery cell, catalyst bed, or seal currently degraded to level $y_t < D_{\mathrm{crit}}$ at age $t$, RUL is the conditional random time $\tau = T - t$ remaining until its degradation path crosses $D_{\mathrm{crit}}$.
- **Repairable System NHPP vs. Renewal Process:** Replacing a failed light bulb starts as-good-as-new (a renewal process). Repairing one leaky gasket on a 20 000-hour diesel engine leaves the rest of the engine 20 000 hours old — known as *minimal repair* and modeled by a Non-Homogeneous Poisson Process with time-varying failure intensity $\lambda(t)$.
- **Return Period $T$ & Return Level $z_T$:** The $100$ year return level $z_{100}$ is the threshold exceeded in any single year with probability $1 / 100 = 0.01$. Because years are independent, there is a $1 - 0.99^{100} \approx 63.4$ % chance that a $100$ year event occurs at least once during a $100$ year facility lifetime.
- **Hasofer–Lind Reliability Index $\beta_{\mathrm{HL}}$ (FORM):** After mapping correlated non-normal physical loads and strengths into standard normal coordinates $\mathbf{U} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, $\beta_{\mathrm{HL}}$ is the shortest Euclidean distance from the nominal origin $\mathbf{0}$ to the failure boundary $G(\mathbf{u}) = 0$, giving first-order failure probability $P_f \approx \Phi(-\beta_{\mathrm{HL}})$.
- **False Discovery Rate (FDR) vs. Conformal Prediction:** When screening hundreds of candidate features, FDR bounds the expected *fraction of flagged hits that are false alarms*. Conformal prediction uses held-out or leave-one-out residuals to build prediction intervals guaranteed to cover at least $1 - \alpha$ of new observations without assuming Gaussian errors.
- **Credible Interval, Partial Pooling & Model Discrepancy:** A Bayesian 95 % *credible interval* directly bounds where an unknown parameter sits given prior physics and observed data. *Hierarchical partial pooling* pulls noisy small-batch averages gently toward the multi-batch consensus mean. *Model discrepancy* $\delta(x)$ accounts for systematic approximations in an idealized physical law (such as fitting a straight power law across a curved Carreau–Yasuda transition) so parameter uncertainties do not become falsely narrow.
- **Sequential Probability Ratio Test (SPRT):** Instead of fixing sample size $n$ in advance, Wald's SPRT updates the log-likelihood ratio $\ln[L(\theta_1)/L(\theta_0)]$ after each test item and stops immediately once it crosses an upper reject wall $A$ or lower accept wall $B$.

---

## 1. Autocorrelated & Multivariate Process Monitoring (`autocorr`, `mspc`, `changepoint`)

| Symbol | Plain-English Meaning | Formula / Convention | Units |
|---|---|---|---|
| $\rho_k, \hat r_k$ | True and sample lag $k$ autocorrelation | $\hat r_k = \sum_{t=k+1}^n (x_t - \bar x)(x_{t-k} - \bar x) / \sum_{t=1}^n (x_t - \bar x)^2$ | dimensionless |
| $\phi_1, \dots, \phi_p$ | Order $p$ autoregressive $\mathrm{AR}(p)$ memory weights | $x_t - \mu = \sum_{j=1}^p \phi_j (x_{t-j} - \mu) + e_t$ | dimensionless |
| $n_{\mathrm{eff}}$ | Effective independent sample size of correlated stream | $n(1 - \phi_1)/(1 + \phi_1)$ for $\mathrm{AR}(1)$ | effective samples |
| $T_i^2$ | Hotelling squared Mahalanobis distance | $(\mathbf{x}\mathstrut_i - \bar{\mathbf{x}})^{\mathsf{T}}\mathbf{S}^{-1}(\mathbf{x}\mathstrut_i - \bar{\mathbf{x}})$ | dimensionless |
| $\mathbf{P}, \mathbf{t}\mathstrut_i, \mathbf{e}\mathstrut_i$ | PCA loading matrix of shape $p \times a$, latent scores, and residual vector | $\mathbf{z}\mathstrut_i = \mathbf{P}\mathbf{t}\mathstrut_i + \mathbf{e}\mathstrut_i$ on standardized $\mathbf{z}\mathstrut_i$ | standardized |
| $T_a^2, Q_i$ | In-model PCA Hotelling statistic and Squared Prediction Error (SPE) | $T_a^2 = \sum_{j=1}^a t_{ij}^2 / \lambda_j$, $Q_i = \lVert \mathbf{e}\mathstrut_i \rVert^2$ | dimensionless |
| $\beta_{\mathrm{pen}}, r_t$ | PELT change-point complexity penalty and BOCPD run length | BIC penalty $\propto \ln N$; $r_t \in \{0, 1, \dots, t\}$ | log-lik; samples |

---

## 2. Accelerated Life, Degradation & Repairable Systems (`censored`, `alt`, `degradation`, `repairable`)

| Symbol | Plain-English Meaning | Formula / Convention | Units |
|---|---|---|---|
| $[L_i, R_i]$ | Censoring bracket for unit $i$ | Exact $L_i = R_i$, right $R_i = \infty$, left $L_i = 0$ | time / cycles |
| $\mathrm{CIF}\mathstrut_k(t)$ | Cumulative Incidence Function of failure cause $k$ | $\sum_{t_j \le t} \hat S(t_j^-) (d_{jk} / n_j)$, with $\hat S(t) + \sum_k \mathrm{CIF}\mathstrut_k(t) = 1$ | probability |
| $E_a, k_B$ | Arrhenius thermal activation energy and Boltzmann constant | $k_B = 8.617333 \times 10^{-5}$ $\mathrm{eV/K}$; $\mu(T) = \gamma_0 + E_a / (k_B T)$ | $\mathrm{eV}$ or $\mathrm{kJ/mol}$ |
| $\mathrm{AF}(T_{\mathrm{stress}}, T_{\mathrm{use}})$ | Thermal or voltage acceleration factor | $\exp\bigl[\frac{E_a}{k_B}(T_{\mathrm{use}}^{-1} - T_{\mathrm{stress}}^{-1})\bigr]$ | dimensionless |
| $\eta, \sigma_B; \alpha, \beta$ | Wiener drift/diffusion; Gamma shape-rate/scale parameters | Wiener FPT $\sim \mathrm{IG}(D/\eta, D^2/\sigma_B^2)$; Gamma $\mathbb{E}[Y(t)] = \alpha\beta t$ | deg/time |
| $\Lambda(t), \lambda(t)$ | Repairable-system cumulative mean failures and failure intensity | Crow–AMSAA: $\Lambda(t) = (t/\eta)^{\beta}$, $\lambda(t) = (\beta/\eta)(t/\eta)^{\beta - 1}$ | events; $\text{time}^{-1}$ |
| $\widehat{\mathrm{MCF}}(t)$ | Nelson nonparametric Mean Cumulative Function | Step sum of events divided by systems still under observation | events / system |

---

## 3. Extreme Values, Structural Reliability & Selective Inference (`extremes`, `structural`, `selective`)

| Symbol | Plain-English Meaning | Formula / Convention | Units |
|---|---|---|---|
| $\mu, \sigma, \xi$ | GEV location, scale, and tail-shape parameter | $\xi > 0$ Fréchet heavy tail, $\xi = 0$ Gumbel, $\xi < 0$ bounded upper tail | physical; dimless |
| $u, \sigma_u, \zeta_u$ | Peaks-Over-Threshold cutoff, GPD scale, and exceedance rate | $Y = X - u \mid X > u \sim \mathrm{GPD}(\sigma_u, \xi)$ | unit of $X$ |
| $z_T$ | $T$ year (or $T$ block) return level | Quantile at non-exceedance $1 - 1/T$ | unit of $X$ |
| $g(\mathbf{X}), G(\mathbf{U})$ | Physical and standard-normal structural limit-state functions | Failure occurs when $g(\mathbf{X}) \le 0$ | physical |
| $\mathbf{u}^{\ast}, \beta_{\mathrm{HL}}, \boldsymbol{\alpha}$ | FORM design point, Hasofer–Lind safety index, and sensitivity cosines | $\beta_{\mathrm{HL}} = \lVert \mathbf{u}^{\ast} \rVert$, $P_{f,\mathrm{FORM}} = \Phi(-\beta_{\mathrm{HL}})$, $\sum \alpha_j^2 = 1$ | dimensionless |
| $\kappa_j$ | Principal curvatures of limit-state surface at $\mathbf{u}^{\ast}$ | Breitung SORM: $P_f \approx \Phi(-\beta_{\mathrm{HL}})\prod_{j=1}^{d-1}(1 + \beta_{\mathrm{HL}}\kappa_j)^{-1/2}$ | dimensionless |
| $q_i, \hat C_{1-\alpha}(x)$ | Benjamini–Hochberg adjusted FDR $q$ value and conformal prediction interval | Finite-sample conformal quantile index $\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha)\rceil$ | dimless; $y$ unit |

---

## 4. Bayesian Calibration, Hierarchical Pooling & Sequential Tests (`bayes`, `mcmc`, `hierarchical`, `sequential`)

| Symbol | Plain-English Meaning | Formula / Convention | Units |
|---|---|---|---|
| $p(\boldsymbol{\theta}), p(\mathbf{y}\mid\boldsymbol{\theta}), p(\boldsymbol{\theta}\mid\mathbf{y})$ | Prior density, likelihood, and posterior density | $p(\boldsymbol{\theta}\mid\mathbf{y}) \propto p(\mathbf{y}\mid\boldsymbol{\theta})p(\boldsymbol{\theta})$ | $(\text{parameter})^{-d}$ |
| $\hat R, \mathrm{ESS}$ | Split-chain Gelman–Rubin–Vehtari convergence score and effective draws | Target $\hat R < 1.05$ and $\mathrm{ESS} > 200$ across chains | dimless; draws |
| $\tau, \sigma, B_j$ | Between-lot SD, within-lot SD, and empirical-Bayes shrinkage weight | $B_j = (\sigma^2/n_j)/(\tau^2 + \sigma^2/n_j)$; small lots shrink more | unit of $y$; dimless |
| $\delta(x)$ | Structural model discrepancy function (Kennedy–O'Hagan) | $y_i = f_{\mathrm{phys}}(x_i; \boldsymbol{\theta}) + \delta(x_i) + \varepsilon_i$, $\delta \sim \mathcal{GP}(0, k_{\mathrm{SE}})$ | unit of $y$ |
| $\Lambda_m, B, A$ | Cumulative log-likelihood ratio and Wald SPRT stopping boundaries | $B = \ln[\beta/(1-\alpha)] < \Lambda_m < \ln[(1-\beta)/\alpha] = A$ | log-likelihood |
| $\mathrm{ASN}(\theta)$ | Average Sample Number required before SPRT stops at parameter $\theta$ | Typically $40\text{–}60$ % smaller than fixed $n$ test size at $\theta_0, \theta_1$ | specimens |
