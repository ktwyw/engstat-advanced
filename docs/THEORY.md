# Mathematical Formulations and Numerical Algorithms

This appendix records the exact mathematical equations and numerically stable algorithms implemented in `src/engstat_adv/`.

---

## 1. Autocorrelated & Multivariate Process Monitoring (`autocorr`, `mspc`, `changepoint`)

### 1.1 Autocorrelation, Effective Sample Size, and $\mathrm{AR}(p)$ Innovations

For a weakly stationary process $X_t$ with lag $k$ autocorrelation $\rho_k$, the variance of the sample mean $\bar X_n$ satisfies $\mathrm{Var}(\bar X_n) = \frac{\sigma_X^2}{n}\bigl[1 + 2\sum_{k=1}^{n-1}(1 - k/n)\rho_k\bigr]$. For a first-order autoregressive stream $X_t - \mu = \phi_1(X_{t-1} - \mu) + e_t$ with white innovations $e_t \sim \mathcal{N}(0, \sigma_e^2)$ and marginal variance $\sigma_X^2 = \sigma_e^2 / (1 - \phi_1^2)$, consecutive span-2 moving ranges satisfy

$$
\mathbb{E}[\lvert X_t - X_{t-1}\rvert] = d_2(2)\,\sigma_X\sqrt{1 - \phi_1}, \qquad
n_{\mathrm{eff}} \approx n\,\frac{1 - \phi_1}{1 + \phi_1}.
$$

Consequently, applying a standard moving-range individuals chart directly to positively autocorrelated CSTR or furnace data with $\phi_1 > 0$ underestimates $\sigma_X$ by $\sqrt{1 - \phi_1}$ while monitoring one-step-ahead innovations $\hat e_t = x_t - \hat\mu - \sum_{j=1}^p \hat\phi_j(x_{t-j} - \hat\mu)$ restores approximate serial independence.

### 1.2 Hotelling $T^2$, MEWMA, MCUSUM, and PCA Fault Reconstruction

Given $m$ baseline observations in $\mathbb{R}^p$ with sample mean $\bar{\mathbf{x}}$ and covariance $\mathbf{S}$, Phase I and Phase II Hotelling $T^2$ statistics obey exact finite-sample Beta and Tracy–Young–Mason (1992) $F$ limits:

$$
\begin{aligned}
\mathrm{UCL}_{\mathrm{I}} &= \frac{(m - 1)^2}{m}\,B_{1 - \alpha}\bigl(p/2,\,(m - p - 1)/2\bigr), \\
\mathrm{UCL}_{\mathrm{II}} &= \frac{p(m + 1)(m - 1)}{m(m - p)}\,F_{1 - \alpha,\,p,\,m - p}.
\end{aligned}
$$

For collinear sensor arrays standardized to $\mathbf{z} = \mathbf{D}^{-1}(\mathbf{x} - \bar{\mathbf{x}})$ and projected onto the top $a$ eigenvectors $\mathbf{P} \in \mathbb{R}^{p \times a}$ of the correlation matrix, with scores $\mathbf{t} = \mathbf{P}^{\mathsf{T}}\mathbf{z}$ and residuals $\mathbf{e} = (\mathbf{I} - \mathbf{P}\mathbf{P}^{\mathsf{T}})\mathbf{z} = \tilde{\mathbf{C}}\mathbf{z}$, Jackson & Mudholkar (1979) approximate the upper $1 - \alpha$ cutoff of $Q = \lVert \mathbf{e}\rVert^2$ from $\theta_r = \sum_{j=a+1}^p \lambda_j^r$ with $r = 1, 2, 3$ and $h_0 = 1 - \frac{2\theta_1\theta_3}{3\theta_2^2}$:

$$
Q_{\alpha} = \theta_1\left[\frac{z_{1-\alpha}\sqrt{2\theta_2 h_0^2}}{\theta_1}
{}+ 1 + \frac{\theta_2 h_0(h_0 - 1)}{\theta_1^2}\right]^{1 / h_0}.
$$

Under a single additive fault $f_j$ on sensor $j$ with $\mathbf{z} = \mathbf{z}^{\ast} + f_j\boldsymbol{\xi}\mathstrut_j$, Dunia & Qin (1998) minimize reconstructed SPE $\lVert \tilde{\mathbf{C}}(\mathbf{z} - f\boldsymbol{\xi}\mathstrut_j)\rVert^2$ analytically via $\hat f_j = (\boldsymbol{\xi}\mathstrut_j^{\mathsf{T}}\tilde{\mathbf{C}}\mathbf{z}) / \tilde C_{jj}$, giving $Q_{\mathrm{rec}, j} = Q - (\boldsymbol{\xi}\mathstrut_j^{\mathsf{T}}\tilde{\mathbf{C}}\mathbf{z})^2 / \tilde C_{jj}$; the faulty sensor is the coordinate $j$ driving $Q_{\mathrm{rec}, j}$ back below $Q_{\alpha}$.

### 1.3 Exact PELT Segmentation and Adams–MacKay BOCPD

Given segment negative log-likelihood cost $\mathcal{C}(y_{(s+1):t})$ and complexity penalty $\beta_{\mathrm{pen}}$, Killick, Fearnhead & Eckley (2012) solve $F(t) = \min_{s \in R_t}[F(s) + \mathcal{C}(y_{(s+1):t}) + \beta_{\mathrm{pen}}]$ in expected $O(N)$ operations by pruning any candidate $s$ satisfying $F(s) + \mathcal{C}(y_{(s+1):t}) > F(t)$. Online, Adams & MacKay (2007) update run-length probabilities $P(r_t, y_{1:t})$ in log-space using a conjugate Normal–Inverse-Gamma Student $t$ predictive density and constant hazard $H$.

---

## 2. Accelerated Life, Degradation & Repairable Systems (`censored`, `alt`, `degradation`, `repairable`)

### 2.1 Interval-Censored Likelihood, Turnbull EM, and Competing-Risk CIF

For general censoring brackets $[L_i, R_i]$ with $0 \le L_i \le R_i \le \infty$, the parametric log-likelihood sums $\ln f(L_i)$ when $L_i = R_i$, $\ln S(L_i)$ when $R_i = \infty$, and $\ln[F(R_i) - F(L_i)]$ when $L_i < R_i < \infty$. Nonparametrically, Turnbull (1976) partitions support into elementary intervals $[q_j, p_j]$ with probability masses $s_j$ updated via EM until maximum change drops below tolerance. Under $K$ competing failure causes, the Aalen–Johansen Cumulative Incidence Function for cause $k$ integrates overall survival just prior to each event time, $\mathrm{CIF}\mathstrut_k(t) = \sum_{t_j \le t}\hat S(t_j^-)\frac{d_{jk}}{n_j}$, guaranteeing $\hat S(t) + \sum_{k=1}^K \mathrm{CIF}\mathstrut_k(t) = 1$.

### 2.2 Arrhenius and Inverse-Power-Law Accelerated Failure Time Models

Writing $\ln T = \mu(S) + \sigma W$ where $W$ follows the standard normal density (lognormal AFT) or standard smallest-extreme-value density $f_W(w) = \exp(w - e^w)$ (Weibull AFT, where Weibull shape equals $\beta = 1/\sigma$ in log-time), physical acceleration laws specify

$$
\mu_{\mathrm{Arr}}(T_K) = \gamma_0 + \frac{E_a}{k_B T_K}, \qquad
\mu_{\mathrm{IPL}}(V) = \gamma_0 - n \ln V.
$$

Centering inverse temperature $x = 1000/T_K - \bar x$ during numerical optimization decouples intercept and activation-energy curvature in the observed Fisher information matrix before mapping back to $(\gamma_0, \gamma_1, \ln\sigma)$ and computing delta-method confidence bounds on $\ln B_p(S_{\mathrm{use}})$.

### 2.3 Wiener and Gamma Degradation First-Passage Times

For a Wiener degradation path $Y(t) = \eta t + \sigma_B B(t)$ with drift $\eta > 0$, the first-passage time to threshold $D$ follows the Inverse-Gaussian distribution $T \sim \mathrm{IG}(\mu_{\mathrm{IG}} = D/\eta,  \lambda_{\mathrm{IG}} = D^2/\sigma_B^2)$; given health reading $y_t < D$ at time $t$, Markov increments yield $T - t \mid Y(t) = y_t \sim \mathrm{IG}((D - y_t)/\eta,  (D - y_t)^2/\sigma_B^2)$. For a strictly monotone Gamma process with independent increments $\Delta Y \sim \mathrm{Gamma}(\alpha\Delta t, \beta)$, monotonically non-decreasing sample paths give the exact identity $\mathbb{P}(T \le t) = \mathbb{P}(Y(t) \ge D) = \Gamma(\alpha t, D/\beta) / \Gamma(\alpha t)$ (`scipy.special.gammaincc`).

### 2.4 Power-Law NHPP (Crow–AMSAA) and Nelson MCF

For a repairable system observed over $[0, T]$ with $m$ failure times $0 < t_1 \le \dots \le t_m \le T$ under Crow's (1974) power-law intensity $\lambda(t) = (\beta/\eta)(t/\eta)^{\beta - 1}$, the closed-form maximum-likelihood estimators are

$$
\hat{\beta} = \frac{m}{\sum_{i=1}^{m}\ln(T / t_i)}, \qquad
\hat{\eta} = \frac{T}{m^{1/\hat{\beta}}},
$$

with exact pivotal quantity $2m\beta / \hat\beta \sim \chi^2_{2m}$ for time-truncated observation at fixed horizon $T$, or $\chi^2_{2(m-1)}$ for failure-truncated observation stopping at $T = t_m$.

---

## 3. Extreme Values, Structural FORM/SORM & Conformal Bounds (`extremes`, `structural`, `selective`)

### 3.1 GEV, Generalized Pareto, and Spatial Pit Upscaling

Using the standard EVT sign convention where $\xi > 0$ is Fréchet, $\xi = 0$ is Gumbel, and $\xi < 0$ is reverse-Weibull, the GEV cumulative distribution and $T$ block return level with $y_T = -\ln(1 - 1/T)$ are evaluated smoothly across $\xi \to 0$:

$$
F_{\mathrm{GEV}}(x) = \exp\!\Bigl\{-[1 + \xi(x - \mu)/\sigma]_+^{-1/\xi}\Bigr\}, \qquad
z_T = \mu + \sigma\,\frac{\exp(-\xi\ln y_T) - 1}{\xi}.
$$

Above threshold $u$, exceedances follow $1 - F_{\mathrm{GPD}}(y) = (1 + \xi y / \sigma_u)\mathstrut_+^{-1/\xi}$. When Poisson exceedances occur at mean count $\Lambda_0$ over inspected coupon area $A_0$, upscaling to pipeline area $M A_0$ yields Poisson rate $\Lambda = M\Lambda_0$ and maximum pit-depth distribution $\mathbb{P}(M_{\max} \le z) = \exp\bigl[-\Lambda(1 + \xi(z - u)/\sigma_u)\mathstrut_+^{-1/\xi}\bigr]$.

### 3.2 Nataf Isoprobabilistic Transform, HL-RF FORM, Breitung SORM, and Importance Sampling

Mapping physical variables $X_j = F_j^{-1}(\Phi(Z_j))$ via $\mathbf{Z} = \mathbf{L}\mathbf{U}$ where $\mathbf{L}\mathbf{L}^{\mathsf{T}} = \mathbf{R}\mathstrut_0$, HL-RF searches for $\mathbf{u}^{\ast} = \arg\min\{\lVert\mathbf{u}\rVert : G(\mathbf{u}) \le 0\}$ via merit-damped steps toward $\mathbf{u}\mathstrut_{\mathrm{next}} = \frac{\nabla G(\mathbf{u})^{\mathsf{T}}\mathbf{u} - G(\mathbf{u})}{\lVert\nabla G(\mathbf{u})\rVert^2}\nabla G(\mathbf{u})$. Rotating $\mathbf{u}^{\ast}/\beta_{\mathrm{HL}}$ onto coordinate $d$ and extracting tangent principal curvatures $\kappa_1, \dots, \kappa_{d-1}$ yields Breitung's (1984) SORM approximation $P_{f,\mathrm{SORM}} \approx \Phi(-\beta_{\mathrm{HL}})\prod_{j=1}^{d-1}(1 + \beta_{\mathrm{HL}}\kappa_j)^{-1/2}$, verified without bias by importance sampling from $\mathcal{N}(\mathbf{u}^{\ast}, \mathbf{I}\mathstrut_d)$.

### 3.3 False Discovery Rate and Finite-Sample Conformal Prediction

Sorting $m$ hypotheses $p_{(1)} \le \dots \le p_{(m)}$, Benjamini–Hochberg (1995) rejects up to the largest $k$ satisfying $p_{(k)} \le \frac{k}{m}\alpha$. Given $n_{\mathrm{cal}}$ calibration scores $R_i = \lvert y_i - \hat y_i\rvert / \hat s_i$, split conformal prediction takes order statistic index $\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha)\rceil$ to obtain $\hat q$, guaranteeing finite-sample marginal coverage $\mathbb{P}(Y_{\mathrm{new}} \in [\hat y_{\mathrm{new}} - \hat q\hat s_{\mathrm{new}}, \hat y_{\mathrm{new}} + \hat q\hat s_{\mathrm{new}}]) \ge 1 - \alpha$ under exchangeability; Barber et al.'s (2021) Jackknife+ achieves leave-one-out predictive efficiency without data splitting.

---

## 4. Bayesian Calibration, Hierarchical Pooling & Sequential Tests (`bayes`, `mcmc`, `hierarchical`, `sequential`)

### 4.1 Zero-Failure Weibayes Sizing, Ensemble MCMC, and HMC

When $n$ units survive duration $t_{\mathrm{test}}$ with $0$ failures under known Weibull shape $\beta$, requiring $(1 - \alpha)$ lower bound $\eta_{\mathrm{lo}}^{\beta} = n t_{\mathrm{test}}^{\beta} / [-\ln(1 - \gamma)]$ to clear target reliability $R(t_{\mathrm{target}}) \ge R_0$ gives $t_{\mathrm{test}} = t_{\mathrm{target}}\bigl[\ln(1 - \gamma) / (n\ln R_0)\bigr]^{1/\beta}$. For curved nonlinear posteriors $\ln\pi(\boldsymbol{\theta})$, Goodman & Weare's (2010) stretch move proposes $\boldsymbol{\theta}\mathstrut_k' = \boldsymbol{\theta}\mathstrut_j + Z(\boldsymbol{\theta}\mathstrut_k - \boldsymbol{\theta}\mathstrut_j)$ with $g(z) \propto z^{-1/2}$ on $[1/a, a]$ and accepts with probability $\min\bigl(1, Z^{d-1}\exp[\ln\pi(\boldsymbol{\theta}\mathstrut_k') - \ln\pi(\boldsymbol{\theta}\mathstrut_k)]\bigr)$, while Hamiltonian Monte Carlo integrates leapfrog steps in $(\boldsymbol{\theta}, \mathbf{p})$ phase space. Multi-chain convergence is verified via Vehtari et al.'s (2021) split $\hat R$ and Geyer's positive-sequence effective sample size.

### 4.2 Hierarchical REML Partial Pooling, Mandel–Paule, and Model Discrepancy

Across $J$ batches with batch means $\bar y_j$ and counts $n_j$, Restricted Maximum Likelihood estimates $\hat\tau^2 \ge 0$ alongside pooled within-batch $\hat\sigma^2$, shrinking each batch mean via $\hat\theta_j = (1 - B_j)\bar y_j + B_j\hat\mu$ where $B_j = (\hat\sigma^2/n_j)/(\hat\tau^2 + \hat\sigma^2/n_j)$. When calibrating an idealized physical law $f_{\mathrm{phys}}(x; \boldsymbol{\theta})$, augmenting white noise with a squared-exponential discrepancy covariance $\Sigma_{ij} = \sigma_n^2\delta_{ij} + \sigma_{\delta}^2\exp\bigl[-\frac{(x_i - x_j)^2}{2\ell^2}\bigr]$ (Kennedy & O'Hagan 2001) absorbs structural model mismatch $\delta(x)$ instead of collapsing parameter standard errors around biased constants.

### 4.3 Wald's Sequential Probability Ratio Test and Group-Sequential Quadrature

Testing $H_0 \colon \theta = \theta_0$ against $H_1 \colon \theta = \theta_1$ at error rates $(\alpha, \beta)$, Wald (1945) accumulates $\Lambda_m = \sum_{i=1}^m \ln\frac{f(x_i \mid \theta_1)}{f(x_i \mid \theta_0)}$ between $B = \ln\frac{\beta}{1 - \alpha}$ and $A = \ln\frac{1 - \beta}{\alpha}$. Solving $\mathbb{E}\mathstrut_{\theta}[e^{h(\theta)Z}] = 1$ yields the Operating Characteristic $\mathrm{OC}(\theta) \approx \frac{e^{hA} - 1}{e^{hA} - e^{hB}}$ and Average Sample Number $\mathrm{ASN}(\theta) \approx \frac{B \mathrm{OC}(\theta) + A[1 - \mathrm{OC}(\theta)]}{\mathbb{E}\mathstrut_{\theta}[Z]}$, evaluated via L'Hôpital's limit ${-A B} / \mathrm{Var}\mathstrut_{\theta^{\ast}}(Z)$ when $\mathbb{E}\mathstrut_{\theta^{\ast}}[Z] = 0$. For fixed maximum sample size with $K$ scheduled interim looks at information fractions $t_k = k/K$, recursive Gaussian quadrature of the drifted Brownian continuation density determines exact Pocock boundaries $c_k = C_P$ and O'Brien–Fleming boundaries $c_k = C_{\mathrm{OBF}}/\sqrt{t_k}$ satisfying $\mathbb{P}\mathstrut_{H_0}(\max_{1\le k\le K}\lvert Z_k\rvert/c_k \ge 1) = \alpha$.
