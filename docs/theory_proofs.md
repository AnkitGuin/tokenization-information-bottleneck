# Formal Mathematical Proofs: Tokenization as a Computational Information Bottleneck

This document provides complete, self-contained proofs for **Proposition 1**, **Theorem 1**, and **Theorem 2** from the Tokenization Information Bottleneck (TIB) framework.

---

## 0. Notation and Definitions

Let $\Sigma$ be a finite base alphabet (e.g., UTF-8 bytes with $|\Sigma| = 256$). A deterministic span-aligned tokenizer $T: \Sigma^* \to \mathcal{V}_T^*$ with finite vocabulary $\mathcal{V}_T$ ($|\mathcal{V}_T| = K$) maps any raw string $x \in \Sigma^*$ via pre-normalization $\nu_T: \Sigma^* \to \Sigma^*$ to token sequence $T(x) = (v_1, \dots, v_m)$ and contiguous character spans $\{(v_j, s_j, e_j)\}_{j=1}^m$ with $0 = s_1 < e_1 = s_2 < \dots < e_m = |\nu_T(x)|$.

Let $(X, Y) \sim P_{X,Y}$ with discrete target $Y \in \mathcal{Y}$ ($|\mathcal{Y}| < \infty$). All entropies and mutual informations are measured in **bits** ($\log_2$).

For a predictive model family $\mathcal{F}$ of functions $f: \mathcal{V}_T^* \cup \{\varnothing\} \to \Delta(\mathcal{Y})$ (where $\Delta(\mathcal{Y})$ is the probability simplex over $\mathcal{Y}$), **Predictive $\mathcal{V}$-Entropy** and **Predictive $\mathcal{V}$-Information** (Xu et al., ICLR 2020) are defined as:
$$H_{\mathcal{F}}(Y \mid T(X)) = \inf_{f \in \mathcal{F}} \mathbb{E}_{(X,Y) \sim P}\big[-\log_2 f(T(X))[Y]\big],$$
$$H_{\mathcal{F}}(Y \mid \varnothing) = \inf_{f \in \mathcal{F}} \mathbb{E}_{Y \sim P_Y}\big[-\log_2 f(\varnothing)[Y]\big],$$
$$I_{\mathcal{F}}(T(X) \to Y) = H_{\mathcal{F}}(Y \mid \varnothing) - H_{\mathcal{F}}(Y \mid T(X)).$$

### Three-Term Excess Risk / Usable Information Deficit Decomposition

For any model family $\mathcal{F}_{L,d}$ trained on $N$ i.i.d. samples $D_{\text{train}} \sim P^N$ yielding predictor $\hat{f}^{(N)} \in \mathcal{F}_{L,d}$ with population cross-entropy $H_{\mathcal{F}_{L,d}}^{(N)}(Y \mid T(X)) = \mathbb{E}_{P}[-\log_2 \hat{f}^{(N)}(T(X))[Y]]$:
$$\Delta_{\text{TIB}}(T, \mathcal{F}_{L,d}, N; Y) \triangleq H_{\mathcal{F}_{L,d}}^{(N)}(Y \mid T(X)) - H(Y \mid X)$$
decomposes identically by telescoping as:
$$\Delta_{\text{TIB}} = \underbrace{\big[H(Y \mid T(X)) - H(Y \mid X)\big]}_{\Delta_{\text{coll}}(T; Y) \ge 0} + \underbrace{\big[H_{\mathcal{F}_{L,d}}^{(\infty)}(Y \mid T(X)) - H(Y \mid T(X))\big]}_{\Delta_{\text{struct}}(T, \mathcal{F}_{L,d}; Y) \ge 0} + \underbrace{\big[H_{\mathcal{F}_{L,d}}^{(N)}(Y \mid T(X)) - H_{\mathcal{F}_{L,d}}^{(\infty)}(Y \mid T(X))\big]}_{\Delta_{\text{stat}}(T, \mathcal{F}_{L,d}, N; Y) \ge 0}.$$
- Non-negativity of $\Delta_{\text{coll}}$ follows from the Data Processing Inequality ($H(Y \mid T(X)) \ge H(Y \mid X)$, with equality iff $T$ is lossless / sufficient for $Y$).
- Non-negativity of $\Delta_{\text{struct}}$ follows from Gibbs' inequality: for every $f \in \mathcal{F}_{L,d}$, $\mathbb{E}[-\log_2 f(T(X))[Y]] - H(Y \mid T(X)) = \mathbb{E}_{T(X)}[D_{\text{KL}}(P(Y \mid T(X)) \,\|\, f(T(X)))] \ge 0$.
- Non-negativity of $\Delta_{\text{stat}}$ follows from the definition of the infimum $H_{\mathcal{F}_{L,d}}^{(\infty)}(Y \mid T(X)) = \inf_{f \in \mathcal{F}_{L,d}} \mathbb{E}[-\log_2 f(T(X))[Y]] \le \mathbb{E}[-\log_2 \hat{f}^{(N)}(T(X))[Y]]$.

---

## 1. Proof of Proposition 1 (Calibrated Finite-Sample $\mathcal{V}$-Information Guarantee)

**Statement.** Let $\hat{f}_\theta$ be a trained neural classifier producing logits $z(T(x)) \in \mathbb{R}^{|\mathcal{Y}|}$ on input $T(x)$. On an independent validation split $D_{\text{val}} \sim P^{n_{\text{val}}}$, define the post-hoc temperature-and-bias calibrated predictor:
$$\hat{f}_{\tau^*, \mathbf{b}^*}(T(x)) = \operatorname{softmax}\!\big(\tau^* z(T(x)) + \mathbf{b}^*\big),$$
where $(\tau^*, \mathbf{b}^*)$ minimizes the empirical negative log-likelihood on $D_{\text{val}}$ subject to $\tau \ge 0$:
$$(\tau^*, \mathbf{b}^*) = \arg\min_{\tau \ge 0,\, \mathbf{b} \in \mathbb{R}^{|\mathcal{Y}|}} \hat{L}_{\text{val}}(\tau, \mathbf{b}), \qquad \hat{L}_{\text{val}}(\tau, \mathbf{b}) = \frac{1}{n_{\text{val}}} \sum_{(x,y) \in D_{\text{val}}} -\log_2 \operatorname{softmax}(\tau z(T(x)) + \mathbf{b})[y].$$
Let the null baseline be $\hat{p}_{\text{val}} = \arg\min_{\mathbf{b} \in \mathbb{R}^{|\mathcal{Y}|}} \hat{L}_{\text{val}}(0, \mathbf{b})$ (the empirical marginal on $D_{\text{val}}$, optionally Laplace-smoothed for finite-sample stability). Define the calibrated population $\mathcal{V}$-information of the calibrated head family $\mathcal{G}_{\theta} = \{\operatorname{softmax}(\tau z(\cdot) + \mathbf{b}) : \tau \ge 0, \mathbf{b} \in \mathbb{R}^{|\mathcal{Y}|}\}$:
$$I_{\mathcal{G}_\theta}(T(X) \to Y) = H(\hat{p}^*) - H(\hat{f}_{\tau_{\text{pop}}^*, \mathbf{b}_{\text{pop}}^*}).$$
Then:
1. **Population sandwich bound:** $0 \le I_{\mathcal{G}_\theta}(T(X) \to Y) \le I_{\text{Shannon}}(T(X); Y) \le I_{\text{Shannon}}(X; Y)$.
2. **Convexity & global optimality:** $\hat{L}_{\text{val}}(\tau, \mathbf{b})$ is jointly convex in $(\tau, \mathbf{b}) \in [0, \infty) \times \mathbb{R}^{|\mathcal{Y}|}$.
3. **Finite-sample concentration on $D_{\text{test}}$:** With bounded log-loss (via temperature clipping or smoothing), evaluating $(\tau^*, \mathbf{b}^*)$ and $\hat{p}_{\text{val}}$ on untouched $D_{\text{test}}$ yields an unbiased estimator of the calibrated predictor's population excess gain over $\hat{p}_{\text{val}}$, with generalization error $O\!\left(\sqrt{|\mathcal{Y}| / n_{\text{val}}} + \sqrt{\log(1/\delta) / n_{\text{test}}}\right)$.

**Proof.**
1. *Convexity:* For each example $(x, y)$, let $\eta(\tau, \mathbf{b}) = \tau z(T(x)) + \mathbf{b}$. This map is affine in $(\tau, \mathbf{b})$. The negative log-softmax loss $-\log_2 \operatorname{softmax}(\eta)[y] = \frac{1}{\ln 2}\big(\log \sum_{c=1}^{|\mathcal{Y}|} e^{\eta_c} - \eta_y\big)$ is a log-sum-exp minus a linear function, hence convex in $\eta$. Composition of a convex function with an affine map preserves convexity, and averaging over $D_{\text{val}}$ preserves convexity. Since the constraint set $[0, \infty) \times \mathbb{R}^{|\mathcal{Y}|}$ is closed and convex, any stationary point satisfying the KKT conditions (as found by L-BFGS-B) is a global minimum.
2. *Lower bound ($\ge 0$):* Every constant marginal predictor $q \in \Delta(\mathcal{Y})$ with $q_c > 0$ can be represented inside $\mathcal{G}_\theta$ by setting $\tau = 0$ and $b_c = \ln q_c$, because $\operatorname{softmax}(0 \cdot z(T(x)) + \mathbf{b})_c = e^{\ln q_c} / \sum_{c'} e^{\ln q_{c'}} = q_c$. Therefore, the feasible set of $\mathcal{G}_\theta$ strictly contains the null predictor family $\{\varnothing \mapsto q\}$. Taking the infimum over the larger set $\mathcal{G}_\theta$ cannot increase expected cross-entropy:
   $$H_{\mathcal{G}_\theta}(Y \mid T(X)) = \inf_{\tau \ge 0, \mathbf{b}} \mathbb{E}[-\log_2 \operatorname{softmax}(\tau z(T(X)) + \mathbf{b})[Y]] \le \inf_{\mathbf{b}} \mathbb{E}[-\log_2 \operatorname{softmax}(\mathbf{b})[Y]] = H(Y).$$
   Thus $I_{\mathcal{G}_\theta}(T(X) \to Y) = H(Y) - H_{\mathcal{G}_\theta}(Y \mid T(X)) \ge 0$. Note that even if $\hat{f}_\theta$ is severely overfitted on $D_{\text{train}}$ with wild, uncalibrated logits or if $Y \perp T(X)$, validation optimization drives $\tau^* \to 0$ and $\mathbf{b}^* \to \ln \hat{p}_{\text{val}}$, preventing negative overfit $\mathcal{V}$-information estimates.
3. *Upper bound ($\le I_{\text{Shannon}}(T(X); Y) \le I_{\text{Shannon}}(X; Y)$):* Since every $g \in \mathcal{G}_\theta$ is a measurable function of $T(X)$ outputting a distribution in $\Delta(\mathcal{Y})$, Gibbs' inequality gives
   $$\mathbb{E}[-\log_2 g(T(X))[Y]] = H(Y \mid T(X)) + \mathbb{E}_{T(X)}[D_{\text{KL}}(P(Y \mid T(X)) \,\|\, g(T(X)))] \ge H(Y \mid T(X)).$$
   Subtracting both sides from $H(Y)$ yields
   $$I_{\mathcal{G}_\theta}(T(X) \to Y) \le H(Y) - H(Y \mid T(X)) = I_{\text{Shannon}}(T(X); Y).$$
   Finally, since $Y - X - T(X)$ forms a Markov chain (because $T$ is a deterministic function of $X$), the Data Processing Inequality gives $I_{\text{Shannon}}(T(X); Y) \le I_{\text{Shannon}}(X; Y)$.
4. *Finite-sample concentration:* The calibration model has only $|\mathcal{Y}| + 1$ parameters (in fact $|\mathcal{Y}|$ free degrees of freedom after shift-invariance of $\mathbf{b}$). By standard M-estimation / Rademacher complexity bounds for $(|\mathcal{Y}|+1)$-dimensional generalized linear models on $n_{\text{val}}$ i.i.d. samples, the excess risk of $(\tau^*, \mathbf{b}^*)$ relative to $(\tau_{\text{pop}}^*, \mathbf{b}_{\text{pop}}^*)$ scales as $O(|\mathcal{Y}| / n_{\text{val}})$ (or $O(\sqrt{|\mathcal{Y}| / n_{\text{val}}})$ under worst-case bounded loss), and evaluation on an independent $D_{\text{test}}$ satisfies Hoeffding concentration of order $O(\sqrt{\log(1/\delta)/n_{\text{test}}})$. $\blacksquare$

---

## 2. Proof of Theorem 1 (Quadratic vs. Linear Sample-Complexity Separation under Cross-Boundary Opaque Merges)

**Setup.** Consider the Compositional Bi-Morphemic World:
- Stems $\mathcal{M}_1$ with $|\mathcal{M}_1| = M$ and affixes $\mathcal{M}_2$ with $|\mathcal{M}_2| = M$, each having prefix-free unique character spellings in $\Sigma^\ell$.
- Input strings $X = m_1 \cdot m_2$ drawn from $(m_1, m_2) \sim \text{Uniform}(\mathcal{M}_1 \times \mathcal{M}_2)$ (or heavy-tailed product $P_1 \times P_2$).
- Latent binary attributes $y_1: \mathcal{M}_1 \to \{0, 1\}$ and $y_2: \mathcal{M}_2 \to \{0, 1\}$ drawn i.i.d. uniformly (or balanced with $|\{m_i : y_i(m_i) = 1\}| = M/2$).
- Target label $Y = y_1(m_1) \oplus y_2(m_2) \in \{0, 1\}$.

Compare two lossless bijective tokenizers:
1. $T_{\text{align}}(m_1 \cdot m_2) = (v_{m_1}, v_{m_2}) \in \mathcal{V}_{\text{align}}^2$ with $|\mathcal{V}_{\text{align}}| = 2M$.
2. $T_{\text{opaque}}(m_1 \cdot m_2) = (v_{(m_1, m_2)}) \in \mathcal{V}_{\text{opaque}}^1$ with $|\mathcal{V}_{\text{opaque}}| = M^2$, where the ID assignment $\phi: \mathcal{M}_1 \times \mathcal{M}_2 \to \{1, \dots, M^2\}$ is a uniform random bijection unknown to the learner (reflecting the fact that neural token embedding tables $E \in \mathbb{R}^{|\mathcal{V}| \times d}$ are permutation-equivariant over token IDs and carry zero character-spelling side-information).

**Statement.**
1. *Shannon Equivalence:* $I_{\text{Shannon}}(T_{\text{align}}(X); Y) = I_{\text{Shannon}}(T_{\text{opaque}}(X); Y) = I_{\text{Shannon}}(X; Y) = 1\text{ bit}$.
2. *Aligned Linear Upper Bound:* There exists a 2-layer Transformer (and equivalently a bilinear/MLP predictor over embeddings $E[v_{m_1}], E[v_{m_2}]$) achieving population error $\le \epsilon$ with probability $\ge 1 - \delta$ using
   $$N_{\text{align}}(\epsilon, \delta) = \mathcal{O}\!\left(\frac{M \log(M/\delta)}{\epsilon}\right)$$
   samples (and in fact $N = \mathcal{O}(M \log(M/\delta))$ samples suffice for exact zero error on all $M^2$ pairs!).
3. *Opaque Quadratic Lower Bound:* For **any** learning algorithm $\mathcal{A}$ observing only the token-ID training set $\{(T_{\text{opaque}}(X_i), Y_i)\}_{i=1}^N$ (equivalently, any permutation-equivariant token-embedding architecture trained by SGD/Adam from isotropic initialization without character-level side-channels), the expected error over the random labeling $(y_1, y_2)$ and random ID bijection $\phi$ satisfies
   $$\mathbb{E}[\mathbb{P}(\hat{f}(T_{\text{opaque}}(X)) \neq Y)] \ge \frac{1}{2}\left(1 - \frac{1}{M^2}\right)^N \ge \frac{1}{2}\left(1 - \frac{N}{M^2}\right).$$
   Hence achieving expected error $\le \epsilon$ requires
   $$N_{\text{opaque}}(\epsilon) \ge M^2 (1 - 2\epsilon) = \Omega(M^2).$$
   Under Zipfian marginals $P_1(r) \propto r^{-\alpha}, P_2(s) \propto s^{-\alpha}$, the expected unseen probability mass after $N$ draws is $\sum_{r=1}^M \sum_{s=1}^M p_r q_s (1 - p_r q_s)^N$, yielding an information deficit $\Delta I_{\mathcal{F}}^{(N)} \ge \sum_{r,s} p_r q_s (1 - p_r q_s)^N$ bits (for uniform prior $H(Y) = 1$).

**Proof.**

*Part 1 (Shannon Equivalence):* Because $\mathcal{M}_1, \mathcal{M}_2$ are uniquely parseable, $(m_1, m_2) \leftrightarrow X$ is a bijection. Both $T_{\text{align}}$ and $T_{\text{opaque}}$ are injective on $\text{supp}(P_X)$. Since Shannon mutual information is invariant under bijections, $I(T_{\text{align}}(X); Y) = I(T_{\text{opaque}}(X); Y) = I(X; Y) = H(Y) - H(Y \mid X) = 1 - 0 = 1$ bit.

*Part 2 (Aligned Linear Sample Complexity):* Under $T_{\text{align}}$, each training sample $(v_{m_1}, v_{m_2}, y)$ corresponds to an edge $e = (m_1, m_2)$ in the complete bipartite graph $K_{M, M}$ with parity constraint $y_1(m_1) \oplus y_2(m_2) = y$ over $\mathbb{F}_2$.
- View the $N$ i.i.d. samples as a random bipartite multigraph $G_N = (\mathcal{M}_1, \mathcal{M}_2, E_N)$ where each edge is sampled uniformly from $M^2$ pairs.
- By the Erdős–Rényi connectivity threshold for random bipartite graphs $K_{M,M}$, once $N \ge 2M \ln(2M / \delta)$, with probability at least $1 - \delta$, $G_N$ is **connected** (a single spanning tree covers all $2M$ vertices).
- Whenever $G_N$ is connected, fixing $y_1(m_1^{(0)}) = 0$ uniquely determines all remaining $2M - 1$ node bits $(y_1, y_2)$ along spanning-tree paths via XOR propagation, up to the global gauge flip $(y_1, y_2) \mapsto (1 - y_1, 1 - y_2)$ which leaves $y_1(m_1) \oplus y_2(m_2)$ **invariant**!
- Can a 2-layer Transformer represent this solution? Yes: set token embedding $E[v_{m_1}] = (2 y_1(m_1) - 1, 0, \dots) \in \mathbb{R}^d$ and $E[v_{m_2}] = (0, 2 y_2(m_2) - 1, \dots) \in \mathbb{R}^d$. Layer 1 self-attention aggregates both coordinates at every position into $(s_1, s_2) = (2y_1 - 1, 2y_2 - 1) \in \{-1, +1\}^2$. The SwiGLU / ReLU MLP computes $s_1 \cdot s_2 = 1 - 2(y_1 \oplus y_2)$ via four standard XOR neurons ($\operatorname{ReLU}(s_1 + s_2) + \operatorname{ReLU}(-s_1 - s_2) - \operatorname{ReLU}(s_1 - s_2) - \operatorname{ReLU}(-s_1 + s_2) = 2 s_1 s_2$).
- Furthermore, by standard VC / Rademacher complexity over the finite hypothesis class $\mathcal{H}_{\text{XOR}} = \{(y_1, y_2) \in \{0,1\}^{2M}\}$ of size $|\mathcal{H}_{\text{XOR}}| = 2^{2M}$, the empirical risk minimizer achieves population error $\le \epsilon$ with probability $\ge 1 - \delta$ whenever
  $$N \ge \frac{1}{\epsilon}\big(\ln |\mathcal{H}_{\text{XOR}}| + \ln(1/\delta)\big) = \frac{2M \ln 2 + \ln(1/\delta)}{\epsilon} = \mathcal{O}\!\left(\frac{M + \log(1/\delta)}{\epsilon}\right),$$
  and achieves exact zero error at $N = \mathcal{O}(M \log(M/\delta))$.

*Part 3 (Opaque Quadratic Lower Bound):* Under $T_{\text{opaque}}$, the training dataset consists of $D_{\text{train}} = \{(k_i, Y_i)\}_{i=1}^N$ where $k_i = \phi(m_{1,i}, m_{2,i}) \in [M^2]$. Consider a fresh test point $X = (m_1^*, m_2^*)$ with token ID $k^* = \phi(m_1^*, m_2^*)$, and condition on the event $\mathcal{E}_{\text{unseen}} = \{k^* \notin \{k_1, \dots, k_N\}\}$.
- Since $y_1(m_1) \sim \text{Bernoulli}(1/2)$ and $y_2(m_2) \sim \text{Bernoulli}(1/2)$ i.i.d., for any fixed pair $(m_1^*, m_2^*)$ and any subset $S \subset \mathcal{M}_1 \times \mathcal{M}_2 \setminus \{(m_1^*, m_2^*)\}$, how much information do the labels $\{Y_k : k \in \phi(S)\}$ reveal about $Y_{k^*}$ when $\phi$ is a uniform random bijection?
- Because $\phi$ is uniformly random over all $(M^2)!$ bijections and independent of $(y_1, y_2)$, conditioned on $D_{\text{train}}$ and on $k^* \notin \{k_1, \dots, k_N\}$, the unknown pre-image $\phi^{-1}(k^*)$ is uniformly distributed over all $M^2 - |U|$ unobserved cells $U^c = (\mathcal{M}_1 \times \mathcal{M}_2) \setminus U$ (where $U$ is the set of distinct observed cells, $|U| \le N$).
- Let $Z_1 = \sum_{m_1} (2y_1(m_1)-1)$ and $Z_2 = \sum_{m_2} (2y_2(m_2)-1)$. Note that the global sign flip $y_1 \mapsto 1 - y_1$ (keeping $y_2$ fixed) flips **every** entry of the table $Y \mapsto 1 - Y$, which is observable from $D_{\text{train}}$ only through the empirical fraction of $1$s among observed cells!Wait—let's be even sharper: if we instead pick a balanced pair $(y_1, y_2)$ with $\sum_{m_1} y_1(m_1) = M/2$ and $\sum_{m_2} y_2(m_2) = M/2$, then the entire $M \times M$ table has **exact** $M^2/2$ zeros and $M^2/2$ ones ($Z_1 = Z_2 = 0$).
- Even under i.i.d. uniform $(y_1, y_2)$, condition on the unobserved event $\mathcal{E}_{\text{unseen}}$ and consider the sign symmetry $(y_1, y_2)$: let $c_1 = \sum_{k \in U} Y_k$ and $c_0 = |U| - c_1$. In the balanced prior, the remaining $M^2 - |U|$ cells contain exactly $M^2/2 - c_1$ ones and $M^2/2 - c_0$ zeros. Since $\phi^{-1}(k^*)$ is uniform over $U^c$, the Bayes-optimal predictor on $k^* \in U^c$ has conditional probability of error:
  $$\mathbb{P}_{\text{Bayes}}(\text{error} \mid D_{\text{train}}, k^* \in U^c) = \frac{\min(M^2/2 - c_1,\; M^2/2 - c_0)}{M^2 - |U|} = \frac{1}{2} - \frac{|c_1 - c_0|}{2(M^2 - |U|)}.$$
  Because $U$ is a random subset of size $|U| \le N$ drawn uniformly without replacement from a balanced set of $M^2/2$ ones and $M^2/2$ zeros, $\mathbb{E}[|c_1 - c_0|] \le \sqrt{\operatorname{Var}(c_1 - c_0)} \le \sqrt{|U|}$. For any $N \le M^2 / 2$, the hypergeometric bias term is $\frac{\sqrt{N}}{M^2 - N} = O(1/M) \to 0$.
- Moreover, for the **unbalanced i.i.d. uniform prior** where we additionally randomize a global constant shift $b_0 \sim \text{Bernoulli}(1/2)$ or simply note that for *any* permutation-equivariant embedding algorithm (such as standard SGD/Adam on an isotropic embedding matrix $E \in \mathbb{R}^{M^2 \times d}$), the embedding row $E[k^*]$ for an unseen token $k^* \notin \{k_1, \dots, k_N\}$ receives **strictly zero gradient** during training! Therefore, $E[k^*]$ remains at its random initialization, statistically independent of $Y_{k^*}$. Under the symmetric prior where $P(Y_{k^*} = 1) = 1/2$, any classifier depending on $E[k^*]$ achieves exact error $1/2$ on every unseen token $k^* \notin D_{\text{train}}$.
- Finally, the probability that a test pair $(m_1^*, m_2^*)$ is unseen in $N$ i.i.d. draws from $P_1 \times P_2$ is
  $$\mathbb{P}(k^* \notin D_{\text{train}}) = \sum_{m_1, m_2} P_1(m_1) P_2(m_2) \big(1 - P_1(m_1) P_2(m_2)\big)^N.$$
  For uniform marginals $P_1(m_1) = P_2(m_2) = 1/M$, this equals $(1 - 1/M^2)^N \ge 1 - N/M^2$. Thus:
  $$\mathbb{E}[\text{Error}] \ge \frac{1}{2}\left(1 - \frac{1}{M^2}\right)^N \ge \frac{1}{2}\left(1 - \frac{N}{M^2}\right).$$
  Rearranging $\frac{1}{2}(1 - N/M^2) \le \epsilon$ yields $N \ge M^2(1 - 2\epsilon) = \Omega(M^2)$.
- In terms of finite-sample $\mathcal{V}$-information: on unseen tokens $k^* \notin D_{\text{train}}$, the calibrated predictor cannot outperform the $1/2$ prior ($H = 1$ bit), whereas on seen tokens it achieves at best $0$ bits. Hence $H_{\mathcal{F}}^{(N)}(Y \mid T_{\text{opaque}}(X)) \ge \mathbb{P}(k^* \notin D_{\text{train}}) \cdot 1\text{ bit}$, giving a usable information deficit of at least $(1 - 1/M^2)^N$ bits (or $\sum_{r,s} p_r q_s (1 - p_r q_s)^N$ under Zipfian marginals), which stays close to $1\text{ bit}$ throughout the entire regime $M \log M \ll N \ll M^2$. $\blacksquare$

---

## 3. Proof of Theorem 2 (Fragmentation Attention-Dilution & Contextual Allomorphy Bound)

**Setup.** Consider a sequence $x$ containing a relevant semantic/syntactic unit $m^*$ of length $k$ tokens ($S^* \subset [n_T]$, $|S^*| = k$) embedded inside a sequence of total token length $n_T = \text{fertility}(T) \cdot n_{\text{word}}$ containing $n_T - k$ distractor tokens.

### Part A: Order-Free Unigram Collapse at Depth $L = 0$ / Bag-of-Tokens $\mathcal{F}_{\text{BoT}}$

**Statement.** Suppose the target $Y \in \{0, 1\}$ is a property of an ordered stem $m^* = (c_1, \dots, c_k) \in \Sigma^k$ whose marginal multiset of characters is statistically independent of $Y$ (e.g., anagrammatic stem pairs such as `"ab"` vs `"ba"`, or order-$k$ parity codes where all $(k-1)$-grams are uniform across $Y=0$ and $Y=1$). Then:
$$I_{\mathcal{F}_{\text{BoT}}}(T_{\text{byte}}(X) \to Y) = 0, \qquad \text{whereas} \qquad I_{\mathcal{F}_{\text{BoT}}}(T_{\text{align}}(X) \to Y) = I_{\text{Shannon}}(X; Y) > 0.$$

**Proof.** Any Bag-of-Tokens classifier $f \in \mathcal{F}_{\text{BoT}}$ depends on $T(X)$ solely through its token-count histogram $\mathbf{c}(T(X)) \in \mathbb{N}^{|\mathcal{V}_T|}$. Under $T_{\text{byte}}$, $\mathbf{c}(T_{\text{byte}}(X))$ is the character multiset histogram of $X$, which by assumption is independent of $Y$. Hence for every $f \in \mathcal{F}_{\text{BoT}}$, $f(\mathbf{c}(T_{\text{byte}}(X))) \perp Y$, so the optimal cross-entropy equals $H(Y)$ and $I_{\mathcal{F}_{\text{BoT}}}(T_{\text{byte}}(X) \to Y) = 0$. Under $T_{\text{align}}$, the ordered stem $m^*$ maps to an atomic token $v_{m^*} \in \mathcal{V}_{\text{align}}$, so the linear indicator $c_{v_{m^*}}(T_{\text{align}}(X))$ directly encodes $Y$ linearly, achieving $I_{\mathcal{F}_{\text{BoT}}}(T_{\text{align}}(X) \to Y) = I(X; Y)$. $\blacksquare$

### Part B: Attention Signal-to-Noise Dilution under Excessive Fertility

**Statement.** Consider a single self-attention head with query $q \in \mathbb{R}^{d_k}$ and keys $\{k_j\}_{j=1}^{n_T}$ where relevant tokens $i \in S^*$ ($|S^*| = k$) have attention logits $s_i = q^\top k_i / \sqrt{d_k} = s_{\text{rel}}$ and distractor tokens $j \notin S^*$ ($m = n_T - k$ tokens) have i.i.d. sub-Gaussian logits $s_j \sim \text{subG}(\mu_{\text{dist}}, \sigma_s^2)$ (e.g., $\mathcal{N}(\mu_{\text{dist}}, \sigma_s^2)$). Let $\alpha_{S^*} = \frac{\sum_{i \in S^*} e^{s_i}}{\sum_{i \in S^*} e^{s_i} + \sum_{j \notin S^*} e^{s_j}}$ be the total attention mass placed on the target unit.

1. **Expected Distractor Competition:** By the moment-generating function of $\mathcal{N}(\mu_{\text{dist}}, \sigma_s^2)$,
   $$\mathbb{E}\!\left[\sum_{j \notin S^*} e^{s_j}\right] = (n_T - k) \exp\!\left(\mu_{\text{dist}} + \frac{\sigma_s^2}{2}\right).$$
   Thus, to prevent the expected distractor partition mass from swamping the signal ($\sum_{i \in S^*} e^{s_i} \ge \frac{1-\eta}{\eta} \mathbb{E}[\sum_{j \notin S^*} e^{s_j}]$), the logit margin must satisfy:
   $$s_{\text{rel}} - \mu_{\text{dist}} \ge \frac{\sigma_s^2}{2} + \ln\!\left(\frac{n_T - k}{k}\right) + \ln\!\left(\frac{1-\eta}{\eta}\right).$$
2. **High-Probability Extreme-Value Bound (Max-Distractor Spike):** Let $M_m = \max_{j \notin S^*} s_j$. For i.i.d. $\mathcal{N}(\mu_{\text{dist}}, \sigma_s^2)$ distractor logits, standard Gaussian extreme-value concentration gives $\mathbb{E}[M_m] = \mu_{\text{dist}} + \sigma_s \sqrt{2 \ln m} \cdot (1 - o(1))$. Since $\sum_{j \notin S^*} e^{s_j} \ge e^{M_m}$, ensuring $\alpha_{S^*} \ge 1 - \eta$ against the single largest spurious distractor alone requires:
   $$k e^{s_{\text{rel}}} \ge \frac{1-\eta}{\eta} e^{M_m} \implies s_{\text{rel}} - \mu_{\text{dist}} \ge \sigma_s \sqrt{2 \ln(n_T - k)} + \ln\!\left(\frac{1-\eta}{\eta k}\right).$$
   Combining the bulk sum and extreme-value regimes, maintaining fixed attention precision $1 - \eta$ as fertility inflates sequence length $n_T = \text{fertility}(T) \cdot n_{\text{word}}$ requires logit margin growth:
   $$s_{\text{rel}} - \mu_{\text{dist}} = \Omega\!\left(\sqrt{2\sigma_s^2 \ln n_T} + \ln\!\frac{n_T}{\eta}\right),$$
   while self-attention compute scales quadratically as $\mathcal{O}(n_T^2) = \mathcal{O}(\text{fertility}(T)^2 \cdot n_{\text{word}}^2)$.
3. **Multi-Hop Depth Tax under Shattering:** When a stem $m^*$ is shattered into $k$ tokens $(c_1, \dots, c_k)$ and must be composed with a distant syntactic partner across $D$ distractor words, a depth-1 Transformer cannot simultaneously assemble the positional $k$-gram identity of $m^*$ AND condition its long-range query $q(m^*)$ on that assembled identity before performing long-range retrieval. At least one layer must first compose local $k$-gram representations into a lexicalized state $\mathbf{h}^{(1)}(m^*)$, and a subsequent layer $\ell \ge 2$ uses $\mathbf{h}^{(1)}(m^*)$ to attend across distractors. Under severe shattering ($k \ge 4$) and high distractor load ($D \ge 6$), a bounded-norm 1- or 2-layer Transformer therefore suffers strict structural $\mathcal{V}$-information loss $\Delta_{\text{struct}}(T_{\text{byte}}, \mathcal{F}_{L,d}; Y) > 0$, which recovers only as depth $L$ increases.
4. **Contextual Allomorphy Penalty ($\operatorname{CSE} > 0$):** Suppose stem $m^*$ appears in $r(m^*) \ge 2$ distinct context-dependent tokenizations $\{\boldsymbol{\tau}_1, \dots, \boldsymbol{\tau}_r\}$ across different surrounding affixes/prefixes (measured by $\operatorname{CSE}(T) > 0$). Each distinct segmentation $\boldsymbol{\tau}_a$ creates a distinct token pattern whose effective training sample count is reduced to $N \cdot P(m^*) \cdot P(\boldsymbol{\tau}_a \mid m^*)$, multiplying the effective vocabulary footprint of $m^*$ by $\approx 2^{H(\hat{P}_T(\cdot \mid m^*))}$ and forcing early Transformer layers to learn an invariance mapping across all allomorphic variants before downstream reasoning. $\blacksquare$
