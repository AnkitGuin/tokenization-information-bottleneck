# Tokenization as a Computational Information Bottleneck (TIB)

Research codebase implementing **Usable $\mathcal{V}$-Information, Boundary Alignment, and Finite-Sample Complexity in Neural Language Models** — including formal proofs, the `SynthMorph-IB` controlled benchmark, 10 span-aligned tokenizers (including the novel unsupervised `IB-BPE` algorithm and Cognetta et al. 2024 adversarial counterexamples), intrinsic TIB diagnostics (`OMR`, `SSR`, `CSE`, `ESC_N`, `CLP`, `TAUE`), post-hoc calibrated Predictive $\mathcal{V}$-Information, exact prefix-free `BPB`, parameter-controlled RoPE/SwiGLU Transformers, and automated publication figure & LaTeX table generation.

---

## Repository Layout

- `docs/theory_proofs.md` — Complete mathematical proofs of Proposition 1, Theorem 1 ($\Omega(M^2)$ vs. $\mathcal{O}(M)$ sample-complexity separation under opaque cross-boundary merges), and Theorem 2 (fragmentation attention-dilution & multi-hop depth tax).
- `src/data/` — `SynthMorph-IB` generator with closed-form analytical Shannon mutual information (`compute_exact_shannon_mi()`) + 5 typologically diverse real NLP & symbolic tasks (`en_morphology`, `tr_morphology`, `de_compound`, `agreement_attract`, `arithmetic_carry`) with deterministic offline fallback.
- `src/tokenizers/` — 10 span-aligned tokenizers (`byte`, `oracle`, `bpe`, `wordpiece`, `unigram`, `opaque_bpe`, `cognetta_dup`, `cognetta_drop`, `lossy_bpe`, `ib_bpe`), all enforcing exact contiguous character spans and (for all 9 lossless tokenizers) 100% UTF-8 byte round-trip invertibility with zero `<UNK>`.
- `src/metrics/` — Baseline intrinsic metrics (Fertility, Compression Ratio, Zouhar Rényi Efficiency $E_{2.5}$, MorphScore / Boundary F1), TIB intrinsic metrics (`OMR`, `SSR`, `CSE`, `ESC_N`, `CLP`, `TAUE`), L-BFGS-B post-hoc calibrated Predictive $\mathcal{V}$-Information in bits with paired bootstrap 95% CIs, and exact prefix-free Bits-Per-Byte (`BPB`).
- `src/models/` & `src/training/` — Pre-LN RoPE SwiGLU Transformer with padding-masked attentive pooling, constant-parameter `RankFactorizedEmbedding`, Bag-of-Tokens & Layerwise Linear Probes, `ZeroTruncationCollator`, and raw-example / raw-byte budget-matched trainers.
- `configs/` — Declarative YAML experiment configurations for Smoke Test and Experiments 1–6.
- `scripts/` — CLI runners (`run_smoke_test.py`, `run_experiment.py`, `run_all_experiments.py`, `generate_paper_artifacts.py`).
- `tests/` — Automated pytest verification suite enforcing all theoretical and software invariants.

---

## Quickstart

### 1. Installation

```bash
pip install -e ".[dev]"
```

*(Requires Python $\ge 3.10$, PyTorch $\ge 2.2$, NumPy, SciPy, scikit-learn, PyYAML, Matplotlib, Seaborn, tqdm, pytest.)*

### 2. Run Full Automated Verification Suite (`pytest`)

```bash
python -m pytest -v
```

### 3. Run End-to-End Smoke Verification (<3 min on CPU)

Runs miniature versions of Experiments 1–6 across all 10 tokenizers, writes JSONL/CSV logs to `results_smoke/`, and renders all 5 publication figures (300 DPI PNG + vector PDF) and 2 booktabs LaTeX tables to `paper_artifacts_smoke/`:

```bash
python scripts/run_smoke_test.py
```

### 4. Run Individual Paper Experiments (Experiments 1–6)

```bash
python scripts/run_experiment.py --config configs/exp1_sample_complexity.yaml
python scripts/run_experiment.py --config configs/exp2_depth_fragmentation.yaml
python scripts/run_experiment.py --config configs/exp3_metric_benchmark.yaml
python scripts/run_experiment.py --config configs/exp4_vocab_phase_transition.yaml
python scripts/run_experiment.py --config configs/exp5_real_multilingual.yaml
python scripts/run_experiment.py --config configs/exp6_param_invariance.yaml
```

### 5. Run Full Experimental Suite with Resume Support & Regenerate Paper Artifacts

```bash
python scripts/run_all_experiments.py
```

Or regenerate figures and LaTeX tables directly from any completed results directory:

```bash
python scripts/generate_paper_artifacts.py --results-dir results --artifacts-dir paper_artifacts
```
