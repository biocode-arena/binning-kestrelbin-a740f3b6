# KestrelBin (v1.0.0)

**KestrelBin** is an original, multithreaded CPU metagenome contig binner written from scratch in pure C++17 with OpenMP and AVX2 runtime dispatch (`target_clones("default", "avx2")`), requiring zero external libraries (no zlib/htslib/LAPACK/Python runtime dependencies).

## Algorithm Overview

KestrelBin combines **self-supervised length-aware compositional metric learning**, **empirical-prior heteroscedastic coverage modeling**, **pure-C++ parallel BGZF/BAM paired-end scaffolding**, and **signed Bayesian correlation clustering with multi-stage refinement**.

### 1. Feature Extraction (`src/fasta_kmer.hpp`, `src/depth.hpp`)
- **Streaming Parallel FASTA + Canonical 4-mer Extraction**: Reads `contigs.fna` in 64 MiB sequence batches and processes contigs in parallel across OpenMP threads using a rolling 8-bit k-mer shift register mapped to the 136 canonical tetranucleotides (`N_K4 = 136`). Handles multi-line, wrapped, arbitrary-length unwrapped sequences, lowercase bases, and `N`/ambiguous base breaks. Exact `uint32_t` counts are stored for contigs `>= 500 bp` so merged clusters aggregate exact raw 4-mer counts without approximation.
- **Single-Pass Split-Contig Sampling**: During the same FASTA pass (without retaining raw DNA in memory), far-apart window pairs (`[0, w)` vs `[L - w, L)` for `L >= 8 kb`, plus `2 kb` end windows for `L >= 12 kb`, or `[0, L/2)` vs `[L/2, L)` for `3–8 kb`) are sampled deterministically (bounded at 40,000 pairs) to estimate empirical within-genome compositional covariance.
- **0th-Order GC-Normalized Hellinger Residuals**: For every canonical 4-mer, precomputed GC-content multiplicity tables yield the 0th-order Markov residual $r_k = \sqrt{\hat{p}_k} - \sqrt{p^{\text{GC}}_k}$, isolating GC-invariant species signatures (dinucleotide/tetranucleotide motif bias) from raw GC shifts.
- **Depth Parsing**: Parses MetaBAT2-style `depth.tsv` (`contigName`, `contigLen`, `totalAvgDepth`, per-sample mean and variance columns) cleanly for any sample count $S \ge 1$ (including single-BAM ablation inputs and contigs with zero depth), sanitizing missing/reordered rows and non-finite values.

### 2. Self-Supervised Compositional & Coverage Probabilistic Model (`src/model.hpp`, `src/linalg.hpp`)
- **Variance-Stabilized Hellinger 4-mer Representation**: Raw 4-mer counts are transformed via Dirichlet-smoothed Hellinger frequencies $h_k = \sqrt{(c_k + 0.25) / (\sum c + 0.25 \cdot 136)}$, eliminating the rare-k-mer log-variance explosion seen in standard CLR transforms on short extreme-GC contigs.
- **Self-Supervised Length-Aware PLDA**:
  - From trimmed (95th percentile) split-contig squared Hellinger differences, weighted 2×2 least-squares fits the within-genome variance scaling law $\tau(L) = c_0 + c_1 / L$ (separating finite-sample multinomial noise $c_1/L$ from intrinsic biological intra-genome heterogeneity $c_0$).
  - Normalized split-pair differences yield the empirical within-genome covariance $\Sigma_W$, regularized via adaptive Ledoit-Wolf shrinkage $\text{reg} = \text{clamp}(D / (D + 0.4 P), 0.12, 0.85)$ to stay well-conditioned even on small assemblies.
  - Length-weighted total covariance $\Sigma_T$ across core contigs is simultaneously diagonalized against $\Sigma_{W,\text{reg}}$ via cyclic Jacobi symmetric eigendecomposition (`linalg.hpp`), with a long-range chromosomal autocorrelation factor $\alpha_{\text{lr}} \ge 1.75$ (informed by the 103-dim de Bruijn flow-conservation subspace) to avoid mistaking intra-genome spatial correlation for between-genome signal.
  - Retaining positive-SNR axes ($\lambda_k > 0.12$, up to 80 dims) enables exact closed-form length-aware Probabilistic Linear Discriminant Analysis (PLDA) log-likelihood ratios $\text{LLR}_{\text{comp}}(i, j)$ in AVX2-vectorized float arithmetic.
- **Empirical-Prior Heteroscedastic Multi-Sample & Single-Sample Coverage Model**:
  - Per-sample depth is transformed as $y_{i,s} = \log(d_{i,s} + 0.5)$, with per-contig variance combining `depth.tsv` within-contig variance scaled by effective fragment count $L_i / 350$ and an adaptive systematic dispersion floor $\kappa_s = 0.08 + 0.02 \cdot \text{clamp}(\text{median}(v/d), 1, 5)$ capturing PCR/GC bias and `oriC/ter` replication gradients.
  - A fast $O(1)$-lookup 512-bin × 5-bandwidth 1D Gaussian KDE $\hat{p}_{\text{bg}, s}(y)$ models the empirical length-weighted depth distribution per sample (explicitly capturing the point mass at $d = 0$ in single-BAM coverage ablation). When both contigs are absent ($d \approx 0$), positive coverage evidence is capped ($\le 0.55$ nats) so zero-depth genomes are never falsely merged and separate purely by composition, while $(0, >0)$ mismatches incur full negative log-likelihood penalties.
  - Inter-sample correlation is measured via effective independent dimensionality $S_{\text{eff}} = S^2 / \sum_{a,b} R_{a,b}^2$ from the sample log-depth correlation matrix; $S_{\text{eff}}/S$ scales positive coverage evidence only (preserving full negative mismatch penalties across replicates).
- **Strain-Safe & Collision-Safe Mixture Capping**:
  - Both $\text{LLR}_{\text{comp}}$ and $\text{LLR}_{\text{cov}}$ pass through smooth Bayesian mixture caps $\text{soft\_cap}(x, C) = -\log(e^{-C} + e^{-x})$. Thus identical TNF on same-species strains saturates positively and is cleanly overridden by multi-sample coverage mismatches, while matching coverage on distinct species cannot override clear compositional disagreement.

### 3. Pure-C++ Parallel BGZF/BAM + `.bai` Paired-End Linkage (`src/bam_links.hpp`)
- When a valid `bams` manifest (or BAM directory) is supplied (not `-`), KestrelBin extracts high-confidence cross-contig paired-end links using a zero-dependency pure-C++17 table-driven RFC 1951 DEFLATE inflater with parallel OpenMP BGZF block decompression.
- Uses `.bai` linear/bin indexes (supporting both `.bam.bai` and `.bai` naming, 64-bit `fseeko`) to seek directly to contig ends (`[0, 1200]` and `[L - 1200, L]`) and skip interiors of contigs `> 48 kb`, subject to an adaptive compressed-byte budget (`2.5 GiB` for single-BAM, `1.5 GiB` for multi-BAM) so BAM scanning stays bounded to a few seconds even on tens of gigabytes of alignments.
- Applies strict anti-chimera filtering: paired, both mates mapped, primary/non-duplicate/non-supplementary, `MAPQ >= 20`, both mates within 1,200 bp of contig ends, `>= 2` independent read pairs, and contig-end branching-hub repeat suppression (dropping repeat ends with out-degree `>= 3` lacking a `>= 80%` dominant partner).

### 4. Scalable Signed Candidate Graph & 4-Phase Clustering (`src/ann.hpp`, `src/cluster.hpp`)
- **Contig Length Handling**: Core clustering uses contigs `>= L_core` (default `2000 bp`, adapting down to `1500 bp` or `1000 bp` if an assembly is heavily fragmented). Contigs `>= 1000 bp` (and PE-linked contigs `>= 500 bp`) are subsequently recovered via precision recruitment against fixed multi-megabase bin centroids.
- **Hybrid Exact / Scalable Candidate Search**: Uses exact all-pairs when $N_{\text{core}} \le 5{,}000$, and 16 parallel multi-view Random Projection Trees (10 joint + 6 coverage-focused in multi-sample or composition-focused in single-sample) followed by 2 rounds of parallel NN-Descent refinement for larger assemblies, plus direct injection of all BAM PE links.
- **Signed Bayesian Edge Graph**: Candidate pairs are evaluated with exact calibrated PLDA + coverage + PE LLR. Compatible pairs above the genome-count-scaled prior $\beta_{\text{edge}} \propto \log(\max(5, L_{\text{tot}}/3\text{ Mb}))$ receive length-weighted positive edges; clearly contradictory neighbors receive negative repulsion edges (suppressed for composition-only disagreement when multi-sample coverage strongly agrees, protecting eukaryotic isochores and genomic islands).
- **Phase A — Signed Length-Weighted CPM Leiden**: Multi-level Leiden clustering with refinement on the signed Constant Potts Model ($\gamma = 0.025$ multi-sample, $0.035$ single-sample) keeps large fragmented genomes (hundreds to thousands of contigs) intact while repulsion walls prevent bridging between close species and strains.
- **Phase B — Conductance- & Isochore-Aware Bayesian Merging**: Recomputes exact summed 4-mer PLDA centroids, empirical within-cluster composition dispersion (`comp_disp`), robust length-weighted median depths, and signed cross-cluster conductance $\phi(A, B) = (e^+ - e^-) / \min(D^+_A, D^+_B)$. Greedily merges compatible cluster pairs (sub-quadratic RP-tree candidate search if $> 6{,}000$ clusters), including a multi-sample isochore-aware merge rule (requiring tight multi-sample coverage match `max_z2 < 3.0`, `mean_z2 < 1.5`, and ultra-tight GC-normalized 4-mer signature `d_gcn < 0.045`) that reunites GC-shifted eukaryotic chromosomes without merging distinct species or strains.
- **Phase C — 3-Gate True Bimodality Split Verification**: Tests large clusters (`>= 500 kb`, `>= 12` contigs) via 2-means in depth and PLDA space, splitting only if all three gates hold: a genuine Fisher-axis density valley (`valley_ratio < 0.25`) + per-contig Ashman's $D > 3.5$, low positive graph conductance (`phi < 0.08`, bypassed only for overwhelming depth valleys `valley_ratio < 0.12 && D > 4.5 && max_z2 > 16`), and sparse BAM PE bridging (`< 6` pairs).
- **Phase C.5 & D — Boundary Polishing, Recruitment & Emission**: Polishes short (`< 15 kb`) misplaced core contigs, filters heterogeneous low-cohesion clumps before recruitment, and recruits unbinned contigs (`>= 1000 bp`, or `>= 500 bp` if PE-linked) using strict LLR + rival-margin checks plus exclusive physical BAM PE-scaffolded rescue (`>= 4` pairs, `>= 85%` into one bin) for integrated genomic islands and intra-genome repeats. Emits bins `>= 200 kb` (with graceful lower fallback only on tiny assemblies).

## Research References

1. Kang, D. D. et al. (2019). *MetaBAT 2: an adaptive binning algorithm for robust and efficient genome reconstruction from metagenome assemblies.* PeerJ 7:e7359. (Adaptive sample-count balancing of composition and depth; MetaBAT2 depth table format.)
2. Nissen, J. N. et al. (2021). *Improved metagenome binning and assembly using deep variational autoencoders (VAMB).* Nature Biotechnology 39:555–560. (De Bruijn flow-conservation effective rank of canonical tetranucleotides; co-abundance + TNF joint modeling.)
3. Pan, S., Zhao, X.-M., & Coelho, L. P. (2023). *SemiBin2: self-supervised contrastive learning leads to better MAGs for short- and long-read sequencing.* Bioinformatics 39(Suppl 1):i21–i29. (Self-supervised must-link generation via contig splitting for within-genome variance learning.)
4. Ioffe, S. (2006) & Prince, S. J. D., Elder, J. H. (2007). *Probabilistic Linear Discriminant Analysis (PLDA).* ECCV / ICCV. (Closed-form Bayesian log-likelihood ratio in simultaneously diagonalized within/between-class covariance space.)
5. Karlin, S. & Burge, C. (1995). *Dinucleotide relative abundance extremes: a genomic signature.* Trends in Genetics 11(7):283–290. (0th-order GC-normalized oligonucleotide genomic signature invariance across isochores.)
6. Traag, V. A., Waltman, L., & van Eck, N. J. (2019). *From Louvain to Leiden: guaranteeing well-connected communities.* Scientific Reports 9:5233. (Constant Potts Model community detection and refinement.)
7. Dong, W., Moses, C., & Li, K. (2011). *Efficient k-nearest neighbor graph construction for generic similarity measures (NN-Descent).* WWW 2011. (Sub-linear scalable neighbor graph refinement.)
8. Bushnell, B. & Villada, J. C. (2026). *QuickBin / BBTools metagenome binning.* bioRxiv. (High-throughput CPU architectural principles and paired-end edge utilization.)
9. Deutsch, P. (1996). *DEFLATE Compressed Data Format Specification version 1.3 (RFC 1951)* and SAM/BAM/BGZF/BAI v1 Specification (SAMtools/hts-specs).

## Build and Run Commands

```sh
# Build (offline, compiles binner/kestrelbin inside binner/)
./binner/build.sh

# Run
./binner/run.sh <contigs.fna> <depth.tsv> <bams_manifest|-> <out.tsv> <threads>

# Official development self-scoring on ../dev/mini/
./binner/run.sh ../dev/mini/contigs.fna ../dev/mini/depth.tsv ../dev/mini/bams out_mini.tsv 8
python3 - <<'PY'
import runpy
from pathlib import Path
score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("out_mini.tsv"), dev, None))
PY
```

## Development Measurements (Fresh-Copy Build, 8 Threads, AMD EPYC 7543)

All benchmarks below were executed using a clean fresh copy of `binner/` built offline via `build.sh` and scored with `../score.py` at 8 threads:

| Benchmark | Description | HQ / Genomes | HQ/G | Med | Low | Chim | ARI_bp | Over% | Miss% | Wall Time | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mini_4bam` | Supplied `../dev/mini/` (4 BAMs, 187 contigs, 9.7 Mb) | 6 / 6 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 0.81% | 0.27s | 60.4 MiB |
| `mini_1bam_S1` | Single-BAM ablation (`S1.bam`) of `../dev/mini/` | 6 / 6 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 0.97% | 0.13s | 45.5 MiB |
| `mini_1bam_S2` | Single-BAM ablation (`S2.bam`) of `../dev/mini/` | 6 / 6 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 1.69% | 0.14s | 56.3 MiB |
| `mini_1bam_S3` | Single-BAM ablation (`S3.bam`) of `../dev/mini/` | 6 / 6 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 1.53% | 0.13s | 46.7 MiB |
| `mini_1bam_S4` | Single-BAM ablation (`S4.bam`) of `../dev/mini/` | 6 / 6 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 1.10% | 0.13s | 49.3 MiB |
| `mini_1s_zero3` | Single-sample ablation, 3/6 genomes at 0 depth | 6 / 6 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 1.76% | 0.07s | 19.1 MiB |
| `mini_1s_zero_pmar` | Single-sample ablation, both *P. marinus* strains at 0 depth | 6 / 6 | 1.0000 | 0 | 0 | 0 | 0.9997 | 0.01% | 1.76% | 0.06s | 19.0 MiB |
| `mini_1s_allzero` | Pure composition only (all genomes 0 depth) | 6 / 6 | 1.0000 | 0 | 0 | 0 | 0.9997 | 0.01% | 1.91% | 0.07s | 19.0 MiB |
| `frag_mini_4s` | Real `dev/mini` DNA chopped into 2,941 1.2–8 kb contigs (4s) | 6 / 6 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 3.46% | 0.20s | 31.6 MiB |
| `frag_mini_1s` | Fragmented `dev/mini` (1 sample only, no BAMs) | 6 / 6 | 1.0000 | 0 | 0 | 0 | 0.9795 | 0.82% | 4.15% | 0.17s | 32.4 MiB |
| `frag_mini_1s_zero2` | Fragmented `dev/mini` (1 sample, 2 genomes at 0 depth) | 6 / 6 | 1.0000 | 0 | 0 | 0 | 0.9801 | 0.81% | 3.67% | 0.17s | 32.3 MiB |
| `syn_100g_4s` | Synthetic 103 scored + 300 bg genomes (63k contigs, 374 Mb, 4s) | 103 / 103 | 1.0000 | 0 | 4 | 0 | 0.9995 | 0.00% | 0.23% | 1.12s | 272.7 MiB |
| `syn_100g_1s` | Single-sample ablation of `syn_100g` (25% 0-depth) | 103 / 103 | 1.0000 | 0 | 5 | 0 | 0.9994 | 0.04% | 0.20% | 1.06s | 270.0 MiB |
| `hard_100g_4s` | Hard fragmented 102 scored + 400 bg (121k contigs, 416 Mb, 4s) | 102 / 102 | 1.0000 | 0 | 9 | 1 | 0.9950 | 0.02% | 0.96% | 1.81s | 450.4 MiB |
| `hard_100g_1s` | Single-sample ablation of `hard_100g` (no BAMs) | 98 / 102 | 0.9608 | 2 | 21 | 17 | 0.9884 | 1.99% | 2.60% | 1.74s | 451.2 MiB |
| `adv_strains_4s` | 12 ultra-tight identical-TNF strain pairs (subtle 1.7–2.1x depth diff) | 24 / 24 | 1.0000 | 0 | 0 | 0 | 0.9997 | 0.01% | 0.80% | 0.22s | 83.5 MiB |
| `adv_euk_isochores` | 20 prokaryotes + 5 15 Mb multi-isochore eukaryotes (+/-3.5% GC) | 25 / 25 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 0.82% | 0.47s | 122.9 MiB |
| `adv_lowdepth_4s` | 50 genomes spanning 0.6x–1,500x (12x PCR overdispersion) | 50 / 50 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 0.41% | 0.44s | 108.2 MiB |
| `adv_6sample_corr` | 60 genomes (incl. 10 tight strains), 6 correlated replicate samples | 60 / 60 | 1.0000 | 0 | 0 | 0 | 0.9999 | 0.01% | 0.56% | 0.54s | 132.0 MiB |
| `adv_extreme_real_4s` | +/-22% PTR + GC-coverage bias + 3.5x overdisp + HGT + 250 bg (4s) | 97 / 97 | 1.0000 | 0 | 16 | 11 | 0.9993 | 0.02% | 0.64% | 1.47s | 354.8 MiB |
| `adv_extreme_real_1s` | Single-sample ablation of `adv_extreme_real` (no BAMs) | 93 / 97 | 0.9588 | 2 | 14 | 29 | 0.9908 | 1.77% | 1.52% | 1.38s | 352.2 MiB |
| `edge_cases` | 1.5 Mb unwrapped chr, N-runs, NaN/inf/missing/shuffled depth | 3 / 3 | 1.0000 | 0 | 0 | 0 | 1.0000 | 0.00% | 2.58% | 0.06s | 12.2 MiB |
| `scale_4gb_1M_1000g` | 1,000 genomes (850 Prok + 140 Strain + 10 Euk), 1.18M contigs, 4.03 Gb | 1000 / 1000 | 1.0000 | 0 | 0 | 0 | 0.9986 | 0.08% | 0.73% | 17.75s | 3792.2 MiB |

Thread scaling on `hard_100g_4s` (121k contigs, 416 Mb): 1 thread = 6.59s, 4 threads = 2.45s, 8 threads = 1.69s, with identical `102/102` HQ bins (`ARI = 0.9953`) across all thread counts.

## Measured Tradeoffs and Known Limits

1. **Single-sample identical-TNF strains with matching single-sample depth**: Without differential multi-sample coverage, two strains with >99% identical TNF and near-identical depth in the single retained sample cannot be separated from composition + 1D depth alone (observed on 1–4 of 24 synthetic tight strains in `hard_100g_1s` and `adv_extreme_real_1s` without BAMs); when BAMs are present, paired-end scaffolding helps preserve strain scaffolds.
2. **Spiked unlabeled background in single-sample mode**: In heavily crowded single-sample spiked assemblies with hundreds of low-depth background species, small heterogeneous background clusters can occasionally absorb a few stray contigs from scored genomes (seen as small chimeric scored-subset bins in `hard_100g_1s` and `adv_extreme_real_1s` even while `ARI_bp >= 0.989` and `HQ >= 95.9%`).
3. **BAM reading budget on terabase-scale BAMs**: To guarantee fast CPU runtimes on 4.1 Gb multi-sample datasets (which may ship tens of gigabytes of BAMs), BAM PE-link extraction caps compressed reading at 1.5 GiB across multi-BAM sets (2.5 GiB for single-BAM), relying on `.bai` contig-end seeking to maximize coverage within budget. If multi-sample BAMs vastly exceed this cap, only a subset of contig ends are scanned and multi-sample coverage + PLDA carry the binning.
4. **No external marker-gene databases**: KestrelBin is intentionally reference-free and domain-agnostic (supporting bacteria, archaea, and eukaryotes uniformly without hardcoded bacterial genome-size caps or marker sets). Extremely fragmented assemblies dominated by `< 1 kb` contigs or ultra-small viral genomes `< 200 kb` alongside cellular genomes will leave very short unlinked contigs unbinned.
