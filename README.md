# ModBERT: a DNA modification and genetic variant-aware DNA large language model

ModBERT is a human DNA language model built on a five-letter probabilistic genome representation in which each position is a distribution over A, C, G, T, M (5mC).

Most DNA language models (DNABERT-2, Nucleotide Transformer, HyenaDNA) are pretrained on reference genomes alone, so they cannot represent two sources of variation directly tied to regulatory differences between individuals: genetic variants and DNA methylation. Long-read sequencing measures both from the same native molecules. ModBERT consumes that joint readout directly: every input is a probability matrix rather than a token string, so allele frequencies and CpG methylation fractions are part of the sequence the model reads.

Two stages use the same representation:

- **Pretraining** encodes *population-level* statistics — allele frequencies and donor-averaged CpG methylation from 242 individuals in the 1000 Genomes Long-Read Sequencing Consortium (1KGP-LRSC) — and learns them with a soft-target masked language modeling objective over 30M 512-bp sequences.
- **Probabilistic fine-tuning** swaps in *one individual's* genotype (one-hot if homozygous, split 50/50 if heterozygous) and that individual's methylation fraction at each CpG, so a fine-tuned model makes person-specific predictions from a single assay.

## What the model does

| Task | Setup |
| --- | --- |
| Histone ChIP-seq peak classification | 11 marks in GM12878, 1,001-bp windows |
| TF ChIP-seq peak classification | 69 TFs in GM12878, 101-bp windows | 
| TF methylation sensitivity | In silico full methylation vs demethylation | 
| ATAC-seq accessibility | 27 LCL donors, 201-bp windows |
| Variant effect | ISM at lead caQTLs | 

## Input representation

Every sequence is an `(L, 10)` float matrix. Channel order is fixed throughout the codebase:

| Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Token | `[UNK]` | `[CLS]` | `[SEP]` | `[PAD]` | `[MASK]` | A | C | G | T | M |

Conventions the scripts assume:

- Rows sum to 1 over the five base channels. At a CpG site the C probability is split between `C` and `M` by the methylated-read fraction; if a CpG site is also a variant, `C` and `M` are rescaled multiplicatively so the row still sums to 1.
- Methylation ablation means moving the `M` probability back onto `C`, never zeroing the row.
- Coordinates are 0-based, end-exclusive, GRCh38, autosomes only.
- Splits are by chromosome: test on chr5, chr10, chr14, chr18, chr20, chr22; validate on chr6 and chr21.

## Repository layout

```
model/              model definition and config; weights land here (see below)
preprocessing/   build fine-tuning splits as (L,10) matrices from peak BEDs + VCF + bedMethyl
finetuning/      fine-tune ModBERT, and train ab initio baselines, on those splits
zero_shot/       genomic-element embedding analysis and the simulated methylation gradient
download_weights.sh fetch and verify the pretrained checkpoints from the GitHub release
requirements.txt pinned environment (CUDA 12 / Linux x86_64)
```
### Pretrained weights
 
The weights are attached to the [latest release](https://github.com/ay-lab/ModBERT/releases):
 
```bash
./download_weights.sh                # both checkpoints, newest release
./download_weights.sh v1.0           # both checkpoints, specific release
./download_weights.sh latest modbert # just the main one
```
 
The script reads the repository name from your `git remote`, so a fork needs no edits.
 
This fetches `model.safetensors` into `model/` (ModBERT) and `model_no_5mC/` (the ablation pretrained without 5mC), verifies both against the release's `SHA256SUMS`, and copies the shared config and model definition into the second directory. To do it by hand:
 
```bash
curl -fL -o model/model.safetensors \
  https://github.com/ay-lab/ModBERT/releases/latest/download/modbert.safetensors
```
 
Then either directory loads directly:
 
```python
from transformers import AutoModelForMaskedLM
model = AutoModelForMaskedLM.from_pretrained("model", trust_remote_code=True)
```
 
and the same path can be passed to `finetuning/TF_train_test.py --model_name_or_path model/`.

## Environment Setup

### Requirements

- Python 3.12
- Linux x86_64
- NVIDIA GPU with a CUDA 12 compatible driver (for GPU-accelerated PyTorch)

The pinned dependencies include CUDA 12 libraries and `triton`, which are only available for Linux x86_64. They will not install on macOS or Windows. CPU-only use requires a different PyTorch build (see the troubleshooting section below).

### Installation

1. Create and activate a conda environment:

   ```bash
   conda create -n modbert python=3.12 -y
   conda activate modbert
   ```

2. Install the pinned dependencies:

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Verify the installation:

   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   The output should show `2.5.1` and `True` on a machine with a working GPU.

### Additional tools for downstream analyses

```bash
conda install -c bioconda -c conda-forge bedtools pybedtools   # preprocessing/, zero_shot/define_genomic_boundaries.py
pip install umap-learn                                          # UMAP projections of layer embeddings
```

`pybedtools` requires the `bedtools` binary on `PATH`. `pysam` (already pinned) requires the VCF to be bgzipped and tabix-indexed, and the FASTA to be `.fai`-indexed.

### Troubleshooting

- **`No matching distribution found` for `nvidia-*` or `triton`:** You are on a platform these packages don't support. Use a Linux x86_64 machine, or remove the `nvidia-*` and `triton` lines and install PyTorch separately from the [PyTorch install page](https://pytorch.org/get-started/locally/) for your platform.
- **`ModuleNotFoundError: No module named 'pybedtools'`:** install it from conda-forge as shown above; it is intentionally absent from the pinned pip requirements because it needs the `bedtools` binary.

## Input data

| Input | Source |
| --- | --- |
| 1KGP-LRSC ONT BAM/VCF (242 LCL samples, R10) | https://s3.amazonaws.com/1000g-ont/index.html |
| GM12878 (HG001) ONT BAM/VCF | `s3://ont-open-data/giab_2025.01/` (Genome in a Bottle, Jan 2025 release) |
| Histone and TF ChIP-seq peaks | ENCODE; accessions in Supplementary Tables 1–2 |
| ATAC-seq (27 donors) | ENA accession ERP110508 (Kumasaka et al. 2019); processed with https://github.com/ay-lab/ATACProc |
| Gene annotation | Ensembl release 116, GRCh38 |
| Blacklist | ENCODE hg38-blacklist.v2 |
| Methylation-aware motif models | https://doi.org/10.5281/zenodo.3723984 (Grau et al. 2023) |

Methylation is quantified with ONT Modkit v0.5.0:

```bash
modkit pileup --cpg --ignore h --combine-strands sample.bam sample_cpg.bed
```

The preprocessing scripts expect the resulting bedMethyl files split per chromosome and named `merged_{chrom}_cpg.bed` (either `merged_chr1_cpg.bed` or `merged_1_cpg.bed`), with percent methylation in column 11 (0-based index 10).

## Usage

### 1. Build fine-tuning splits

Two negative-set strategies are provided. GC-content matching is the main-text setting; dinucleotide matching is the stricter control that also constrains CpG frequency, used for Supplementary Figures 1–2.

**GC-content matched negatives:**

```bash
python preprocessing/TF_finetuning_splits_gc_matched_neg.py \
  --fasta GRCh38.fa \
  --vcf GM12878.vcf.gz \
  --bedmethyl_dir /path/to/bedmethyl \
  --bed_list peaks/CTCF.bed.gz peaks/SPI1.bed.gz \
  --blacklist hg38-blacklist.v2.bed.gz \
  --seq_len 101 \
  --out_dir splits/gc_matched
```

Negatives are sampled without replacement from windows that overlap no peak (original extent or centered window) and no blacklist region, contain no non-ACGT bases, and fall within `--max_gc_diff` (default 0.01) of their positive. A positive with no match left in the pool is dropped, so the 1:1 balance holds.

**Dinucleotide-frequency matched negatives:**

```bash
python preprocessing/TF_finetuning_splits_dinucleotide_neg.py \
  --fasta GRCh38.fa \
  --vcf GM12878.vcf.gz \
  --bedmethyl_dir /path/to/bedmethyl \
  --bed_list peaks/CTCF.bed.gz \
  --seq_len 101 \
  --dinuc_tol 0.01 \
  --cpg_tol 0.003 \
  --out_dir splits/dinuc_matched
```

Each positive is matched to a pool window whose 16 dinucleotide frequencies are all within `--dinuc_tol` (L∞ distance), optionally tightened by `--gc_content_tol` and `--cpg_tol`. Matching runs hardest-positive-first; without `--strict_dinuc`, a positive with no in-tolerance window falls back to the nearest unused window and is flagged `within_tol=False`. Pairs whose CpG frequency differs by more than `--max_pair_cpg_diff` or GC content by more than `--max_pair_gc_diff` are dropped entirely.

Both write `train.npz`, `dev.npz` and `test.npz` per TF with `X: (N, L, 10)` and `y: (N,)`. The dinucleotide script additionally stores `coord_chrom`, `coord_start`, `coord_end`, `pair_idx`, `dinuc_dist`, `gc_content_diff`, `cpg_diff` and `within_tol`, which let you audit match quality and trace predictions back to the genome. The GC-matched script does not store coordinates, so downstream prediction CSVs fall back to row indices.

### 2. Fine-tune ModBERT

```bash
python finetuning/TF_train_test.py \
  --model_name_or_path /path/to/pretrained_modbert \
  --tf_dir splits/gc_matched/CTCF \
  --output_dir runs/CTCF \
  --learning_rate 3e-5 \
  --per_device_train_batch_size 32 \
  --num_train_epochs 10
```

Full-parameter fine-tuning: the encoder is updated jointly with a linear classification head on mean-pooled nucleotide embeddings. The dev set is evaluated each epoch, training stops after 3 epochs without improvement, and the best-on-dev checkpoint is restored before the test pass. Outputs: `val_predictions.csv`, `test_predictions.csv` (coordinate, observed label, predicted label, P(peak)) and `test_eval_results.json` with accuracy, F1, MCC, AUROC and AUPRC.

`--model_name_or_path` defaults to `facebook/opt-125m`, which is a placeholder — always pass a real checkpoint.

### 3. Train ab initio baselines

```bash
python finetuning/TF_baseline_models_train_test.py \
  --model_type cnn \
  --tf_dir splits/gc_matched/CTCF \
  --output_dir runs/CTCF_cnn
```

`--model_type` is one of `cnn`, `lstm`, `rnn`, `gru`. The recurrent models are bidirectional, 2 layers, hidden dim 128, max-pooled to 256 dims and passed to a (256, 64, 2) head. The CNN uses two convolutional layers (128, 256 channels, kernel 7, stride 1, padding 3) into the same head.

### 4. Zero-shot analyses

Genomic element embeddings:

```bash
python zero_shot/define_genomic_boundaries.py \
  --gtf Homo_sapiens.GRCh38.116.gtf.gz \
  --chrom_sizes hg38.chrom.sizes \
  --output annotations/disjoint_elements.bed

python zero_shot/sample_random_intervals.py \
  --bed annotations/disjoint_elements.bed \
  --num_samples 5000 --seq_len 510 \
  --output sampled_intervals.csv

python zero_shot/sample_probability_matrices.py \
  --intervals sampled_intervals.csv \
  --sm_root /path/to/sm_510 \
  --output sampled_matrices.npz

python zero_shot/extract_embeddings.py \
  --model_dir /path/to/pretrained_modbert \
  --npz_data sampled_matrices.npz \
  --layer 12 \
  --output layer12_embeddings.npz
```

Elements are made disjoint by the priority CDS > 5'UTR > 3'UTR > Intron > Intergenic, so no sampled window belongs to two classes. Sequence embeddings are mean-pooled hidden states; the paper projects them with UMAP (cosine metric, 15 neighbours, min_dist 0.1).

Simulated methylation gradient:

```bash
python zero_shot/methylation_gradient_experiment_fixed_cpg_density.py \
  --model_dir /path/to/pretrained_modbert \
  --data_dir /path/to/sm_510 \
  --samples 1000 --min_cpg 30 --max_cpg 30 \
  --output_prefix methylation_gradient
```

This holds CpG count fixed across sampled sequences, sets every CpG uniformly to 0/20/40/60/80/100% methylation, and emits per-layer embeddings for the cosine-similarity trajectories.

## Citation

```bibtex
@article{bolzan2026modbert,
  title   = {ModBERT: a DNA modification and genetic variant-aware DNA large language model},
  author  = {Bolzan, Dante and Davuluri, Ramana V. and Mahony, Shaun and Ay, Ferhat},
  journal = {bioRxiv},
  year    = {2026},
  month   = nov,
  doi     = {10.64898/2026.11.12.766258},
  url     = {https://www.biorxiv.org/content/10.64898/2026.11.12.766258v1},
  note    = {Preprint}
}
```
