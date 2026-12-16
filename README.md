# 16SeqAI

16SeqAI trains PyTorch models to classify 16S rRNA sequences by taxonomy. It reads labeled FASTA records, prepares variable-length sequences, and supports training and saving taxonomy classifiers.

## Usage

From the `src` directory:

```bash
python3 main.py train
```

This indexes the default SILVA FASTA dataset and prompts to download it if it is missing.

Train with custom settings:

```bash
python3 main.py train \
  --fasta ./data/SILVA_144_SSURef_NR99_tax_silva_trunc.fasta \
  --rank 2 \
  --epochs 10 \
  --output models/16s_classifier.pt
```

Run inference with a trained checkpoint:

```bash
python3 main.py predict \
  --fasta /path/to/sequences.fasta \
  --model models/16s_classifier.pt \
  --output predictions.tsv
```

## Train arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--fasta` | SILVA FASTA in `src/data/` | FASTA file used for training |
| `--output` | `models/16s_classifier.pt` | Where to save the trained model |
| `--rank` | `2` | Zero-based taxonomy field in each FASTA header |
| `--min-class-size` | `10` | Minimum records required per taxonomy class |
| `--max-records` | None | Maximum records to index |
| `--validation-fraction` | `0.1` | Fraction of records held out for validation |
| `--epochs` | `10` | Number of training epochs |
| `--batch-size` | `64` | Records per training batch |
| `--learning-rate` | `0.001` | AdamW learning rate |
| `--workers` | `0` | DataLoader worker processes |    
| `--seed` | `42` | Random seed for splitting records |
| `--cpu` | Disabled | Force training on the CPU |

## Predict arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--fasta` | Required | FASTA file containing sequences to classify |
| `--model` | None | Trained model checkpoint |
| `--output` | `predictions.tsv` | Output TSV file |
| `--batch-size` | `64` | Records per prediction batch |