import argparse
from pathlib import Path
from helpers import IndexFasta, IndexedFastaDataset, SplitIndices, CollateBatch, IterFastaRecords, GetTaxonomyLabel
from models import BuildFullVariableLengthModel
from grab_dataset import DownloadDataset

DEFAULT_FASTA = Path(__file__).resolve().parents[1] / "data" / "SILVA_144_SSURef_NR99_tax_silva_trunc.fasta"
ALPHABET = "ACGTUNRYKMSWBDHV.-"
UNKNOWN_TOKEN = "N"
DATA_DIR = "./data"

def BuildParser():
    parser = argparse.ArgumentParser(description="Train and run 16S rRNA sequence classifiers")
    commands = parser.add_subparsers(dest="command", required=True)
    
    training = commands.add_parser("train", help="Train a taxonomy classifier from labeled FASTA records")
    training.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    training.add_argument("--training-data", type=Path)
    training.add_argument("--output", type=Path, default=Path("models/16s_classifier.pt"))
    training.add_argument("--rank", type=int, default=2, help="Zero-based taxonomy field (2 is typically phylum).")
    training.add_argument("--min-class-size", type=int, default=10)
    training.add_argument("--model-type", type=int, help="Model type (0 for full variable length, 1 for fixed length V3-V4, 2 for fixted length V1-V3).")
    training.add_argument("--max-records", type=int)
    training.add_argument("--validation-fraction", type=float, default=0.1)
    training.add_argument("--epochs", type=int, default=10)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--learning-rate", type=float, default=0.001)
    training.add_argument("--workers", type=int, default=0)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--cpu", action="store_true")
    training.set_defaults(handler=Train) # train should point to a training function

    prediction = commands.add_parser("predict", help="Predict taxonomy labels for FASTA records.")
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--fasta", type=Path, required=True)
    prediction.add_argument("--output", type=Path, default=Path("predictions.tsv"))
    prediction.add_argument("--batch-size", type=int, default=64)
    prediction.set_defaults(handler=Predict) # predict should point to a prediction function
    return parser

def ValidateArgs(arg_parser_obj):
    if hasattr(arg_parser_obj, "--batch-size") and arg_parser_obj.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    if not Path(f"{DATA_DIR}/SILVA_144_SSURef_NR99_tax_silva_trunc.fasta.gz").is_file() and not hasattr(arg_parser_obj, "--traing-data"):
        user_input = input("Training data not found. Would you like to download it (install size about 1.4GB's)? (y/n): ")
        if (user_input == "y"):
            arg_parser_obj.training_data = DownloadDataset(arg_parser_obj.model_type, DATA_DIR)
        else:
            SystemExit("No training data provided or available.")
    #if hasattr(arg_parser_obj, "--training-data"): check if path leads to a .fasta file
    
def CollateExamples(examples):
    import torch
    return CollateBatch(torch, examples)

def Train(args):
    try:
        import torch
        from torch.utils.data import DataLoader, Subset
    except ImportError as exc:
        raise SystemExit("PyTorch is required. Install dependencies with: pip install -r requirements.txt") from exc

    offsets, labels, counts = IndexFasta(args.fasta, args.rank, args.max_records)
    retained_labels = sorted(label for label, count in counts.items() if count >= args.min_class_size)
    retained = set(retained_labels)
    selected_offsets = [offset for offset, label in zip(offsets, labels) if label in retained]
    selected_labels = [label for label in labels if label in retained]
    if len(retained_labels) < 2:
        raise SystemExit("Training needs at least two taxonomy labels that meet --min-class-size.")

    label_to_id = {label: index for index, label in enumerate(retained_labels)}
    dataset = IndexedFastaDataset(args.fasta, selected_offsets, selected_labels, label_to_id)
    training_indices, validation_indices = SplitIndices(selected_labels, args.validation_fraction, args.seed)
    if not validation_indices:
        raise SystemExit("No validation records are available; add more records or lower --min-class-size.")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Indexed {len(offsets):,} records; using {len(dataset):,} across {len(retained_labels):,} labels.")
    print(f"Training on {device}; rank {args.rank}, validation records {len(validation_indices):,}.")

    training_loader = DataLoader(
        Subset(dataset, training_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=CollateExamples,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=CollateExamples,
    )

    if args.model_type == 0:
        model = BuildFullVariableLengthModel(torch, len(label_to_id)).to(device)
    elif args.model_type == 1:
        model = PartialLengthModel(torch, len(label_to_id)).to(device) # V1-V3
    elif args.model_type == 2:
        model = PartialLengthModel(torch, len(label_to_id)).to(device) # V3-V4
    else:
        raise SystemExit("Invalid --model-type. Must be 0, 1, or 2.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_function = torch.nn.CrossEntropyLoss()
    for epoch in range(1, args.epochs + 1):
        model.train()
        training_loss = 0.0
        for sequences, lengths, target_ids in training_loader:
            sequences = sequences.to(device)
            lengths = lengths.to(device)
            target_ids = target_ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(sequences, lengths)
            loss = loss_function(logits, target_ids)
            loss.backward()
            optimizer.step()
            training_loss += loss.item() * len(target_ids)

        model.eval()
        correct = 0
        with torch.no_grad():
            for sequences, lengths, target_ids in validation_loader:
                logits = model(sequences.to(device), lengths.to(device))
                correct += (logits.argmax(dim=1).cpu() == target_ids).sum().item()
        average_loss = training_loss / len(training_indices)
        accuracy = correct / len(validation_indices)
        print(f"Epoch {epoch}/{args.epochs}: train_loss={average_loss:.4f} validation_accuracy={accuracy:.4f}")

    checkpoint_path = Path(args.output)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "label_to_id": label_to_id,
            "rank": args.rank,
            "alphabet": ALPHABET,
        },
        checkpoint_path,
    )
    print(f"Saved model to {checkpoint_path}")

def Predict(args):
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is required. Install dependencies with: pip install -r requirements.txt") from exc

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    label_to_id = checkpoint["label_to_id"]
    id_to_label = [None] * len(label_to_id)
    for label, label_id in label_to_id.items():
        id_to_label[label_id] = label
    model = BuildFullVariableLengthModel(torch, len(label_to_id)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    token_ids = {base: index + 1 for index, base in enumerate(ALPHABET)}
    unknown_id = token_ids[UNKNOWN_TOKEN]
    records = iter_fasta_records(args.fasta)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file, delimiter="\t")
        writer.writerow(("sequence_id", "predicted_taxon", "confidence"))
        while True:
            batch = []
            for _ in range(args.batch_size):
                try:
                    header, sequence = next(records)
                except StopIteration:
                    break
                sequence = sequence.upper().replace("U", "T")
                encoded = [token_ids.get(base, unknown_id) for base in sequence]
                batch.append((header.split(maxsplit=1)[0], torch.tensor(encoded, dtype=torch.long)))
            if not batch:
                break
            sequences = [item[1] for item in batch]
            lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
            padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0).to(device)
            with torch.no_grad():
                probabilities = torch.softmax(model(padded, lengths.to(device)), dim=1)
                confidence, predicted_ids = probabilities.max(dim=1)
            for item, label_id, score in zip(batch, predicted_ids.cpu().tolist(), confidence.cpu().tolist()):
                writer.writerow((item[0], id_to_label[label_id], f"{score:.6f}"))
    print(f"Wrote predictions to {output_path} (taxonomy rank {checkpoint['rank']}).")