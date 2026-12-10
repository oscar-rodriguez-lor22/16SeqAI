import argparse

def BuildParser():
    parser = argparse.ArgumentParser(description="Train and run 16S rRNA sequence classifiers")
    commands = parser.add_subparsers(dest="command", required=True)
    
    training = commands.add_parser("train", help="Train a taxonomy classifier from labeled FASTA records")
    training.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    training.add_argument("--output", type=Path, default=Path("models/16s_classifier.pt"))
    training.add_argument("--epochs", type=int, default=10)
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--learning-rate", type=float, default=0.001)
    training.add_argument("--workers", type=int, default=0)
    training.set_defaults(handler=train) # train should point to a training function

    prediction = commands.add_parser("predict", help="Predict taxonomy labels for FASTA records.")
    predict.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--fasta", type=Path, required=True)
    prediction.add_argument("--output", type=Path, default=Path("predictions.tsv"))
    prediction.add_argument("--batch-size", type=int, default=64)
    return parser

def ValidateArgs(arg_parser_obj):
    if hastattr(arg_parser_obj, "--bath-size") and args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
