from torch import nn

ALPHABET = "ACGTUNRYKMSWBDHV.-"
UNKNOWN_TOKEN = "N"
DATA_DIR = "./data/"

def BuildFullVariableLengthModel(torch, num_classes):
    """
    A model build to train on full 16s rRNA sequences
    of variable length (typically between 1200-1600).
    """
    
    class FullVariableLenghModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(len(ALPHABET) + 1, 32, padding_idx=0)
            self.convolutions = nn.Sequential(
                nn.Conv1d(32, 64, kernel_size=9, padding=4),
                nn.GELU(),
                nn.MaxPool1d(kernel_size=2, stride=2),

                nn.Conv1d(64, 128, kernel_size=7, padding=3),
                nn.GELU(),
                nn.MaxPool1d(kernel_size=2, stride=2),
                
                nn.Conv1d(128, 128, kernel_size=5, padding=2),
                nn.GELU(),
            )
            self.classifier = nn.Sequential(
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, num_classes),
            )
            
        def forward(self, sequences, lengths):
            features = self.embedding(sequences).transpose(1, 2)
            features = self.convolutions(features).transpose(1,2)
            positions = torch.arange(features.size(1), device=features.device).unsqueeze(0)
            valid = positions < lengths.unsqueeze(1)
            mean_pool = (features * valid.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1)
            max_pool = features.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(dim=1).values
            return self.classifier(torch.cat((mean_pool, max_pool), dim=1))
            
    return FullVariableLenghModel()

def PartialLengthModel(torch, num_classes):
    """
    A model build to train on full 16s rRNA sequences
    of a variable/partial length (typically between 1200-1600).
    Not used here or available through CLI.
    """
    
    class FullVariableLenghModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(len(ALPHABET) + 1, 32, padding_idx=0)
            self.convolutions = nn.Sequential(
                nn.Conv1d(32, 64, kernel_size=9, padding=4),
                nn.GELU(),
                nn.Conv1d(64, 128, kernel_size=7, padding=3),
                nn.GELU(),
                nn.Conv1d(128, 128, kernel_size=5, padding=2),
                nn.GELU(),
            )
            self.classifier = nn.Sequential(
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, num_classes),
            )
            
        def forward(self, sequences, lengths):
            features = self.embedding(sequences).transpose(1, 2)
            features = self.convolutions(features).transpose(1,2)
            positions = torch.arange(features.size(1), device=features.device).unsqueeze(0)
            valid = positions < lengths.unsqueeze(1)
            mean_pool = (features * valid.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1)
            max_pool = features.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(dim=1).values
            return self.classifier(torch.cat((mean_pool, max_pool), dim=1))
            
    return PartialLengthModel()