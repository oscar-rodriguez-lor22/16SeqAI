import random
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_FASTA = Path(__file__).resolve().parents[1] / "data" / "SILVA_144_SSURef_NR99_tax_silva_trunc.fasta"

def get_taxonomy_label(header, rank):
	fields = header.split(maxsplit=1)
	if len(fields) < 2:
		return None
	taxonomy = fields[1].split(";")
	if rank >= len(taxonomy):
		return None
	label = taxonomy[rank].strip()
	return label or None


def iter_fasta_records(path):
	header = None
	sequence_parts = []
	with Path(path).open(encoding="ascii", errors="replace") as fasta:
		for line in fasta:
			line = line.strip()
			if not line:
				continue
			if line.startswith(">"):
				if header is not None:
					yield header, "".join(sequence_parts)
				header = line[1:]
				sequence_parts = []
			elif header is not None:
				sequence_parts.append(line)
	if header is not None:
		yield header, "".join(sequence_parts)


def index_fasta(path, rank, max_records=None):
	offsets = []
	labels = []
	record_count = 0
	with Path(path).open("rb") as fasta:
		while True:
			offset = fasta.tell()
			line = fasta.readline()
			if not line:
				break
			if not line.startswith(b">"):
				continue
			record_count += 1
			header = line[1:].decode("utf-8", errors="replace").strip()
			label = get_taxonomy_label(header, rank)
			if label is not None:
				offsets.append(offset)
				labels.append(label)
			if max_records is not None and record_count >= max_records:
				break

	counts = Counter(labels)
	return offsets, labels, counts


class IndexedFastaDataset:
	def __init__(self, path, offsets, labels, label_to_id):
		self.path = str(path)
		self.offsets = offsets
		self.labels = [label_to_id[label] for label in labels]
		self.handle = None
		self.token_ids = {base: index + 1 for index, base in enumerate(ALPHABET)}

	def __len__(self):
		return len(self.offsets)

	def __getitem__(self, index):
		import torch

		if self.handle is None or self.handle.closed:
			self.handle = open(self.path, "rb")
		self.handle.seek(self.offsets[index])
		self.handle.readline()
		sequence_parts = []
		while True:
			line = self.handle.readline()
			if not line or line.startswith(b">"):
				break
			sequence_parts.append(line.strip().decode("ascii", errors="ignore").upper())
		sequence = "".join(sequence_parts).replace("U", "T")
		unknown_id = self.token_ids[UNKNOWN_TOKEN]
		encoded = [self.token_ids.get(base, unknown_id) for base in sequence]
		return torch.tensor(encoded, dtype=torch.long), self.labels[index]


def collate_batch(torch, examples):
	sequences, labels = zip(*examples)
	lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
	padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
	return padded, lengths, torch.tensor(labels, dtype=torch.long)


def split_indices(labels, validation_fraction, seed):
	groups = defaultdict(list)
	for index, label in enumerate(labels):
		groups[label].append(index)
	generator = random.Random(seed)
	training_indices = []
	validation_indices = []
	for indices in groups.values():
		generator.shuffle(indices)
		validation_count = 0
		if len(indices) > 1:
			validation_count = min(len(indices) - 1, max(1, round(len(indices) * validation_fraction)))
		validation_indices.extend(indices[:validation_count])
		training_indices.extend(indices[validation_count:])
	generator.shuffle(training_indices)
	generator.shuffle(validation_indices)
	return training_indices, validation_indices