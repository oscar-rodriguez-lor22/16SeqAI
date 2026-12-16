import gzip
import hashlib
import shutil
import sys 
import os
import urllib.request 
import cutadapt
from pathlib import Path

DATASET_URL = "https://www.arb-silva.de/fileadmin/silva_databases/current/Exports/SILVA_144_SSURef_NR99_tax_silva_trunc.fasta.gz"
V1V3_FORWARD_PRIMER = "AGAGTTTGATCCTGGCTCAG"
V1V3_REVERSE_PRIMER = "ATTACCGCGGCTGCTGG"
V3V4_FORWARD_PRIMER = "CCTACGGGNGGCWGCAG"
V3V4_REVERSE_PRIMER = "GACTACHVGGGTATCTAATCC"

def _ProgressHook(block_num: int, block_size: int, total_size: int) -> None:
    '''
    Progress hook. Used to display dataset download
    progress in the terminal.
    '''
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded * 100.0 / total_size)
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(f"\rDownloading: {pct:5.1f}% ({mb_done:.1f} / {mb_total:.1f} MB)")
    else:
        mb_done = downloaded / (1024 * 1024)
        sys.stdout.write(f"\rDownloading: {mb_done:.1f} MB")
    sys.stdout.flush()

def DownloadDataset(type: int, data_dir: str) -> str:
    '''
    Downloads training dataset. Called by a check
    in arg_parser which checks if the dataset is found
    on the device and within its expected directory.
    '''
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gz_path = out_dir / "SILVA_144_SSURef_NR99_tax_silva_trunc.fasta.gz"
    fasta_path = Path(gz_path.with_suffix("")).touch(exist_ok=True) # Stripts .gz extension

    # Installing
    tmp_path = gz_path.with_suffix(".part")
    print(f"Fetching 16S rRNA dataset")

    try:
        urllib.request.urlretrieve(DATASET_URL, tmp_path, reporthook=_ProgressHook)
        print()
        tmp_path.replace(gz_path)
    except Execption as e:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(f"Failed to download 16S rRNA dataset")
    
    # Decompressing dataset and deleting temp files
    print(f"Decompressing to {Path(os.path.expandvars(data_dir)).expanduser().resolve()}")
    with gzip.open(gz_path, "rb") as f_in, open(fasta_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    
    gz_path.unlink(missing_ok=True)
    
    return fasta_path

# delete the .gzip file

# use cutadapt to create V1-V3 and V3-V4 datasets from full length dataset