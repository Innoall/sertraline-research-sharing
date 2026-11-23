"""Retrieve the public pretrained weights used by TabPFN 0.1.11 and verify the file."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

DIRECTORY = Path(__file__).resolve().parent / "models_diff"
DESTINATION = DIRECTORY / "prior_diff_real_checkpoint_n_0_epoch_100.cpkt"
UPSTREAM_FILENAME = DIRECTORY / "prior_diff_real_checkpoint_n_0_epoch_42.cpkt"
SOURCE = (
    "https://raw.githubusercontent.com/PriorLabs/TabPFN/"
    "a9298ae0fe2ada199a113dffa4afd53c7ba0edce/tabpfn/models_diff/"
    "prior_diff_real_checkpoint_n_0_epoch_42.cpkt"
)
EXPECTED = "3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    DIRECTORY.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIRECTORY) as workspace:
        temp = Path(workspace) / "weights"
        valid = next((p for p in (DESTINATION, UPSTREAM_FILENAME) if p.is_file() and checksum(p) == EXPECTED), None)
        if valid is None:
            with urllib.request.urlopen(SOURCE, timeout=120) as response, temp.open("wb") as file:
                shutil.copyfileobj(response, file)
            if checksum(temp) != EXPECTED:
                raise ValueError("Pretrained checkpoint SHA-256 mismatch.")
            temp.replace(DESTINATION)
            valid = DESTINATION
        # The distributed wheel and the study runtime look up different filenames.
        for path in (UPSTREAM_FILENAME, DESTINATION):
            if path == valid or (path.exists() and path.samefile(valid)):
                continue
            try:
                os.link(valid, temp)
            except OSError:
                shutil.copyfile(valid, temp)
            temp.replace(path)
    print("Verified the TabPFN checkpoint for both supported loader filenames.")


if __name__ == "__main__":
    main()
