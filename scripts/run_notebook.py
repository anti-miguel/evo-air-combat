"""Execute the CPU notebook without a notebook server."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "notebooks/cpu_demo.ipynb"
    book = nbformat.read(path, as_version=4)
    NotebookClient(
        book, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(root)}}
    ).execute()
    nbformat.write(book, path)
    print("Executed notebooks/cpu_demo.ipynb on CPU")


if __name__ == "__main__":
    main()
