"""Run the bundled CPU demo in this Python environment without a kernel server."""

import os
from pathlib import Path

import matplotlib
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from matplotlib_inline.backend_inline import configure_inline_support


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    path = root / "notebooks/cpu_demo.ipynb"
    book = nbformat.read(path, as_version=4)
    matplotlib.use("module://matplotlib_inline.backend_inline")
    shell = InteractiveShell.instance()
    configure_inline_support(shell, "inline")
    code = (cell for cell in book.cells if cell.cell_type == "code")
    for number, cell in enumerate(code, 1):
        with capture_output() as captured:
            result = shell.run_cell(cell.source)
        result.raise_error()
        cell.execution_count = number
        cell.outputs = [
            nbformat.v4.new_output("stream", name=name, text=text)
            for name, text in (("stdout", captured.stdout), ("stderr", captured.stderr))
            if text
        ]
        for item in captured.outputs:
            cell.outputs.append(
                nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata)
            )
    nbformat.validate(book)
    path.write_text(nbformat.writes(book) + "\n", encoding="utf-8", newline="\n")
    print("Executed notebooks/cpu_demo.ipynb on CPU")


if __name__ == "__main__":
    main()
