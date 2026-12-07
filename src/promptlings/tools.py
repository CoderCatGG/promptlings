import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SourceFile:
    """A promptlings source file with properties"""

    path: Path
    content: str


def read_source(path: Path) -> SourceFile | str:
    """Fetch a source file to read"""

    try:
        with open(path, "r") as f:
            content = f.read()
            return SourceFile(path, content)
    except FileNotFoundError:
        return "Error opening file"


def list_directory(path: Path) -> list[str] | OSError:
    try:
        contents = os.listdir(path)
        return contents
    except OSError as e:
        return e


tools = [read_source, list_directory]
