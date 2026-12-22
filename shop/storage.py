"""Stage files on the destination filesystem and expose only completed writes."""

from collections.abc import Iterator
from contextlib import contextmanager
from filecmp import cmp
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


def publish(source: Path, destination: Path, *, skip_unchanged: bool = False) -> None:
    destination.parent.mkdir(exist_ok=True, parents=True)
    if skip_unchanged and destination.exists() and cmp(source, destination, shallow=False):
        return
    source.replace(destination)


@contextmanager
def staged_file(destination: Path, *, skip_unchanged: bool = False) -> Iterator[Path]:
    destination.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        publish(temporary, destination, skip_unchanged=skip_unchanged)
    finally:
        temporary.unlink(missing_ok=True)


def parquet(frame: pd.DataFrame, destination: Path, **options) -> None:
    with staged_file(destination, skip_unchanged=True) as path:
        frame.to_parquet(path, index=False, **options)
