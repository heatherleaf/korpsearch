
import os
import sys
import re
import logging
import gzip
import bz2
import lzma
from pathlib import Path
from typing import Any, Self, ClassVar, Protocol, TypeVar, Literal, IO, BinaryIO, NewType, NoReturn, overload
from collections.abc import Iterable, Iterator, Callable
from contextlib import suppress
from abc import ABC, abstractmethod


###############################################################################
## Project-specific constants and functions

Feature = NewType('Feature', bytes)
FValue = NewType('FValue', bytes)

WORD = Feature(b'word')
SENTENCE = Feature(b's')

EMPTY = FValue(b'')
START = FValue(b's')

def is_reversed_feature(feature: Feature) -> bool:
    return feature.endswith(b'_reversed')

def reverse_feature(feature: Feature) -> Feature:
    return Feature(feature + b'_reversed')

def get_base_feature(feature: Feature) -> Feature:
    if is_reversed_feature(feature): return Feature(feature[:-len(b'_reversed')])
    return feature

def check_feature(feature: Feature) -> None:
    assert isinstance(feature, bytes), f"Feature must be a bytestring: {feature!r}"
    assert re.match(br'^[a-z_][a-z_0-9]*$', feature), f"Ill-formed feature: {feature.decode()}"


###############################################################################
## Type definitions

ByteOrder = Literal['little', 'big']

T = TypeVar('T')


class ComparableProtocol(Protocol):
    """Protocol for annotating comparable types."""
    @abstractmethod
    def __lt__(self: 'CT', other: 'CT', /) -> bool: ...

CT = TypeVar('CT', bound=ComparableProtocol)


###############################################################################
## Generic classes

class Closing(ABC):
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        pass


###############################################################################
## Regex utilities

def regex_prefix(regex: bytes) -> bytes:
    regex = regex.lstrip(b"^")
    m = re.match(br"[^\\\[\](){}|*+?.^$]+", regex)
    if not m:
        return b""
    assert m.start() == 0 and m.end() > 0
    return regex[:m.end()]


###############################################################################
## File/path utilities

def add_suffix(path: Path, suffix: str) -> Path:
    """Add the suffix to the path, unless it's already there."""
    path = Path(path)
    if path.suffix != suffix:
        path = Path(str(path) + suffix)
        # Alternatively: Path(path).with_suffix(path.suffix + suffix)
    return path


def uncompressed_suffix(path: Path) -> str:
    if path.suffix in CompressedFileReader.compressors:
        return path.with_suffix('').suffix
    else:
        return path.suffix


def clean_up(path: Path, suffixes: list[str]) -> None:
    """For every given suffix, the given path with the suffix appended is removed from the file system."""
    for suffix in suffixes:
        with suppress(FileNotFoundError):
            add_suffix(path, suffix).unlink()


def file_size(file: Path|str|IO[Any]) -> int:
    """Return the n:o bytes the file uses up on disk, or 0 if the file doesn't exist."""
    if isinstance(file, str):
        file = Path(file)
    if isinstance(file, Path):
        try:
            stat = file.stat()
        except FileNotFoundError:
            return 0
    else:
        stat = os.fstat(file.fileno())
    try:
        return stat.st_blocks * 512
    except AttributeError:
        return stat.st_size


###############################################################################
## N:o bytes needed to store integer values

TypeFormat = Literal['B', 'H', 'I', 'Q']

TYPE_CODES: dict[int, TypeFormat] = {1: 'B', 2: 'H', 4: 'I', 8: 'Q'}


def get_integer_size(max_value: int) -> int:
    """The minimal n:o bytes needed to store values `0...max_value`"""
    itemsize = (max_value.bit_length() + 7) // 8
    for i in sorted(TYPE_CODES.keys()):
        if itemsize <= i:
            return i
    raise ValueError(f'Value {max_value} exceeds 64 bit limit.')


def get_typecode(itemsize: int) -> TypeFormat:
    """Returns the memoryview typecode for the given bytesize of unsigned integers"""
    return TYPE_CODES[itemsize]


###############################################################################
## Reading (compressed and uncompressed) files

def binsearch_lookup(start: int, end: int, key: CT, lookup: Callable[[int], CT]) -> bool:
    try:
        binsearch(start, end, key, lookup)
        return True
    except KeyError:
        return False


def binsearch(start: int, end: int, key: CT, lookup: Callable[[int], CT], error: bool = True) -> int:
    while start <= end:
        mid = (start + end) // 2
        mykey = lookup(mid)
        if mykey == key:
            return mid
        elif mykey < key:
            start = mid + 1
        else:
            end = mid - 1
    if error:
        raise KeyError(f'Key "{key}" not found')
    return -1


def binsearch_first(start: int, end: int, key: CT, lookup: Callable[[int], CT], error: bool = True) -> int:
    while start <= end:
        mid = (start + end) // 2
        if lookup(mid) < key:
            start = mid + 1
        else:
            end = mid - 1
    if error and lookup(start) != key:
        raise KeyError(f'Key "{key}" not found')
    return start


def binsearch_last(start: int, end: int, key: CT, lookup: Callable[[int], CT], error: bool = True) -> int:
    while start <= end:
        mid = (start + end) // 2
        if key < lookup(mid):
            end = mid - 1
        else:
            start = mid + 1
    if error and lookup(end) != key:
        raise KeyError(f'Key "{key}" not found')
    return end


def binsearch_range(start: int, end: int, start_key: CT, end_key: CT, lookup: Callable[[int], CT], error: bool = True) -> tuple[int, int]:
    start = binsearch_first(start, end, start_key, lookup, error=False)
    end = binsearch_last(start, end, end_key, lookup, error=False)
    if error and end < start:
        raise KeyError(f'No keys found between "{start_key}"..."{end_key}"')
    return start, end



###############################################################################
## Reading (compressed and uncompressed) files

class CompressedFileReader:
    """
    A class that can read compressed (and uncompressed) files,
    and where you can query the original file size and the current position.
    Use e.g. like this:

    >>> with (basefile := CompressedFileReader(path)) as Reader:
    >>>     for line in (pbar := tqdm(Reader, total=basefile.file_size()):
    >>>         pbar.update(basefile.file_position() - pbar.n)
    >>>         ...do something with line...
    """
    compressors: ClassVar = {
        '.gz': gzip,
        '.bz2': bz2,
        '.xz': lzma,
    }

    basefile: BinaryIO
    reader: BinaryIO

    def __init__(self, path: Path) -> None:
        path = Path(path)
        self.basefile = binfile = open(path, 'rb')
        compressor = self.compressors.get(path.suffix)
        if compressor:
            self.reader = compressor.open(binfile, mode='rb')  # type: ignore
        else:
            self.reader = binfile

    def file_position(self) -> int:
        return self.basefile.tell()

    def file_size(self) -> int:
        return file_size(self.basefile)

    def close(self) -> None:
        self.reader.close()
        self.basefile.close()

    def __enter__(self) -> BinaryIO:
        return self.reader

    def __exit__(self, *_: object) -> None:
        self.close()


###############################################################################
## Progress bar

class ProgressBar(Iterable[T], Closing):
    """A simple progress bar wrapper class, doing nothing at all."""
    n: int = 0

    def __init__(self, iterable: Iterable[T]|None = None, **_: Any) -> None:
        self._iter = iter(()) if iterable is None else iter(iterable)

    def __iter__(self) -> Iterator[T]:
        return self._iter

    def update(self, n: int) -> None:
        pass


try:
    from tqdm import tqdm
except ModuleNotFoundError:
    print("Module `tqdm` not found, please consider installing it.\n", file=sys.stderr)

_tqdm_bar_format = '{desc:20s} {percentage:3.0f}%|{bar}|{n_fmt:>7s}/{total_fmt} [{elapsed},{rate_fmt:>10s}{postfix}]'

@overload
def progress_bar(iterable: Iterable[T], desc: str = "", **kwargs: Any) -> ProgressBar[T]: ...
@overload
def progress_bar(iterable: None = None, desc: str = "", **kwargs: Any) -> ProgressBar[NoReturn]: ...

def progress_bar(iterable: Iterable[T]|None = None, desc: str = "", **kwargs: Any) -> ProgressBar[T]:
    loglevel = logging.root.getEffectiveLevel()
    if loglevel > logging.INFO:
        return ProgressBar(iterable)
    kwargs.setdefault('leave', loglevel <= logging.DEBUG)
    kwargs.setdefault('unit_scale', True)
    kwargs.setdefault('bar_format', _tqdm_bar_format)
    try:
        return tqdm(iterable=iterable, desc=desc.ljust(20), **kwargs)  # type: ignore
    except NameError:
        return ProgressBar(iterable)


###############################################################################
## Debugging

class RelativeTimeFormatter(logging.Formatter):
    def __init__(self, *args: Any, divider: float = 1000, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._divider = divider

    def format(self, record: logging.LogRecord) -> str:
        record.relativeCreated = record.relativeCreated / self._divider
        record.warningname = f"{record.levelname:<9s}" if record.levelno >= logging.WARNING else ""
        return super().format(record)


def setup_logger(format: str, timedivider: int = 1000, loglevel: int = logging.WARNING, logfile: Path|None = None) -> None:
    formatter = RelativeTimeFormatter(format, style='{', divider=timedivider)
    logging.basicConfig(level=loglevel, filename=logfile)
    logging.root.handlers[0].setFormatter(formatter)

