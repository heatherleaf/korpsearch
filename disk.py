"""General-purpose on-disk data structures."""
from __future__ import annotations

import sys
import re
import json
from pathlib import Path
from mmap import mmap
from array import array
from itertools import pairwise
from typing import Any, Literal, NamedTuple, BinaryIO
from collections.abc import Iterator, Iterable, Sequence
from dataclasses import dataclass

from util import Closing, add_suffix, get_integer_size, get_typecode, binsearch, binsearch_range, TypeFormat


################################################################################
## Memory-mapped binary file

class MappedBinaryFile(Closing):
    source: mmap

    def __init__(self, path: Path):
        with open(path, 'r+b') as file:
            self.source = mmap(file.fileno(), 0)

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, i: int | slice) -> bytes:
        if isinstance(i, int):
            i = slice(i, i+1)
        return self.source[i]

    def __setitem__(self, i: int | slice, value: bytes) -> None:
        if isinstance(i, int):
            i = slice(i, i+1)
        self.source[i] = value

    def close(self) -> None:
        self.source.close()

    @staticmethod
    def from_sequence(path: Path, values: bytes) -> None:
        with open(path, 'wb') as file:
            file.write(values)


################################################################################
## On-disk arrays of integers

DEFAULT_ITEMSIZE = 4

class IntArray(Closing):
    array: memoryview[int]
    source: mmap | bytearray
    path: Path

    def __init__(self, path: Path):
        config = self.read_config(path)
        assert config['byteorder'] == sys.byteorder, f"Cannot handle byteorder {config['byteorder']}"
        itemsize = config['itemsize']
        self.path = path
        with open(self.getpath(path), 'r+b') as file:
            try:
                self.source = mmap(file.fileno(), 0)
            except ValueError:  # cannot mmap an empty file
                self.source = bytearray()
        self.array = memoryview(self.source).cast(get_typecode(itemsize))

    def __len__(self) -> int:
        return len(self.array)

    def __getitem__(self, i: int, /) -> int:
        return self.array[i]

    def irange(self, j: int, k: int) -> Iterable[int]:
        return self.array[j : k+1]

    def __setitem__(self, i: int, value: int) -> None:
        self.array[i] = value

    def __iter__(self) -> Iterator[int]:
        yield from self.array

    def close(self) -> None:
        self.array.release()
        if isinstance(self.source, mmap):
            self.source.close()

    def truncate(self, newsize: int) -> None:
        itemsize = self.array.itemsize
        self.close()
        with open(self.getpath(self.path), 'r+b') as file:
            file.truncate(newsize * itemsize)
            try:
                self.source = mmap(file.fileno(), 0)
            except ValueError:  # cannot mmap an empty file
                self.source = bytearray()
        self.array = memoryview(self.source).cast(get_typecode(itemsize))
        config = self.read_config(self.path)
        config['size'] = newsize
        self.write_config(self.path, **config)

    def sanity_check(self, sorted: bool = False) -> None:
        config = self.read_config(self.path)
        assert len(self) == config['size'], "Size mismatch"
        if sorted:
            for i, j in pairwise(self.array):
                assert i <= j, "Not sorted"

    def get_sample_item(self, i: int) -> tuple[int, int]:
        return (i, self[i])

    @classmethod
    def from_sequence(cls, path: Path, values: Sequence[int], max_value: int = 0, itemsize: int = DEFAULT_ITEMSIZE) -> None:
        if max_value > 0:
            itemsize = get_integer_size(max_value)
        with open(cls.getpath(path), 'wb') as file:
            array(get_typecode(itemsize), values).tofile(file)
        cls.write_config(path, itemsize=itemsize, byteorder=sys.byteorder, size=len(values))

    @classmethod
    def create(cls, size: int, path: Path, max_value: int = 0, itemsize: int = DEFAULT_ITEMSIZE, **config: Any) -> IntArray:
        if max_value > 0:
            itemsize = get_integer_size(max_value)
        cls.write_config(
            path,
            itemsize = itemsize,
            byteorder = sys.byteorder,
            size = size,
            **config,
        )
        with open(IntArray.getpath(path), 'wb') as file:
            file.truncate(size * itemsize)
        return IntArray(path)

    @staticmethod
    def build(path: Path, values: Iterable[int], size: int = 0, **config: Any) -> None:
        if isinstance(values, (list, tuple)):
            if size:
                assert size == len(values), "Wrong size"
            else:
                size = len(values)
        elif not size:
            values = list(values)
            size = len(values)
        array = IntArray.create(size, path, **config)
        i = -1
        for i, val in enumerate(values):
            array[i] = val
        realsize = i + 1
        if realsize < size:
            array.truncate(realsize)
        array.close()

    @classmethod
    def read_config(cls, path: Path) -> dict[str, Any]:
        with open(cls.getconfigpath(path), 'r') as configfile:
            return json.load(configfile)  # type: ignore

    @classmethod
    def write_config(cls, path: Path, **config: Any) -> None:
        with open(cls.getconfigpath(path), 'w') as configfile:
            print(json.dumps(config), file=configfile)

    @staticmethod
    def getconfigpath(path: Path) -> Path:
        return add_suffix(path, '.ia.cfg')

    @staticmethod
    def getpath(path: Path) -> Path:
        return add_suffix(path, '.ia')


class IntArrayBuilder(Closing):
    path: Path
    file: BinaryIO
    buffer: list[int]
    size: int
    itemsize: int
    typecode: TypeFormat

    def __init__(self, path: Path, max_value: int = 0, itemsize: int = DEFAULT_ITEMSIZE):
        if max_value > 0:
            itemsize = get_integer_size(max_value)
        self.path = path
        self.file = open(IntArray.getpath(path), 'wb')
        self.buffer = []
        self.size = 0
        self.itemsize = itemsize
        self.typecode = get_typecode(itemsize)

    def append(self, val: int) -> None:
        self.buffer.append(val)
        self.size += 1
        self.check_buffer()

    def extend(self, vals: Iterable[int]) -> None:
        self.size -= len(self.buffer)
        self.buffer.extend(vals)
        self.size += len(self.buffer)
        self.check_buffer()

    def check_buffer(self) -> None:
        if len(self.buffer) >= 1024:
            array(self.typecode, self.buffer).tofile(self.file)
            self.buffer.clear()

    def close(self) -> None:
        if self.buffer:
            array(self.typecode, self.buffer).tofile(self.file)
        IntArray.write_config(self.path, itemsize=self.itemsize, byteorder=sys.byteorder, size=self.size)
        self.file.close()


################################################################################
## On-disk arrays of bytestrings
## Note: if you want to use .finditer(), the strings *must not* contain newlines \n

class BytesArray(Closing):
    starts: IntArray
    rawdata: MappedBinaryFile

    def __init__(self, path: Path):
        starts_path, raw_path = self.getpaths(path)
        self.starts = IntArray(starts_path)
        self.rawdata = MappedBinaryFile(raw_path)

    def __len__(self) -> int:
        return len(self.starts) - 1

    def __getitem__(self, i: int) -> bytes:
        start, end = self.starts[i], self.starts[i+1]
        return self.rawdata[start:end]

    def irange(self, j: int, k: int) -> Iterable[bytes]:
        return (
            self.rawdata[start:end]
            for start, end in pairwise(self.starts.irange(j, k+1))
        )

    def __iter__(self) -> Iterator[bytes]:
        for start, end in pairwise(self.starts):
            yield self.rawdata[start:end]

    def lookup(self, value: bytes) -> int:
        return binsearch(0, len(self.starts)-1, value, lambda i: self[i])

    def lookup_prefix(self, prefix: bytes) -> slice:
        n = len(prefix)
        start, end = binsearch_range(0, len(self)-1, prefix, prefix, lambda i: self[i][:n])
        return slice(start, end+1)

    def close(self) -> None:
        self.starts.close()
        self.rawdata.close()

    def sanity_check(self, no_newlines: bool = False, sorted: bool = False) -> None:
        assert self.starts[0] == 0
        assert self.starts[-1] == len(self.rawdata)
        self.starts.sanity_check(sorted=True)
        if no_newlines:
           for value in self:
                assert b'\n' not in value[:-1], "No newlines allowed"
        if sorted:
            for val1, val2 in pairwise(self):
                assert val1 < val2, "Values must be sortred"

    def get_sample_item(self, i: int) -> tuple[int, bytes]:
        return (i, self[i])

    @staticmethod
    def build(path: Path, values: Iterable[bytes]) -> int:
        startspath, rawpath = BytesArray.getpaths(path)
        pos = 0
        starts: list[int] = [pos]
        with open(rawpath, 'wb') as rawfile:
            for val in values:
                rawfile.write(val)
                pos += len(val)
                starts.append(pos)
        IntArray.build(startspath, starts, len(starts), max_value=starts[-1])
        return len(starts) - 1

    @staticmethod
    def from_iterable(path: Path, values: Iterable[bytes]) -> None:
        with BytesArrayBuilder(path) as builder:
            for vals in values:
                builder.append(vals)

    @staticmethod
    def getpaths(path: Path) -> tuple[Path, Path]:
        return (add_suffix(path, '.starts'), add_suffix(path, '.rawdata'))


class BytesArrayBuilder(Closing):
    starts_path: Path
    rawdata_file: BinaryIO
    starts: list[int]
    pos: int

    def __init__(self, path: Path):
        self.starts_path, rawdata_path = BytesArray.getpaths(path)
        self.rawdata_file = open(rawdata_path, 'wb')
        self.starts = []
        self.pos = 0

    def append(self, val: bytes) -> None:
        self.starts.append(self.pos)
        self.rawdata_file.write(val)
        self.pos += len(val)

    def close(self) -> None:
        self.starts.append(self.pos)
        self.rawdata_file.close()
        max_value = self.starts[-1] if self.starts else 0
        IntArray.from_sequence(self.starts_path, self.starts, max_value=max_value)


################################################################################
## Symbols (interned bytestrings)

type Symbol = int

class SymbolRange(NamedTuple):
    start: Symbol
    end: Symbol
    def __str__(self) -> str:
        return f"[{self.start}..{self.end}]"

@dataclass(frozen=True, order=True, init=False)
class SymbolList:
    symbols: tuple[Symbol, ...]
    def __init__(self, symbols: Iterable[Symbol]):
        # We need to use __setattr__ because the class is frozen:
        object.__setattr__(self, 'symbols', tuple(symbols))
    def __str__(self) -> str:
        return "[" + ",".join(map(str, self.symbols)) + "]"

Symbols = Symbol | SymbolRange | SymbolList


class SymbolCollection(Closing):
    symbol_array: BytesArray
    _preload: dict[bytes, Symbol]

    def __init__(self, path: Path, preload: bool = False):
        self.symbol_array = BytesArray(path)
        self._preload = {}
        if preload:
            self.preload()

    def __len__(self) -> int:
        return len(self.symbol_array)

    def preload(self) -> None:
        if not self._preload:
            self._preload = {}
            for i in range(len(self)):
                name = self.symbol_array[i] [:-1]
                self._preload[name] = i

    def to_bytes(self, index: Symbol) -> bytes:
        return self.symbol_array[index] [:-1]

    def from_bytes(self, name: bytes) -> Symbol:
        try:
            if self._preload:
                return self._preload[name]
            else:
                return self.symbol_array.lookup(name + b'\n')
        except (KeyError, IndexError, ValueError):
            raise ValueError(f"Symbol doesn't exist: {name!r}")

    def find_prefix(self, prefix: bytes) -> Symbols:
        try:
            n = len(prefix)
            ba = self.symbol_array
            start, end = binsearch_range(0, len(self)-1, prefix, prefix, lambda i: ba[i][:n])
            return SymbolRange(start, end)
        except (KeyError, IndexError, ValueError):
            return SymbolList([])

    def find_regex(self, regex: bytes, flags: int = 0) -> Symbols:
        regex = b'^(?:' + regex + b')$'
        flags |= re.MULTILINE
        positions = self.symbol_array.starts.array
        pos = 0
        syms: list[int] = []
        for match in re.finditer(regex, self.symbol_array.rawdata.source, flags=flags):
            start, end = match.span()
            if start < end:
                syms.append(binsearch(pos, len(positions), start, lambda i: positions[i]))
        return SymbolList(syms)

    def find(self, query_type: Literal['exact', 'prefix', 'regex'], query: bytes) -> Symbols:
        try:
            if query_type == 'exact':
                return self.from_bytes(query)
            elif query_type == 'prefix':
                return self.find_prefix(query)
            else:
                return self.find_regex(query)
        except (KeyError, IndexError, ValueError):
            return SymbolList([])

    def close(self) -> None:
        self.symbol_array.close()

    def sanity_check(self) -> None:
        self.symbol_array.sanity_check(no_newlines=True, sorted=True)

    def get_sample_item(self, i: int) -> tuple[int, bytes]:
        return self.symbol_array.get_sample_item(i)

    @staticmethod
    def from_iterable(path: Path, names: Iterable[bytes]) -> int:
        names = {n + b'\n' for n in names} | {b'\n'}
        namelist = sorted(names)
        assert namelist[0] == b'\n'
        return BytesArray.build(path, namelist)


################################################################################
## On-disk arrays of symbols (interned bytestrings)

class SymbolArray(Closing):
    symbols: SymbolCollection
    array: IntArray

    def __init__(self, path: Path, preload: bool = False):
        arrpath, symspath = SymbolArray.getpaths(path)
        self.array = IntArray(arrpath)
        self.symbols = SymbolCollection(symspath, preload)

    def raw(self) -> Sequence[Symbol]:
        return self.array.array

    def __len__(self) -> int:
        return len(self.array)

    def __getitem__(self, i: int) -> Symbol:
        return self.array[i]

    def __setitem__(self, i: int, value: Symbol) -> None:
        self.array[i] = value

    def __iter__(self) -> Iterator[Symbol]:
        yield from self.array

    def close(self) -> None:
        self.array.close()
        self.symbols.close()

    def sanity_check(self) -> None:
        self.symbols.sanity_check()

    def get_sample_item(self, i: int) -> tuple[int, str]:
        return (i, f"{self[i]:8d} --> {self.symbols.to_bytes(self[i]).decode(errors='ignore')}")

    @staticmethod
    def create(path: Path, names: Iterable[bytes], max_size: int) -> SymbolArray:
        arrpath, symspath = SymbolArray.getpaths(path)
        nsymbols = SymbolCollection.from_iterable(symspath, names)
        IntArray.create(max_size, path, max_value=nsymbols)
        return SymbolArray(arrpath, preload=True)

    @staticmethod
    def getpaths(path: Path) -> tuple[Path, Path]:
        return (path, add_suffix(path, '.symbols'))


class SymbolArrayBuilder(Closing):
    builder: IntArrayBuilder

    def __init__(self, path: Path, names: Iterable[bytes], preload: bool = True):
        arr_path, syms_path = SymbolArray.getpaths(path)
        SymbolCollection.from_iterable(syms_path, names)
        self.symbols = SymbolCollection(syms_path, preload=preload)
        self.builder = IntArrayBuilder(arr_path, max_value=len(self.symbols))

    def append(self, name: bytes) -> None:
        self.builder.append(self.symbols.from_bytes(name))

    def close(self) -> None:
        self.builder.close()


################################################################################
## On-disk maps/dicts from integers to bytestrings

class IntBytesMap(Closing):
    keys: IntArray
    values: BytesArray

    def __init__(self, path: Path):
        keyspath, valspath = self.getpaths(path)
        self.keys = IntArray(keyspath)
        self.values = BytesArray(valspath)

    def __len__(self) -> int:
        return len(self.keys)


    def __getitem__(self, key: int, /) -> bytes:
        pos = binsearch(0, len(self.keys)-1, key, lambda k: self.keys[k])
        return self.values[pos]

    def irange(self, start_key: int, end_key: int) -> Iterable[bytes]:
        start, end = binsearch_range(0, len(self.keys)-1, start_key, end_key, lambda k: self.keys[k])
        return self.values.irange(start, end)

    def close(self) -> None:
        self.keys.close()
        self.values.close()

    def sanity_check(self) -> None:
        self.keys.sanity_check(sorted=True)
        self.values.sanity_check()
        assert len(self.keys) == len(self.values), "Different lengths for keys and values"

    def get_sample_item(self, i: int) -> tuple[int, bytes]:
        key = self.keys[i]
        return (key, self[key])

    @staticmethod
    def build(path: Path, keys: Iterable[int], values: Iterable[bytes], **xargs: Any) -> None:
        # Note: the 'keys' must be sorted!
        keyspath, valspath = IntBytesMap.getpaths(path)
        IntArray.build(keyspath, keys, **xargs)
        BytesArray.build(valspath, values)

    @staticmethod
    def from_iterable(path: Path, kvpairs: Iterable[tuple[int, bytes]]) -> None:
        with IntBytesMapBuilder(path) as builder:
            for key, value in kvpairs:
                builder.append(key, value)

    @staticmethod
    def getpaths(path: Path) -> tuple[Path, Path]:
        return (add_suffix(path, '.keys'), add_suffix(path, '.values'))


class IntBytesMapBuilder(Closing):
    keys_path: Path
    vals_builder: BytesArrayBuilder
    keys: list[int]
    key: int

    def __init__(self, path: Path):
        self.keys_path, vals_path = IntBytesMap.getpaths(path)
        self.keys = []
        self.vals_builder = BytesArrayBuilder(vals_path)
        self.key = 0

    def append(self, key: int, value: bytes) -> None:
        assert self.key <= key, f"{self.__class__.__name__}: keys must be positive and in sorted order"
        self.key = key
        self.keys.append(key)
        self.vals_builder.append(value)

    def close(self) -> None:
        self.vals_builder.close()
        max_value = self.keys[-1] if self.keys else 0
        IntArray.from_sequence(self.keys_path, self.keys, max_value=max_value)


################################################################################
## Show the contents of a collection from the command line

from argparse import Namespace, ArgumentParser

_CLASSES = "IntArray BytesArray SymbolCollection SymbolArray IntBytesMap".split()

def print_sample(args: Namespace) -> None:
    classname, path = args.collection
    collection = globals()[classname](Path(path))
    keyfn = valfn = None
    if args.key:
        classname, path = args.key
        keyclass = globals()[classname](Path(path))
        keyfn = lambda k: keyclass[k]  # type: ignore
    if args.val:
        classname, path = args.val
        valclass = globals()[args.val[0]](Path(args.val[1]))
        valfn = lambda v: valclass[v]  # type: ignore
    elif args.roaring:
        from pyroaring import BitMap
        valfn = lambda v: "".join(str(BitMap.deserialize(v)).split())  # type: ignore

    def tostr(val: object) -> str:
        s = str(val)
        if isinstance(val, bytes):
            try:
                s = val.decode()
            except UnicodeDecodeError:
                pass
        if len(s) >= args.width:
            s = s[:args.width//2] + "..." + s[-args.width//2:]
        return s

    N = len(collection)
    print(f"{collection.__class__.__name__} of size {N}")
    indices = (
        list(range(N)) if args.num >= N - 10 else
        list(range(args.num//4)) + [...] + list(range(N//2-args.num//4, N//2+args.num//4)) + [...] + list(range(N-args.num//4, N))
    )
    rows: list[list[str]] = []
    widths: dict[int, int] = {}
    for i in indices:
        line: list[str] = []
        if i is ...:
            line += ["..."]
        else:
            key, val = collection.get_sample_item(i)
            line += [tostr(key)]
            if keyfn:
                line += ["-->", tostr(keyfn(key))]
            line += [":", tostr(val)]
            if valfn:
                line += ["-->", tostr(valfn(val))]
        rows.append(line)
        for i, cell in enumerate(line):
            if len(cell) > widths.get(i,0):
                widths[i] = len(cell)
    for line in rows:
        print(" ".join(f"{cell:{widths[k]}}" for k, cell in enumerate(line)))


parser = ArgumentParser(description='Show contents of a disk collection')
parser.add_argument('--collection', '-c', required=True, type=str, nargs=2, metavar=('CLASS', 'PATH'), help='collection class, and path')
parser.add_argument('--key', '-k', type=str, nargs=2, metavar=('CLASS', 'PATH'), help='class and path to key collection')
parser.add_argument('--val', '-v', type=str, nargs=2, metavar=('CLASS', 'PATH'), help='class and path to value collection')
parser.add_argument('--roaring', action='store_true', help='assume values are roaring bitmaps')
parser.add_argument('--num', '-n', type=int, default=20, help='n:o of elements to show (default: 20)')
parser.add_argument('--width', '-w', type=int, default=40, help='max width of strings (default: 40)')


if __name__ == '__main__':
    print_sample(parser.parse_args())
