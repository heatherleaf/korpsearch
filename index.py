from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from bisect import bisect_left, bisect_right
import json
import logging

from pyroaring import BitMap

from disk import IntArray, BytesArray, Symbol, SymbolRange, SymbolList
from corpus import Corpus
from literals import Template, Instance
from util import Closing, add_suffix, progress_bar


################################################################################
## Inverted sentence index
## Implemented as a sorted array of symbols (interned strings)
## This is a kind of modified suffix array - a "pruned" SA if you like

class Index(Closing):
    dir_suffix = '.indexes'
    corpus: Corpus
    template: Template
    smallsets: IntArray
    bigkeys: IntArray
    bigsets: BytesArray
    path: Path
    config: dict[str, int]

    def __init__(self, corpus: Corpus, template: Template) -> None:
        self.corpus = corpus
        self.template = template
        index_path = self.indexpath(corpus, template)
        smallsets_path, bigkeys_path, bigsets_path, config_path = self.getpaths(index_path)
        with open(config_path) as configfile:
            self.config = json.load(configfile)
        self.smallsets = IntArray(smallsets_path)
        self.bigkeys = IntArray(bigkeys_path)
        self.bigsets = BytesArray(bigsets_path)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}: {self.template!s}"

    def __len__(self) -> int:
        return self.config['size']

    def close(self) -> None:
        self.smallsets.close()
        self.bigkeys.close()
        self.bigsets.close()

    def search(self, instance: Instance, offset: int = 0) -> BitMap:
        min_frequency = self.config.get("min_frequency", 0)
        symbols = self.encode_instance(instance, min_frequency)
        smallsets_ctr = bigsets_ctr = 0
        result = BitMap()
        search_key = self.get_search_key()
        for sym in symbols:
            (start_key, end_key) = sym if isinstance(sym, SymbolRange) else (sym, sym)
            # Search in small-sets:
            start = bisect_left(self.smallsets.array, start_key, lo=0, key=search_key)
            end = bisect_right(self.smallsets.array, end_key, lo=start, key=search_key) - 1
            if start <= end:
                result |= BitMap(self.smallsets.irange(start, end))
                smallsets_ctr += end+1 - start
            # Search in big-sets:
            start = bisect_left(self.bigkeys, start_key, lo=0)
            end = bisect_right(self.bigkeys, end_key, lo=start) - 1
            if start <= end:
                result |= BitMap.union(*map(BitMap.deserialize, self.bigsets.irange(start, end)))
                bigsets_ctr += end+1 - start
        if not result and min_frequency > 0:
            raise ValueError(f"not found in min-frequency {self.__class__.__name__}")
        if offset:
            result = result.shift(-offset)
        logging.debug(f"Lookup {len(symbols)} keys: {len(result)-smallsets_ctr} elements from {bigsets_ctr} bigsets, plus {smallsets_ctr} smallset elements")
        return result

    def encode_instance(self, instance: Instance, min_frequency: int) -> Sequence[Symbol | SymbolRange]:
        raise NotImplementedError("Must be overridden by a subclass")

    def get_search_key(self) -> Callable[[int], int]:
        raise NotImplementedError("Must be overridden by a subclass")

    def sanity_check(self) -> None:
        logging.info(f"Checking search index: {self.template}")
        self.bigkeys.sanity_check(sorted=True)
        self.bigsets.sanity_check()
        prev_pos = -1
        prev_instance = None
        for i in progress_bar(range(len(self.smallsets)), desc="Checking index"):
            pos = self.smallsets.array[i]
            instance = self.template.instantiate(self.corpus, pos)
            assert instance is not None
            if prev_instance is not None:
                assert prev_instance <= instance, f"Index position {i}: {prev_instance} > {instance}"  # type: ignore
                if prev_instance == instance:
                    assert prev_pos < pos, f"Index position {i}: {prev_instance} == {instance} but {prev_pos} >= {pos}"
            prev_pos = pos
            prev_instance = instance


    @staticmethod
    def getpaths(indexpath: Path) -> tuple[Path, Path, Path, Path]:
        return (
            add_suffix(indexpath, '.smallsets'),
            add_suffix(indexpath, '.bigkeys'),
            add_suffix(indexpath, '.bigsets'),
            add_suffix(indexpath, '.cfg'),
        )

    @staticmethod
    def indexpath(corpus: Corpus, template: Template) -> Path:
        basepath = corpus.path.with_suffix(Index.dir_suffix)
        return basepath / str(template) / str(template)

    @staticmethod
    def get(corpus: Corpus, template: Template) -> Index:
        if len(template) == 1:
            return UnaryIndex(corpus, template)
        elif len(template) == 2:
            return BinaryIndex(corpus, template)
        else:
            raise ValueError(f"Cannot handle indexes of length {len(template)}: {template}")


class UnaryIndex(Index):
    def __init__(self, corpus: Corpus, template: Template) -> None:
        assert len(template) == 1, f"UnaryIndex templates must have length 1: {template}"
        super().__init__(corpus, template)

    def encode_instance(self, instance: Instance, min_frequency: int) -> SymbolList:
        try:
            (value,) = instance
            return value
        except ValueError:
            raise ValueError(f"Malformed UnaryIndex: {instance}")

    def get_search_key(self) -> Callable[[int], int]:
        tmpl = self.template.template[0]
        features = self.corpus.tokens[tmpl.feature]
        offset = tmpl.offset
        def search_key(k: int) -> int:
            return features[k + offset]
        return search_key


class BinaryIndex(Index):
    def __init__(self, corpus: Corpus, template: Template) -> None:
        assert len(template) == 2, f"BinaryIndex templates must have length 2: {template}"
        super().__init__(corpus, template)

    def encode_instance(self, instance: Instance, min_frequency: int) -> SymbolList:
        try:
            ([(left_start, left_end)], [(right_start, right_end)]) = instance
            assert left_start == left_end
            if min_frequency > 0: assert right_start == right_end
        except (ValueError, AssertionError):
            raise ValueError(f"Malformed BinaryIndex: {instance}")
        leftshifted = left_start << 32
        return SymbolList(SymbolRange(leftshifted + right_start, leftshifted + right_end))

    def get_search_key(self) -> Callable[[int], int]:
        tmpl1, tmpl2 = self.template.template
        offset1, offset2 = tmpl1.offset, tmpl2.offset
        features1 = self.corpus.tokens[tmpl1.feature]
        features2 = self.corpus.tokens[tmpl2.feature]
        def search_key(k: int) -> int:
            key1 = features1[k + offset1]
            key2 = features2[k + offset2]
            return (key1 << 32) + key2
        return search_key

