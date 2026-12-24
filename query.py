from __future__ import annotations

import re
import itertools
from typing import Literal
from collections.abc import Iterable, Sequence

from disk import SymbolList
from literals import KnownLiteral, DisjunctiveGroup, TemplateLiteral, Template, Instance
from corpus import Corpus
from index import Index
from util import Feature, FValue, SENTENCE, START, reverse_feature


################################################################################
## Queries

QueryElement = KnownLiteral | DisjunctiveGroup

def get_query_literals(query_element: QueryElement) -> Sequence[KnownLiteral]:
    if isinstance(query_element, KnownLiteral):
        return [query_element]
    else: # isinstance(query_element, DisjunctiveGroup):
        return query_element.literals


class Query:
    _token_re_string = r' ([|&]?) \s* ([\w_]+) \s* (!?) (?:=|contains) \s* "\s*([^"]+?)\s*" '
    token_regex = re.compile(rf'               {_token_re_string}                 ', re.VERBOSE)
    query_regex = re.compile(rf'       \[ \s* ({_token_re_string} \s*)* \]        ', re.VERBOSE)
    fullq_regex = re.compile(rf'^ \s* (\[ \s* ({_token_re_string} \s*)* \] \s*)+ $', re.VERBOSE)

    corpus: Corpus
    literals: list[QueryElement]
    features: set[Feature]
    template: Template | None

    def __init__(self, corpus: Corpus, literals: Sequence[QueryElement]) -> None:
        self.corpus = corpus
        self.literals = list(literals)
        self.features = {
            lit.feature for query_element in self.literals
            for lit in get_query_literals(query_element)
        }

        # We precompute the associated query template. It raises a ValueError if it's not valid.
        if self.contains_disjunction():
            self.template = None
        elif self.is_negative():
            self.template = Template(
                [TemplateLiteral(lit.offset-self.min_offset(), lit.feature) for lit in self.negative_literals()],
            )
        else:
            self.template = Template(
                [TemplateLiteral(lit.offset-self.min_offset(), lit.feature) for lit in self.positive_literals()],
                [KnownLiteral(True, lit.offset-self.min_offset(), lit.feature, lit.value, corpus) for lit in self.negative_literals()],
            )


    def __str__(self) -> str:
        return '[' + ']&['.join(map(str, self.literals)) + ']'

    def __repr__(self) -> str:
        return f"Query({self.literals})"

    def __len__(self) -> int:
        return len(self.literals)

    def min_offset(self) -> int:
        return min(lit.offset for lit in self.literals)

    def max_offset(self) -> int:
        return max(lit.offset for lit in self.literals)

    def is_negative(self) -> bool:
        return not self.positive_literals()

    def positive_literals(self) -> list[KnownLiteral]:
        return [lit for lit in self.literals if isinstance(lit, KnownLiteral) if not lit.negative]

    def negative_literals(self) -> list[KnownLiteral]:
        return [lit for lit in self.literals if isinstance(lit, KnownLiteral) if lit.negative]

    def instance(self) -> Instance:
        if self.is_negative():
            return Instance([lit.value for lit in self.negative_literals()])
        else:
            return Instance([lit.value for lit in self.positive_literals()])

    def contains_disjunction(self) -> bool:
        return any(isinstance(lit, DisjunctiveGroup) for lit in self.literals)

    def contains_prefix(self) -> bool:
        return any(lit.is_prefix() for lit in self.literals)

    def expand(self) -> Iterable[Query]:
        groups = [group.literals for group in self.literals if isinstance(group, DisjunctiveGroup)]
        singles = [lit for lit in self.literals if isinstance(lit, KnownLiteral)]
        for group in itertools.product(*groups):
            yield Query(self.corpus, singles + list(group))

    def subqueries(self) -> Iterable[Query]:
        # Subqueries are generated in decreasing order of complexity
        for n in reversed(range(len(self))):
            for literals in itertools.combinations(self.literals, n+1):
                try:
                    yield Query(self.corpus, literals)
                except ValueError:
                    pass

    def subsumed_by(self, others: list[Query]) -> bool:
        other_literals = {lit for other_query in others for lit in other_query.literals}
        return set(self.literals).issubset(other_literals)

    def check_sentence(self, sent: int) -> bool:
        positions = self.corpus.sentence_positions(sent)
        min_offset = self.min_offset()
        max_offset = self.max_offset()
        return any(
            self.check_position(pos)
            for pos in range(positions.start - min_offset, positions.stop - max_offset)
        )

    # This function is not optimized
    def check_position(self, pos: int) -> bool:
        return all(
            lit.check_position(self.corpus, pos) for lit in self.literals
        )

    @staticmethod
    def _classify_value(value: str) -> Literal['normal', 'prefix', 'suffix', 'regex']:
        if value.isalnum():
            return 'normal'
        elif value.endswith('.*') and value[:-2].isalnum():
            return 'prefix'
        elif value.startswith('.*') and value[2:].isalnum():
            return 'suffix'
        else:
            return 'regex'

    @staticmethod
    def parse(corpus: Corpus, querystr: str, no_sentence_breaks: bool = False) -> Query:
        if not Query.fullq_regex.match(querystr):
            raise ValueError(f"Error in query: {querystr!r}")
        tokens = [tok.group() for tok in Query.query_regex.finditer(querystr)]
        query: list[QueryElement] = []
        for offset, token in enumerate(tokens):
            query_list: list[list[KnownLiteral]] = [[]]
            for match in Query.token_regex.finditer(token):
                separator, featstr, negated, valstr = match.groups()
                if separator == '|' and query_list[-1]:
                    query_list.append([])
                feature = Feature(featstr.lower().encode())
                negative = (negated == '!')
                value_type = Query._classify_value(valstr)
                if value_type == 'suffix':
                    try:
                        # Check that there is a reversed index, otherwise backoff to 'regex'
                        Index.get(corpus, Template([TemplateLiteral(0, reverse_feature(feature))]))
                    except FileNotFoundError:
                        value_type = 'regex'
                match value_type:
                    case 'normal':
                        value = FValue(valstr.encode())
                        symbol = corpus.find_symbol(feature, value)
                        query_list[-1].append(KnownLiteral(negative, offset, feature, symbol, corpus))
                    case 'prefix':
                        valstr = valstr.split('.*')[0]
                        value = FValue(valstr.encode())
                        symbol_range = corpus.find_symbols_by_prefix(feature, value)
                        query_list[-1].append(KnownLiteral(negative, offset, feature, symbol_range, corpus))
                    case 'suffix':
                        valstr = valstr.split('.*')[-1][::-1]
                        value = FValue(valstr.encode())
                        feature = reverse_feature(feature)
                        symbol_range = corpus.find_symbols_by_prefix(feature, value)
                        query_list[-1].append(KnownLiteral(negative, offset, feature, symbol_range, corpus))
                    case _:
                        regex_matches = corpus.find_symbols_by_regex(feature, valstr)
                        query_list[-1].append(KnownLiteral(negative, offset, feature, regex_matches, corpus))
            if len(query_list) > 1:
                query.extend(DisjunctiveGroup.create(literals) for literals in itertools.product(*query_list))
            elif query_list:
                query.extend(*query_list)
        if not no_sentence_breaks:
            svalue = corpus.find_symbol(SENTENCE, START)
            for offset in range(1, len(tokens)):
                query.append(KnownLiteral(True, offset, SENTENCE, SymbolList(svalue), corpus))
        if not query:
            raise ValueError(f"Found no matching query literals")
        assert not all(lit.negative for lit in query), "Cannot handle queries with only negative literals"
        return Query(corpus, query)
