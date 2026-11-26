"""Single list of artifact parsers, shared by the agent and the SME reply path."""
from __future__ import annotations

from typing import Optional

from src.parsers.base_parser import BaseParser
from src.parsers.sql_parser import SqlParser
from src.parsers.notebook_parser import NotebookParser
from src.parsers.dlt_parser import DltParser
from src.parsers.uc_catalog_parser import UcCatalogParser
from src.parsers.pbi_parser import PbiParser
from src.parsers.adf_parser import AdfParser
from src.parsers.control_table_parser import ControlTableParser
from src.parsers.text_doc_parser import TextDocParser

# Order matters: the first parser whose can_parse() accepts the artifact wins.
PARSERS: list[BaseParser] = [
    SqlParser(), NotebookParser(), DltParser(), UcCatalogParser(), PbiParser(), AdfParser(),
    ControlTableParser(),
    TextDocParser(),  # last: only claims documents no code/JSON parser wants
]


def find_parser(artifact: dict) -> Optional[BaseParser]:
    return next((p for p in PARSERS if p.can_parse(artifact)), None)
