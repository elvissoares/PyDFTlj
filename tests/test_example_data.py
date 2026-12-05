"""The data files of the examples (examples/data) are CSV files with '#' header lines that describe the data and give
its source, readable with pandas.read_csv(path, comment='#').

Run with:  python -m pytest tests/test_example_data.py
"""
from pathlib import Path

import pandas as pd
import pytest

DATA = Path(__file__).resolve().parents[1] / 'examples' / 'data'
FILES = sorted(p for p in DATA.rglob('*') if p.is_file() and p.name != 'README.md')


def test_only_csv_files():
    assert FILES, 'no data files found'
    assert [p.name for p in FILES if p.suffix != '.csv'] == []


@pytest.mark.parametrize('path', FILES, ids=lambda p: str(p.relative_to(DATA)))
def test_csv_reads_and_has_header(path):
    header = [l for l in path.read_text().splitlines() if l.startswith('#')]
    assert header, 'no description lines'
    assert any(k in ' '.join(header) for k in ('Reference', 'Source')), 'no source line'
    df = pd.read_csv(path, comment='#')
    assert len(df) > 0 and df.shape[1] >= 2
    assert not any(c.startswith('Unnamed') for c in df.columns)
    assert not df.isna().all().any(), 'a column is empty'
