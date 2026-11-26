"""Les scripts PowerShell doivent rester en ASCII pur : Windows PowerShell 5.1 lit
les .ps1 sans BOM en ANSI, et un caractere comme le tiret long casse le parsing."""

from pathlib import Path

import pytest

SCRIPTS = sorted((Path(__file__).parents[1] / "scripts").glob("*.ps1"))


@pytest.mark.parametrize("path", SCRIPTS, ids=[p.name for p in SCRIPTS])
def test_ps1_is_ascii(path):
    data = path.read_bytes()
    bad = [(i, b) for i, b in enumerate(data) if b > 127]
    assert not bad, f"{path.name}: octets non-ASCII aux positions {bad[:5]}"
