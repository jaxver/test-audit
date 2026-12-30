import pytest
from pkg.service import run

@pytest.mark.xfail(reason="bug")
def test_loose(): assert run() == 1

@pytest.mark.xfail(strict=True, reason="bug")
def test_strict(): assert run() == 1

@pytest.mark.xfail(raises=KeyError)
def test_raises(): assert run() == 1
