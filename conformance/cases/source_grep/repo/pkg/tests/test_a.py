import inspect
from pathlib import Path
from pkg import service

ROOT = Path(__file__).resolve().parents[1]

def test_grep_source():
    text = (ROOT / "service.py").read_text()
    assert "def run" in text
    assert "print(" not in text

def test_getsource():
    assert "return" in inspect.getsource(service.run)

def test_clean_repo_lint():
    for path in ROOT.rglob("*.py"):
        assert "breakpoint(" not in path.read_text()

def test_clean_runs_code():
    assert service.run(1) == (1,)
