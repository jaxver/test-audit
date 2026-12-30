import asyncio
import unittest
from unittest.mock import Mock
import pytest
from hypothesis import find
from pkg.service import Item, run
from pkg.tests.helpers import check_value
from pkg.tests.conftest import assert_shape

def test_nothing(): run(1)
def test_print_only():
    print(run(1))
def test_plain(): assert run(1) == (1,)
def test_raises():
    with pytest.raises(ValueError):
        Item.parse("x")
def _local(x): assert x == 1
def test_local_helper(): _local(run())
def _deep(x): _local(x)
def test_deep_helper(): _deep(run())
def test_imported_helper(): check_value(run())
def test_conftest_helper(): assert_shape(run(1))
def test_fixture_helper(verifier): verifier(run())
def test_validate(): validate_references(run())
def test_wait(): asyncio.run(asyncio.wait_for(run(), timeout=1))
def test_find(): find(None, lambda x: run(x))
def test_raise_assertion():
    if run():
        raise AssertionError("bad")
def test_side_effect():
    hook = Mock(side_effect=AssertionError)
    run(hook)
def test_mock_assert():
    hook = Mock()
    run(hook)
    hook.assert_called_once()
def test_accept_path():
    Item().validate()
def test_reject_path():
    with pytest.raises(ValueError):
        Item().validate()

class Unit(unittest.TestCase):
    def test_assert_equal(self): self.assertEqual(run(), ())
    def test_nothing(self): run()

class TestGroup:
    def test_method_without_assert(self):
        run(2)
