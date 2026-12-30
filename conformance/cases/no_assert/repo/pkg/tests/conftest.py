import pytest

def assert_shape(x):
    assert x == (1,)

@pytest.fixture
def verifier():
    def verify(x):
        assert x == 1
    return verify
