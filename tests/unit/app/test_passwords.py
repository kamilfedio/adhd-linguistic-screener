import pytest

from adhd_screener.app.passwords import hash_password, verify_password

pytestmark = pytest.mark.unit


def test_a_hash_round_trips() -> None:
    stored = hash_password("pw", b"salt")
    assert stored.startswith(b"salt".hex() + "$")
    assert verify_password("pw", stored)


def test_a_wrong_password_is_refused() -> None:
    assert not verify_password("other", hash_password("pw", b"salt"))


def test_the_salt_changes_the_hash() -> None:
    assert hash_password("pw", b"a") != hash_password("pw", b"b")


@pytest.mark.parametrize("stored", ["", "$", "abcd", "abcd$", "zz$00", "$00"])
def test_an_empty_or_malformed_stored_value_refuses(stored: str) -> None:
    assert not verify_password("", stored)
    assert not verify_password("pw", stored)
