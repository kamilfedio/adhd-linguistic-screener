import hashlib
import hmac


def hash_password(password: str, salt: bytes) -> str:
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """False for an empty or malformed `stored` (`salt_hex$scrypt_hex`)."""
    salt, _, digest = stored.partition("$")
    try:
        salt_bytes = bytes.fromhex(salt)
    except ValueError:
        return False
    return bool(digest) and hmac.compare_digest(
        hash_password(password, salt_bytes), stored
    )
