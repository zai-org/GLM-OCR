"""`custom_url` must not let a caller turn the backend into an internal proxy."""

import socket

import pytest

from app.utils import url_security
from app.utils.url_security import UnsafeUrlError, validate_custom_url

RESOLVED = {
    "ocr.example.com": ["93.184.216.34"],
    "example.com": ["93.184.216.34"],
    "internal.attacker.test": ["10.0.0.7"],
    "mixed.attacker.test": ["93.184.216.34", "169.254.169.254"],
}


@pytest.fixture(autouse=True)
def pinned_dns(monkeypatch):
    """Keep the checks offline and deterministic."""

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host in RESOLVED:
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0))
                for address in RESOLVED[host]
            ]
        raise socket.gaierror(f"no such host: {host}")

    monkeypatch.setattr(url_security.socket, "getaddrinfo", fake_getaddrinfo)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "gopher://127.0.0.1:6379/_INFO",
        "ftp://example.com/parse",
        "data:text/plain,hello",
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:5002/glmocr/parse",
        "http://[::1]:5002/",
        "http://[::ffff:127.0.0.1]/",
        "http://0.0.0.0:5002/",
        "http://10.1.2.3/parse",
        "http://192.168.1.10:5002/parse",
        "http://100.64.0.1/parse",
        "http://user:pass@example.com/parse",
        "http://example.com\r\nX-Injected: 1/parse",
        "http://localhost:5002/glmocr/parse",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://internal.attacker.test/parse",
        "http://mixed.attacker.test/parse",
        "http://unresolvable.attacker.test/parse",
        "",
        "   ",
        "http:///parse",
        "http://example.com:99999/parse",
    ],
)
def test_unsafe_custom_urls_are_rejected(url):
    with pytest.raises(UnsafeUrlError):
        validate_custom_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://ocr.example.com/parse",
        "http://example.com:8080/parse",
        "https://93.184.216.34/parse",
    ],
)
def test_public_custom_urls_are_accepted(url):
    assert validate_custom_url(url) == url


def test_private_targets_require_explicit_opt_in():
    with pytest.raises(UnsafeUrlError):
        validate_custom_url("http://127.0.0.1:5002/parse")
    assert (
        validate_custom_url("http://127.0.0.1:5002/parse", allow_private=True)
        == "http://127.0.0.1:5002/parse"
    )


def test_upload_rejects_internal_custom_url(client, png_bytes):
    response = client.post(
        "/api/v1/tasks/upload",
        files={"file": ("input.png", png_bytes, "image/png")},
        data={"custom_url": "http://169.254.169.254/latest/meta-data/"},
    )
    assert response.status_code == 400
    assert "custom_url" in response.json()["detail"]


def test_upload_accepts_public_custom_url(client, png_bytes):
    response = client.post(
        "/api/v1/tasks/upload",
        files={"file": ("input.png", png_bytes, "image/png")},
        data={"custom_url": "https://ocr.example.com/parse"},
    )
    assert response.status_code == 201
    assert response.json()["success"] is True
