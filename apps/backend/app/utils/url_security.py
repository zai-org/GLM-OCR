"""
出站地址校验

上传接口允许调用方通过 `custom_url` 指定 OCR 服务地址，这个值完全由请求方控制。
如果不做校验，后端会被诱导去请求回环、内网或云厂商元数据地址（SSRF），
并且可以借助 `http://user:pass@host` 之类的写法把凭据带进日志。
本模块只做一件事：判断一个调用方给出的 URL 是否允许作为出站目标。
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urlsplit

#: 只允许明文/加密的 HTTP。file、gopher、ftp、data 等协议一律拒绝。
ALLOWED_SCHEMES = frozenset({"http", "https"})

#: URL 长度上限，避免超长输入进入解析与日志。
MAX_URL_LENGTH = 2048

#: 常见的内网/元数据主机名，即使 DNS 解析暂时失败也直接拒绝。
BLOCKED_HOSTNAMES = frozenset({"localhost", "metadata", "metadata.google.internal"})

BLOCKED_HOSTNAME_SUFFIXES = (".localhost", ".local", ".internal", ".localdomain")


class UnsafeUrlError(ValueError):
    """调用方给出的 URL 不是允许的出站目标。"""


@dataclass(frozen=True)
class _Target:
    scheme: str
    host: str
    port: int


def _is_public_address(address: str) -> bool:
    """判断解析结果是否为可对外访问的地址。"""
    ip = ipaddress.ip_address(address)
    if ip.version == 6 and ip.ipv4_mapped is not None:
        # ::ffff:127.0.0.1 这类映射地址按 IPv4 语义判断，否则会被 is_global 放过。
        ip = ip.ipv4_mapped
    if ip.is_private or ip.is_loopback or ip.is_link_local:
        return False
    if ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return False
    return ip.is_global


def _resolve(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError) as exc:
        raise UnsafeUrlError(f"无法解析 custom_url 的主机名: {host}") from exc
    return sorted({str(info[4][0]) for info in infos})


def _parse(url: str) -> _Target:
    if not isinstance(url, str):
        raise UnsafeUrlError("custom_url 必须是字符串")
    candidate = url.strip()
    if not candidate:
        raise UnsafeUrlError("custom_url 不能为空")
    if len(candidate) > MAX_URL_LENGTH:
        raise UnsafeUrlError(f"custom_url 长度不能超过 {MAX_URL_LENGTH} 个字符")
    # 控制字符（含 CR/LF）会被下游 HTTP 客户端误解析成额外的头或请求行。
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in candidate):
        raise UnsafeUrlError("custom_url 不能包含控制字符")

    parts = urlsplit(candidate)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UnsafeUrlError(
            f"custom_url 只支持 http/https，收到: {scheme or '(缺失)'}"
        )
    if parts.username is not None or parts.password is not None:
        raise UnsafeUrlError("custom_url 不能携带用户名或口令")
    host = parts.hostname
    if not host:
        raise UnsafeUrlError("custom_url 缺少主机名")
    try:
        port = parts.port
    except ValueError as exc:
        raise UnsafeUrlError("custom_url 的端口不合法") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    return _Target(scheme=scheme, host=host.rstrip(".").lower(), port=port)


def _check_host(host: str, allow_private: bool) -> None:
    if allow_private:
        return
    if host in BLOCKED_HOSTNAMES or host.endswith(BLOCKED_HOSTNAME_SUFFIXES):
        raise UnsafeUrlError(f"custom_url 不允许指向本机或内网主机: {host}")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not _is_public_address(str(literal)):
            raise UnsafeUrlError(f"custom_url 不允许指向内网或保留地址: {host}")
        return
    addresses = _resolve(host, 0)
    if not addresses:
        raise UnsafeUrlError(f"无法解析 custom_url 的主机名: {host}")
    for address in addresses:
        if not _is_public_address(address):
            raise UnsafeUrlError(
                f"custom_url 的主机 {host} 解析到内网或保留地址: {address}"
            )


def validate_custom_url(url: str, *, allow_private: bool = False) -> str:
    """校验调用方提供的 OCR 服务地址，返回可安全使用的 URL。

    Args:
        url: 请求方提交的 `custom_url`。
        allow_private: 是否允许内网地址。仅在部署方明确开启时使用，
            用于私有化部署把 OCR 服务放在内网的场景。

    Raises:
        UnsafeUrlError: 协议、凭据、主机名或解析结果不被允许。
    """
    target = _parse(url)
    _check_host(target.host, allow_private)
    return url.strip()
