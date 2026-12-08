"""SSRF-safe HTTP fetching for user-supplied URLs.

Every URL (including every redirect target) passes the same policy:

* Only ``http``/``https``; no ``user:pass@`` credentials; no backslashes, whitespace or
  control characters; at most MAX_URL_LENGTH characters; ports limited to ALLOWED_PORTS.
* The hostname is IDNA-normalized, lower-cased and stripped of a trailing dot.
  Internal names (``localhost``, ``*.local``, ``*.internal``, metadata names, ...) and
  single-label names are rejected. Numeric spellings that some resolvers accept
  (``2130706433``, ``0x7f000001``, ``0177.0.0.1``, ``127.1``) are rejected outright.
* DNS is resolved by this module and **every** returned address must be public
  (private, loopback, link-local, multicast, reserved, shared, documentation and
  IPv6 forms that embed such IPv4 addresses are refused). A mix of public and
  private answers is refused.
* The connection is made to the exact IP address that was validated (pinned), with
  the original hostname sent in the Host header and used for TLS SNI and certificate
  verification. There is no second DNS lookup, so DNS rebinding between check and
  use cannot redirect the connection.
* Redirects are never followed automatically. Each hop is re-validated with the full
  policy above, limited to MAX_REDIRECTS, and loops are detected.
* The body is read with a total time budget (checked after every network read, so
  the worst case is the budget plus one read timeout of at most 10 s) and a byte cap
  that applies both to the bytes received and to the decompressed output
  (gzip/deflate only, decompressed incrementally with bounded output), so
  compression cannot bypass the cap.

Environment proxies are not used: urllib3 connects directly.
"""

from __future__ import annotations

import concurrent.futures
import ipaddress
import logging
import re
import socket
import time
import zlib
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

import certifi
import urllib3

logger = logging.getLogger("news_detector.netguard")

ALLOWED_SCHEMES = ("http", "https")
ALLOWED_PORTS = frozenset({80, 443, 8080, 8443})
MAX_URL_LENGTH = 2048
MAX_REDIRECTS = 5
DNS_TIMEOUT_SECONDS = 5.0
_MAX_IPS_TRIED = 2
_CHUNK_BYTES = 64 * 1024

_BLOCKED_HOSTNAMES = frozenset({
    "localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback",
    "metadata", "metadata.google.internal", "instance-data", "kubernetes",
})
_BLOCKED_SUFFIXES = (
    ".localhost", ".local", ".localdomain", ".internal", ".intranet", ".lan", ".home",
    ".home.arpa", ".arpa", ".corp", ".private", ".svc",
)
_NUMERIC_HOST_RE = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)(?:\.(?:0x[0-9a-f]*|[0-9]+))*\.?$")
_HOST_CHARS_RE = re.compile(r"^[a-z0-9.\-_]+$")
_FORBIDDEN_URL_CHARS_RE = re.compile(r"[\s\\\x00-\x1f\x7f]")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")

_DNS_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="dns")


class FetchError(Exception):
    """A fetch was refused or failed. ``user_message`` is safe to show to users."""

    def __init__(self, user_message: str, *, kind: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.kind = kind


@dataclass(frozen=True)
class Target:
    url: str                 # normalized URL
    scheme: str
    host: str                # IDNA/ASCII hostname or IP literal (no brackets)
    port: int
    request_target: str      # path + query sent in the request line
    host_header: str


@dataclass(frozen=True)
class FetchResult:
    body: bytes
    final_url: str
    content_type: str


# --------------------------------------------------------------------- IP policy


def is_public_ip(ip: "ipaddress.IPv4Address | ipaddress.IPv6Address | str") -> bool:
    """True only for globally routable unicast addresses.

    ``ipaddress.is_global`` alone is not enough: it is True for multicast and for
    NAT64 addresses that embed 127.0.0.1, and its details vary across Python versions.
    """
    if isinstance(ip, str):
        try:
            ip = ipaddress.ip_address(ip)
        except ValueError:
            return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.scope_id:
            return False
        if ip.ipv4_mapped is not None:
            return is_public_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            return is_public_ip(ip.sixtofour)
        if ip.teredo is not None or ip in _NAT64_LOCAL or ip in _IPV4_COMPATIBLE:
            return False
        if ip in _NAT64:
            return is_public_ip(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if ip.is_site_local:
            return False
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


# ------------------------------------------------------------------- URL policy


def _invalid(message: str = "That doesn't look like a valid web link.") -> FetchError:
    return FetchError(message, kind="invalid_url")


def _blocked() -> FetchError:
    return FetchError("This link points to a private or internal network address, which "
                      "isn't allowed. Please use a public news website.", kind="blocked")


def _normalize_host(raw_host: str) -> str:
    host = raw_host.strip().rstrip(".").lower()
    if not host or ".." in host or "%" in host:
        raise _invalid()
    if ":" in host:  # IPv6 literal (brackets already removed by urlsplit)
        return host
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise _invalid()
    if len(host) > 253 or not _HOST_CHARS_RE.match(host):
        raise _invalid()
    if any(not label or len(label) > 63 for label in host.split(".")):
        raise _invalid()
    return host


def _check_host_policy(host: str) -> None:
    """Reject internal names and unusual numeric forms before any DNS lookup."""
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not is_public_ip(literal):
            raise _blocked()
        return
    if _NUMERIC_HOST_RE.match(host):
        # Decimal/hex/octal/short IPv4 spellings ("2130706433", "0x7f.1", "0177.0.0.1").
        raise FetchError("Numeric web addresses in that format aren't supported. Please use "
                         "the site's normal address.", kind="blocked")
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_SUFFIXES):
        raise _blocked()
    if "." not in host:
        raise _invalid()


def normalize_url(raw: str) -> Target:
    """Parse and normalize a user-supplied URL without any network access."""
    text = (raw or "").strip()
    if not text:
        raise _invalid("Please enter a link to analyze.")
    if len(text) > MAX_URL_LENGTH:
        raise _invalid("That link is too long.")
    if _FORBIDDEN_URL_CHARS_RE.search(text):
        raise _invalid("That link contains spaces or invalid characters. Please check it.")
    if text.startswith("//"):
        text = "https:" + text
    elif not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", text):
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:(?!\d)", text):  # mailto:, javascript:, ...
            raise _invalid("Only http:// and https:// links are supported.")
        text = "https://" + text

    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise _invalid()
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise _invalid("Only http:// and https:// links are supported.")
    if "@" in parts.netloc:
        raise _invalid("Links containing a username or password aren't supported.")
    if not parts.hostname:
        raise _invalid()

    host = _normalize_host(parts.hostname)
    _check_host_policy(host)

    default_port = 443 if scheme == "https" else 80
    effective_port = default_port if port is None else port  # ":0" must not mean default
    if effective_port not in ALLOWED_PORTS:
        raise FetchError("Links to that port aren't supported. Please use the site's normal "
                         "address.", kind="blocked")

    netloc_host = f"[{host}]" if ":" in host else host
    netloc = netloc_host if effective_port == default_port else f"{netloc_host}:{effective_port}"
    path = parts.path or "/"
    url = urlunsplit((scheme, netloc, path, parts.query, ""))
    request_target = path + (f"?{parts.query}" if parts.query else "")
    return Target(url=url, scheme=scheme, host=host, port=effective_port,
                  request_target=request_target, host_header=netloc)


# -------------------------------------------------------------------------- DNS


def resolve_host(host: str, port: int, timeout: float = DNS_TIMEOUT_SECONDS) -> list[str]:
    """Resolve to a de-duplicated list of IP strings (system resolver, with a timeout)."""
    future = _DNS_POOL.submit(socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM)
    try:
        infos = future.result(timeout=max(0.1, min(timeout, DNS_TIMEOUT_SECONDS)))
    except concurrent.futures.TimeoutError:
        raise FetchError("Looking up that website took too long.", kind="timeout")
    except (socket.gaierror, UnicodeError, OSError):
        raise FetchError("That website could not be found. Check the link.", kind="network")
    ips: list[str] = []
    for info in infos:
        address = str(info[4][0]).split("%")[0]
        if address not in ips:
            ips.append(address)
    return ips


def resolve_public_ips(target: Target, timeout: float = DNS_TIMEOUT_SECONDS) -> list[str]:
    """Return the target's addresses, refusing if ANY of them is not public."""
    try:
        literal = ipaddress.ip_address(target.host)
    except ValueError:
        literal = None
    if literal is not None:
        return [str(literal)]
    ips = resolve_host(target.host, target.port, timeout)
    if not ips:
        raise FetchError("That website could not be found. Check the link.", kind="network")
    if not all(is_public_ip(ip) for ip in ips):
        logger.warning("Blocked URL whose DNS answers include a non-public address")
        raise _blocked()
    return ips


# ----------------------------------------------------------------------- fetch


def _open(target: Target, ip: str, headers: dict, deadline: float):
    """Open a connection pinned to ``ip``. Returns (response, pool)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise FetchError("The website took too long to respond.", kind="timeout")
    timeout = urllib3.Timeout(connect=min(5.0, remaining), read=min(10.0, remaining))
    if target.scheme == "https":
        pool = urllib3.HTTPSConnectionPool(
            ip, target.port, timeout=timeout, retries=False, maxsize=1,
            cert_reqs="CERT_REQUIRED", ca_certs=certifi.where(),
            assert_hostname=target.host, server_hostname=target.host,
        )
    else:
        pool = urllib3.HTTPConnectionPool(ip, target.port, timeout=timeout, retries=False,
                                          maxsize=1)
    try:
        response = pool.urlopen(
            "GET", target.request_target, headers={**headers, "Host": target.host_header},
            redirect=False, retries=False, preload_content=False, decode_content=False,
            assert_same_host=False,
        )
    except BaseException:
        pool.close()
        raise
    return response, pool


def _connect(target: Target, ips: list[str], headers: dict, deadline: float):
    last_error: Optional[BaseException] = None
    for ip in ips[:_MAX_IPS_TRIED]:
        try:
            return _open(target, ip, headers, deadline)
        except (urllib3.exceptions.ConnectTimeoutError,
                urllib3.exceptions.NewConnectionError) as exc:
            last_error = exc
            continue
        except urllib3.exceptions.SSLError:
            raise FetchError("A secure connection to that website could not be "
                             "established.", kind="network")
        except urllib3.exceptions.TimeoutError:
            raise FetchError("The website took too long to respond.", kind="timeout")
        except (urllib3.exceptions.HTTPError, OSError):
            raise FetchError("Could not connect to that website. Check the link and your "
                             "connection.", kind="network")
    # NewConnectionError subclasses ConnectTimeoutError in urllib3 2, so test it first.
    if (isinstance(last_error, urllib3.exceptions.ConnectTimeoutError)
            and not isinstance(last_error, urllib3.exceptions.NewConnectionError)):
        raise FetchError("The website took too long to respond.", kind="timeout")
    raise FetchError("Could not connect to that website. Check the link and your "
                     "connection.", kind="network")


class _Decoder:
    """Incremental gzip/deflate decoding with a hard cap on output size."""

    def __init__(self, encoding: str) -> None:
        self.encoding = encoding
        if encoding in ("gzip", "x-gzip"):
            self._obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
        else:
            self._obj = zlib.decompressobj(zlib.MAX_WBITS)
        self._first = True

    def _decompress(self, data: bytes, limit: int) -> bytes:
        try:
            return self._obj.decompress(data, limit)
        except zlib.error:
            if self.encoding == "deflate" and self._first:  # raw deflate without zlib header
                self._obj = zlib.decompressobj(-zlib.MAX_WBITS)
                self._first = False
                return self._obj.decompress(data, limit)
            raise

    def feed(self, data: bytes, room: int) -> list[bytes]:
        out = [self._decompress(data, room + 1)]
        self._first = False
        produced = len(out[0])
        while self._obj.unconsumed_tail and produced <= room:
            piece = self._obj.decompress(self._obj.unconsumed_tail, room - produced + 1)
            if not piece:
                break
            out.append(piece)
            produced += len(piece)
        return out


def _read_body(response, deadline: float, max_bytes: int) -> bytes:
    encoding = (response.headers.get("Content-Encoding") or "").strip().lower()
    if encoding in ("", "identity"):
        decoder = None
    elif encoding in ("gzip", "x-gzip", "deflate"):
        decoder = _Decoder(encoding)
    else:
        raise FetchError("This page uses a compression format that isn't supported.",
                         kind="unsupported_content")

    too_large = FetchError("This page is too large to analyze.", kind="too_large")
    read1 = getattr(response, "read1", None)
    output: list[bytes] = []
    received = produced = 0
    try:
        while True:
            if time.monotonic() > deadline:
                raise FetchError("The website took too long to send the page.",
                                 kind="timeout")
            # read1 returns after a single network read, so the deadline is checked
            # after every read; a server trickling bytes cannot hold the request open.
            if read1 is not None:
                chunk = read1(_CHUNK_BYTES, decode_content=False)
            else:  # urllib3 < 2
                chunk = response.read(1024, decode_content=False)
            if not chunk:
                break
            received += len(chunk)
            if received > max_bytes:
                raise too_large
            pieces = decoder.feed(chunk, max_bytes - produced) if decoder else [chunk]
            for piece in pieces:
                produced += len(piece)
                if produced > max_bytes:
                    raise too_large
                output.append(piece)
        if decoder is not None:
            if decoder._obj.unconsumed_tail:  # never flush() unbounded pending input
                raise too_large
            tail = decoder._obj.flush()
            produced += len(tail)
            if produced > max_bytes:
                raise too_large
            output.append(tail)
    except zlib.error:
        raise FetchError("The page could not be decoded.", kind="network")
    except (urllib3.exceptions.TimeoutError, TimeoutError):
        raise FetchError("The website took too long to send the page.", kind="timeout")
    except (urllib3.exceptions.HTTPError, OSError):
        raise FetchError("The download was interrupted.", kind="network")
    return b"".join(output)


def _http_error_message(status: int) -> str:
    if status in (401, 402, 403):
        return ("The website refused access to this page (it may require a login, have a "
                "paywall, or block automated readers).")
    if status in (404, 410):
        return "That page could not be found (the link may be broken or removed)."
    if status == 429:
        return "The website is limiting requests right now. Please try again later."
    if status >= 500:
        return f"The website returned a server error (HTTP {status}). Please try again later."
    return f"The website returned an error (HTTP {status})."


def safe_get(
    url: str,
    *,
    headers: dict,
    max_bytes: int,
    total_seconds: float,
    accepted_content_types: tuple[str, ...],
) -> FetchResult:
    """GET a user-supplied URL under the SSRF policy. Raises FetchError."""
    deadline = time.monotonic() + total_seconds
    current = url
    visited: set[str] = set()
    for hop in range(MAX_REDIRECTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FetchError("The website took too long to respond.", kind="timeout")
        try:
            target = normalize_url(current)
            ips = resolve_public_ips(target, remaining)
        except FetchError as exc:
            if hop and exc.kind in ("blocked", "invalid_url"):
                raise FetchError("The link redirected to an address that isn't allowed.",
                                 kind="blocked_redirect")
            raise
        if target.url in visited:
            raise FetchError("The link redirects in a loop.", kind="redirect_loop")
        visited.add(target.url)

        response, pool = _connect(target, ips, headers, deadline)
        try:
            status = response.status
            if status in (301, 302, 303, 307, 308):
                location = (response.headers.get("Location") or "").strip()
                if not location:
                    raise FetchError("The link redirected without a destination.",
                                     kind="network")
                try:
                    current = urljoin(target.url, location)
                except ValueError:
                    raise FetchError("The link redirected to an address that isn't "
                                     "allowed.", kind="blocked_redirect")
                continue
            if status >= 400:
                raise FetchError(_http_error_message(status), kind="http_error")
            if status != 200:
                raise FetchError(f"The website returned an unexpected response (HTTP "
                                 f"{status}).", kind="http_error")

            content_type = (response.headers.get("Content-Type") or "").lower()
            if content_type and not any(t in content_type for t in accepted_content_types):
                # Server-controlled: keep only MIME-type characters before showing it.
                kind = re.sub(r"[^a-z0-9.+/-]", "", content_type.split(";")[0])[:60] or "unknown"
                raise FetchError(f"This link points to a file ({kind}), not a news article "
                                 "page.", kind="unsupported_content")
            declared = (response.headers.get("Content-Length") or "").strip()
            if declared.isdigit() and int(declared) > max_bytes:
                raise FetchError("This page is too large to analyze.", kind="too_large")

            body = _read_body(response, deadline, max_bytes)
            return FetchResult(body=body, final_url=target.url, content_type=content_type)
        finally:
            response.release_conn()
            pool.close()
    raise FetchError("The link redirects too many times.", kind="too_many_redirects")
