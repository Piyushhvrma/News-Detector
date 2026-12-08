"""SSRF, DNS, redirect and download-safety tests for core.netguard.

DNS and the transport are faked (``fake_net``), except for the tests marked
"real socket", which talk to a local server through the real IP-pinned urllib3
transport with the address policy relaxed for that server only. Nothing here
needs internet access.
"""

from __future__ import annotations

import gzip
import http.server
import ipaddress
import socket
import threading
import time
import zlib

import pytest

import core.netguard as netguard
from core.netguard import FetchError, is_public_ip, normalize_url, safe_get
from tests.conftest import FakeHTTPResponse

HEADERS = {"User-Agent": "test", "Accept-Encoding": "gzip, deflate"}
ACCEPTED = ("text/html", "application/xhtml+xml", "text/plain")
CAP = 1024 * 1024


def get(url, *, max_bytes=CAP, total_seconds=20):
    return safe_get(url, headers=HEADERS, max_bytes=max_bytes, total_seconds=total_seconds,
                    accepted_content_types=ACCEPTED)


def redirect(location, status=302):
    headers = {"Location": location} if location is not None else {}
    return FakeHTTPResponse(status=status, headers=headers)


# --------------------------------------------------------------- IP classification

@pytest.mark.parametrize("ip", [
    "127.0.0.1", "127.255.255.254", "0.0.0.0", "10.1.2.3", "172.16.0.1", "172.31.255.255",
    "192.168.0.1", "169.254.169.254", "100.64.0.1", "100.100.100.200", "192.0.0.1",
    "192.0.2.1", "198.18.0.1", "198.51.100.1", "203.0.113.1", "224.0.0.1", "239.1.1.1",
    "240.0.0.1", "255.255.255.255",
    "::", "::1", "fe80::1", "fc00::1", "fd00:ec2::254", "ff02::1", "ff0e::1",
    "::ffff:127.0.0.1", "::ffff:10.0.0.1", "::ffff:169.254.169.254", "::127.0.0.1",
    "64:ff9b::7f00:1", "64:ff9b::a00:1", "64:ff9b:1::1", "2002:7f00:1::", "2002:a00:1::",
    "2001::1", "2001:db8::1", "fec0::1", "100::1",
])
def test_non_public_addresses_are_rejected(ip):
    assert is_public_ip(ip) is False
    assert is_public_ip(ipaddress.ip_address(ip)) is False


@pytest.mark.parametrize("ip", ["93.184.216.34", "8.8.8.8", "1.1.1.1", "2606:4700::1111",
                                "2001:4860:4860::8888", "::ffff:8.8.8.8",
                                "64:ff9b::808:808"])
def test_public_addresses_are_accepted(ip):
    assert is_public_ip(ip) is True


def test_garbage_is_not_an_ip():
    assert is_public_ip("not-an-ip") is False


# --------------------------------------------------------------- static URL policy

BLOCKED_URLS = [
    # loopback / unspecified, in every spelling
    "http://localhost/", "http://LOCALHOST/", "http://localhost./", "http://LocalHost.:80/",
    "http://foo.localhost/", "http://127.0.0.1/", "http://127.0.0.1.:80/", "http://0.0.0.0/",
    "http://[::1]/", "http://[::]/", "http://[0:0:0:0:0:0:0:1]/",
    # decimal / hex / octal / short IPv4 forms accepted by some resolvers
    "http://2130706433/", "http://0x7f000001/", "http://0x7f.0x0.0x0.0x1/",
    "http://0177.0.0.1/", "http://017700000001/", "http://127.1/", "http://127.0.1/",
    "http://0/", "http://10.1/",
    # private, link-local, CGNAT, multicast, reserved, broadcast
    "http://10.0.0.1/", "http://172.16.5.4/", "http://192.168.1.1/", "http://100.64.0.1/",
    "http://224.0.0.1/", "http://240.0.0.1/", "http://255.255.255.255/",
    "http://[fe80::1]/", "http://[fc00::1]/", "http://[fd12:3456::1]/", "http://[ff02::1]/",
    # IPv4 embedded in IPv6
    "http://[::ffff:127.0.0.1]/", "http://[::ffff:7f00:1]/", "http://[::ffff:169.254.169.254]/",
    "http://[64:ff9b::7f00:1]/", "http://[2002:7f00:1::]/", "http://[::127.0.0.1]/",
    # cloud metadata endpoints
    "http://169.254.169.254/latest/meta-data/", "http://[fd00:ec2::254]/",
    "http://metadata.google.internal/computeMetadata/v1/", "http://metadata/",
    "http://100.100.100.200/latest/meta-data/", "http://instance-data/",
    # internal names
    "http://printer.local/", "http://db.internal/", "http://router.lan/", "http://nas.home/",
    "http://svc.cluster.svc/", "http://x.corp/", "http://kubernetes/",
    "http://host.home.arpa/", "http://1.0.0.127.in-addr.arpa/",
    # IDN that normalizes to an internal name
    "http://ⓛⓞⓒⓐⓛⓗⓞⓢⓣ/", "http://ｌｏｃａｌｈｏｓｔ/",
    # disallowed ports
    "http://example.com:22/", "http://example.com:6379/", "https://example.com:8000/",
    "http://example.com:0/",
]


@pytest.mark.parametrize("url", BLOCKED_URLS)
def test_internal_targets_are_refused_before_any_dns_or_connection(fake_net, url):
    with pytest.raises(FetchError) as info:
        get(url)
    assert info.value.kind in ("blocked", "invalid_url")
    assert fake_net.lookups == [] and fake_net.opened == []


@pytest.mark.parametrize("url", [
    "http://user:pass@example.com/", "http://user@example.com/",
    "http://example.com@127.0.0.1/", "http://127.0.0.1#@example.com/",
    "http://exa\\mple.com/", "http://example.com\\@127.0.0.1/",
    "http://exa mple.com/", "http://example.com/\x00", "http://example.com\t/",
    "javascript:alert(1)", "data:text/html,<script>alert(1)</script>",
    "file:///etc/passwd", "ftp://example.com/", "gopher://127.0.0.1:70/",
    "dict://127.0.0.1:11211/", "ldap://example.com/", "http://", "http:///path",
    "http://[::1/", "http://[fe80::1%25eth0]/", "http://example..com/", "http://-/",
    "http://intranet/", "http://" + "a" * 64 + ".com/", "https://example.com/" + "a" * 2100,
    "http://example.com:99999/", "http://example.com:abc/", "http://ex%41mple.com/",
])
def test_malformed_or_tricky_urls_are_refused(fake_net, url):
    with pytest.raises(FetchError) as info:
        get(url)
    assert info.value.kind in ("invalid_url", "blocked")
    assert fake_net.opened == []


@pytest.mark.parametrize("raw, url, host", [
    ("Example.COM", "https://example.com/", "example.com"),
    ("https://example.com./a?b=1#frag", "https://example.com/a?b=1", "example.com"),
    ("http://bücher.de/x", "http://xn--bcher-kva.de/x", "xn--bcher-kva.de"),
    ("https://[2606:4700::1111]/", "https://[2606:4700::1111]/", "2606:4700::1111"),
    ("http://93.184.216.34:8080/", "http://93.184.216.34:8080/", "93.184.216.34"),
])
def test_public_urls_are_normalized(raw, url, host):
    target = normalize_url(raw)
    assert (target.url, target.host) == (url, host)


# --------------------------------------------------------------------- DNS policy

@pytest.mark.parametrize("answers", [
    ["127.0.0.1"], ["10.0.0.8"], ["169.254.169.254"], ["::1"], ["fd00::5"],
    ["::ffff:127.0.0.1"], ["93.184.216.34", "10.0.0.8"], ["2606:4700::1", "fe80::1"],
])
def test_hostnames_resolving_to_internal_addresses_are_blocked(fake_net, answers):
    fake_net.dns["rebind.example"] = answers
    with pytest.raises(FetchError) as info:
        get("https://rebind.example/")
    assert info.value.kind == "blocked"
    assert fake_net.opened == []


def test_connection_is_pinned_to_the_validated_address(fake_net, monkeypatch):
    """DNS rebinding: a second lookup would return 127.0.0.1, but there is none."""
    answers = [["93.184.216.34"], ["127.0.0.1"]]

    def rebinding_resolver(host, port, timeout=None):
        fake_net.lookups.append(host)
        return answers.pop(0)

    monkeypatch.setattr(netguard, "resolve_host", rebinding_resolver)
    get("https://news.example/story")
    assert fake_net.lookups == ["news.example"]
    assert fake_net.opened == [("93.184.216.34", 443, "news.example", "/story")]


def test_dns_failure_and_empty_answer(fake_net):
    fake_net.dns["gone.example"] = None
    with pytest.raises(FetchError) as info:
        get("https://gone.example/")
    assert info.value.kind == "network"
    fake_net.dns["empty.example"] = []
    with pytest.raises(FetchError) as info:
        get("https://empty.example/")
    assert info.value.kind == "network"


def test_dns_lookup_has_a_timeout(monkeypatch):
    def slow_getaddrinfo(*args, **kwargs):
        time.sleep(1.0)
        return []

    monkeypatch.setattr(socket, "getaddrinfo", slow_getaddrinfo)
    monkeypatch.setattr(netguard, "DNS_TIMEOUT_SECONDS", 0.1)
    start = time.monotonic()
    with pytest.raises(FetchError) as info:
        netguard.resolve_host("slow.example", 443)
    assert info.value.kind == "timeout" and time.monotonic() - start < 0.9


def test_resolver_strips_ipv6_scope_and_deduplicates(monkeypatch):
    infos = [(socket.AF_INET6, 1, 6, "", ("fe80::1%eth0", 443, 0, 2)),
             (socket.AF_INET, 1, 6, "", ("93.184.216.34", 443)),
             (socket.AF_INET, 1, 6, "", ("93.184.216.34", 443))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: infos)
    assert netguard.resolve_host("x.example", 443) == ["fe80::1", "93.184.216.34"]


def test_only_a_bounded_number_of_addresses_is_tried(fake_net):
    import urllib3

    fake_net.dns["multi.example"] = ["93.184.216.34", "93.184.216.35", "93.184.216.36"]
    fake_net.routes["https://multi.example/"] = urllib3.exceptions.NewConnectionError(
        None, "refused")
    with pytest.raises(FetchError) as info:
        get("https://multi.example/")
    assert info.value.kind == "network"
    assert [o[0] for o in fake_net.opened] == ["93.184.216.34", "93.184.216.35"]


# ---------------------------------------------------------------------- redirects

@pytest.mark.parametrize("location", [
    "http://127.0.0.1/admin", "http://localhost/", "http://[::1]/", "http://2130706433/",
    "http://0x7f000001/", "http://169.254.169.254/latest/meta-data/",
    "http://metadata.google.internal/", "http://10.0.0.1/", "//127.0.0.1/x",
    "http://[::ffff:127.0.0.1]/", "http://user:pw@example.com/", "http://example.com:22/",
    "javascript:alert(1)", "file:///etc/passwd", "ftp://example.com/", "gopher://x.com/",
    "http://internal-only.example/",
])
def test_redirects_to_disallowed_targets_are_refused(fake_net, location):
    fake_net.dns["internal-only.example"] = ["10.9.8.7"]
    fake_net.routes["https://start.example/"] = redirect(location)
    with pytest.raises(FetchError) as info:
        get("https://start.example/")
    assert info.value.kind == "blocked_redirect"
    # Only the first, public hop was ever connected to.
    assert [o[2] for o in fake_net.opened] == ["start.example"]


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_each_redirect_status_is_followed_and_revalidated(fake_net, status):
    fake_net.routes["https://a.example/"] = redirect("https://b.example/next", status)
    fake_net.routes["https://b.example/next"] = FakeHTTPResponse(chunks=[b"<p>final</p>"])
    result = get("https://a.example/")
    assert result.final_url == "https://b.example/next" and result.body == b"<p>final</p>"
    assert fake_net.lookups == ["a.example", "b.example"]


def test_relative_redirects_resolve_against_the_current_url(fake_net):
    fake_net.routes["https://a.example/x/y"] = redirect("../z?q=1")
    fake_net.routes["https://a.example/z?q=1"] = FakeHTTPResponse(chunks=[b"ok"])
    assert get("https://a.example/x/y").final_url == "https://a.example/z?q=1"


def test_redirect_hop_limit(fake_net):
    for n in range(10):
        fake_net.routes[f"https://hop.example/{n}"] = redirect(f"/{n + 1}")
    with pytest.raises(FetchError) as info:
        get("https://hop.example/0")
    assert info.value.kind == "too_many_redirects"
    assert len(fake_net.opened) == netguard.MAX_REDIRECTS + 1


def test_redirect_within_limit_succeeds(fake_net):
    for n in range(netguard.MAX_REDIRECTS):
        fake_net.routes[f"https://hop.example/{n}"] = redirect(f"/{n + 1}")
    fake_net.routes[f"https://hop.example/{netguard.MAX_REDIRECTS}"] = FakeHTTPResponse(
        chunks=[b"done"])
    assert get("https://hop.example/0").body == b"done"


def test_redirect_loop_is_detected(fake_net):
    fake_net.routes["https://loop.example/a"] = redirect("/b")
    fake_net.routes["https://loop.example/b"] = redirect("/a")
    with pytest.raises(FetchError) as info:
        get("https://loop.example/a")
    assert info.value.kind == "redirect_loop"


@pytest.mark.parametrize("location", [None, "", "   "])
def test_redirect_without_location(fake_net, location):
    fake_net.routes["https://a.example/"] = redirect(location)
    with pytest.raises(FetchError) as info:
        get("https://a.example/")
    assert info.value.kind == "network"


def test_redirect_to_host_that_later_resolves_private(fake_net):
    fake_net.routes["https://a.example/"] = redirect("https://b.example/")
    fake_net.dns["b.example"] = ["93.184.216.34", "192.168.0.10"]
    with pytest.raises(FetchError) as info:
        get("https://a.example/")
    assert info.value.kind == "blocked_redirect"


# ------------------------------------------------------------ response handling

@pytest.mark.parametrize("status", [204, 206, 304, 100])
def test_non_200_success_statuses_are_refused(fake_net, status):
    fake_net.routes["https://a.example/"] = FakeHTTPResponse(status=status)
    with pytest.raises(FetchError) as info:
        get("https://a.example/")
    assert info.value.kind == "http_error"


@pytest.mark.parametrize("content_type", ["application/pdf", "image/png",
                                          "application/octet-stream", "video/mp4"])
def test_non_html_content_is_refused(fake_net, content_type):
    fake_net.routes["https://a.example/"] = FakeHTTPResponse(
        headers={"Content-Type": content_type})
    with pytest.raises(FetchError) as info:
        get("https://a.example/")
    assert info.value.kind == "unsupported_content"


def test_server_controlled_content_type_is_sanitized_in_messages(fake_net):
    fake_net.routes["https://a.example/"] = FakeHTTPResponse(
        headers={"Content-Type": "application/[click](javascript:alert(1)) **x**"})
    with pytest.raises(FetchError) as info:
        get("https://a.example/")
    assert "[" not in info.value.user_message and "*" not in info.value.user_message


@pytest.mark.parametrize("encoding, payload", [
    ("gzip", gzip.compress(b"<p>hello gzip</p>")),
    ("x-gzip", gzip.compress(b"<p>hello gzip</p>")),
    ("deflate", zlib.compress(b"<p>hello zlib</p>")),
    ("deflate", zlib.compress(b"<p>hello raw</p>")[2:-4]),  # raw deflate, no zlib header
    ("identity", b"<p>plain</p>"),
])
def test_supported_encodings_are_decoded(fake_net, encoding, payload):
    fake_net.routes["https://a.example/"] = FakeHTTPResponse(
        headers={"Content-Encoding": encoding}, chunks=[payload[:7], payload[7:]])
    assert get("https://a.example/").body.startswith(b"<p>")


def test_decompression_bomb_is_stopped_at_the_cap(fake_net):
    bomb = gzip.compress(b"\0" * (50 * 1024 * 1024))  # ~50 KB on the wire
    assert len(bomb) < 100 * 1024
    fake_net.routes["https://a.example/"] = FakeHTTPResponse(
        headers={"Content-Encoding": "gzip"}, chunks=[bomb])
    with pytest.raises(FetchError) as info:
        get("https://a.example/", max_bytes=CAP)
    assert info.value.kind == "too_large"


def test_decoder_never_produces_more_than_the_cap():
    decoder = netguard._Decoder("gzip")
    produced = sum(len(p) for p in decoder.feed(gzip.compress(b"\0" * (20 * CAP)), CAP))
    assert produced <= CAP + 1


@pytest.mark.parametrize("encoding", ["br", "compress", "zstd", "gzip, br"])
def test_unsupported_encodings_are_refused(fake_net, encoding):
    fake_net.routes["https://a.example/"] = FakeHTTPResponse(
        headers={"Content-Encoding": encoding}, chunks=[b"\x8b\x00garbage"])
    with pytest.raises(FetchError) as info:
        get("https://a.example/")
    assert info.value.kind == "unsupported_content"


def test_corrupt_compressed_body_is_reported(fake_net):
    fake_net.routes["https://a.example/"] = FakeHTTPResponse(
        headers={"Content-Encoding": "gzip"}, chunks=[b"definitely not gzip data"])
    with pytest.raises(FetchError) as info:
        get("https://a.example/")
    assert info.value.kind == "network"


def test_raw_bytes_cap_applies_without_compression(fake_net):
    fake_net.routes["https://a.example/"] = FakeHTTPResponse(chunks=[b"x" * 600, b"y" * 600])
    with pytest.raises(FetchError) as info:
        get("https://a.example/", max_bytes=1000)
    assert info.value.kind == "too_large"


def test_responses_are_released_after_use(fake_net):
    response = FakeHTTPResponse(chunks=[b"<p>x</p>"])
    fake_net.routes["https://a.example/"] = response
    get("https://a.example/")
    assert response.released


def test_whole_fetch_shares_one_deadline(fake_net, monkeypatch):
    """Redirect hops cannot each get a fresh time budget."""
    from types import SimpleNamespace

    ticks = iter([0.0, 5.0, 15.0, 25.0, 35.0, 45.0])
    monkeypatch.setattr(netguard, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    for n in range(5):
        fake_net.routes[f"https://slow.example/{n}"] = redirect(f"/{n + 1}")
    with pytest.raises(FetchError) as info:
        get("https://slow.example/0", total_seconds=20)
    assert info.value.kind == "timeout"


# ------------------------------------------------- real socket (local server only)

class _Handler(http.server.BaseHTTPRequestHandler):
    seen_hosts: list = []
    routes: dict = {}

    def do_GET(self):  # noqa: N802 - http.server API
        _Handler.seen_hosts.append(self.headers.get("Host"))
        status, headers, body = _Handler.routes.get(self.path, (404, {}, b""))
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_server(monkeypatch):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    _Handler.seen_hosts, _Handler.routes = [], {}
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Treat ONLY this test server's address as public, on its port.
    real_policy = netguard.is_public_ip
    monkeypatch.setattr(netguard, "is_public_ip",
                        lambda ip: str(ip) == "127.0.0.1" or real_policy(ip))
    monkeypatch.setattr(netguard, "ALLOWED_PORTS", frozenset({port}))
    yield port
    server.shutdown()
    server.server_close()


def test_real_transport_pins_ip_and_sends_original_host(local_server, monkeypatch):
    port = local_server
    _Handler.routes["/story"] = (200, {"Content-Type": "text/html"}, b"<p>pinned</p>")
    monkeypatch.setattr(netguard, "resolve_host",
                        lambda host, p, timeout=None: ["127.0.0.1"])
    real_getaddrinfo = socket.getaddrinfo

    def guarded_getaddrinfo(host, *args, **kwargs):
        assert host == "127.0.0.1", f"unexpected second DNS lookup for {host!r}"
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    result = get(f"http://pinned.example:{port}/story")
    assert result.body == b"<p>pinned</p>"
    assert _Handler.seen_hosts == [f"pinned.example:{port}"]


def test_real_transport_refuses_redirect_to_metadata(local_server):
    port = local_server
    _Handler.routes["/r"] = (302, {"Location": "http://169.254.169.254/latest/meta-data/"},
                             b"")
    with pytest.raises(FetchError) as info:
        get(f"http://127.0.0.1:{port}/r")
    assert info.value.kind == "blocked_redirect"


def test_real_transport_follows_safe_redirect_and_decodes_gzip(local_server):
    port = local_server
    _Handler.routes["/start"] = (301, {"Location": "/final"}, b"")
    _Handler.routes["/final"] = (200, {"Content-Type": "text/html",
                                       "Content-Encoding": "gzip"},
                                 gzip.compress(b"<p>after redirect</p>"))
    result = get(f"http://127.0.0.1:{port}/start")
    assert result.body == b"<p>after redirect</p>"
    assert result.final_url == f"http://127.0.0.1:{port}/final"


def test_real_transport_does_not_use_environment_proxies(local_server, monkeypatch):
    port = local_server
    _Handler.routes["/p"] = (200, {"Content-Type": "text/html"}, b"direct")
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://10.255.255.1:3128")
    assert get(f"http://127.0.0.1:{port}/p").body == b"direct"


def test_real_transport_handles_non_ascii_paths(local_server):
    """News URLs often have non-ASCII paths; they must be sent percent-encoded."""
    port = local_server
    _Handler.routes["/caf%C3%A9/%E0%A4%A8?q=%C3%BC"] = (200, {"Content-Type": "text/html"},
                                                         b"<p>unicode path</p>")
    assert get(f"http://127.0.0.1:{port}/café/न?q=ü").body == b"<p>unicode path</p>"


def test_time_budget_overrun_is_at_most_one_read_timeout(monkeypatch):
    """The documented worst case: the deadline is checked after every read, so a server
    sending one byte just before each read timeout can add at most one read timeout."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    stop = threading.Event()

    def drip():
        conn, _ = server.accept()
        conn.recv(4096)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
                     b"Content-Length: 1000\r\n\r\n")
        try:
            while not stop.is_set():
                time.sleep(0.9)  # just under the 1 s read timeout used for a 1 s budget
                conn.sendall(b"a")
        except OSError:
            pass
        finally:
            conn.close()

    threading.Thread(target=drip, daemon=True).start()
    monkeypatch.setattr(netguard, "is_public_ip", lambda ip: True)
    monkeypatch.setattr(netguard, "ALLOWED_PORTS", frozenset({port}))
    start = time.monotonic()
    try:
        with pytest.raises(FetchError) as info:
            get(f"http://127.0.0.1:{port}/", total_seconds=1.0)
    finally:
        stop.set()
        server.close()
    elapsed = time.monotonic() - start
    assert info.value.kind == "timeout"
    assert elapsed < 1.0 + 1.0 + 1.5, elapsed  # budget + one read timeout + scheduling slack
