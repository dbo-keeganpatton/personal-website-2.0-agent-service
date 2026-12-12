"""In-process traffic limits for the web service: per-IP rate limit and a cap on turns in flight.

Both are process-local (one worker), which is how the service is deployed. They bound abuse and protect the budget
reservation headroom; they are not a substitute for the daily budget or the prepaid balance.
"""

import ipaddress
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable


def normalize_ip(raw: str | None) -> str:
    """A stable rate-limit key. IPv6 collapses to its /64 (a household owns billions); junk is 'unknown'."""
    if not raw:
        return "unknown"
    try:
        ip = ipaddress.ip_address(raw.strip())
    except ValueError:
        return "unknown"
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)  # ::ffff:1.2.3.4 is just 1.2.3.4 on a dual-stack socket
        return str(ipaddress.ip_network(f"{ip}/64", strict=False).network_address)
    return str(ip)


class IpRateLimiter:
    """Sliding window: at most `limit` requests per `window` seconds per key; at most `max_tracked` keys are kept."""

    def __init__(
        self, limit: int, window: float, clock: Callable[[], float] = time.monotonic, max_tracked: int = 10_000
    ) -> None:
        self.limit, self.window, self.clock, self.max_tracked = limit, window, clock, max_tracked
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Record a request. Returns None if allowed, else the seconds until it would be."""
        now = self.clock()
        with self._lock:
            hits = self._hits.pop(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                self._hits[key] = hits  # a rejected request does not extend the window
                return max(1.0, self.window - (now - hits[0]))
            hits.append(now)
            self._hits[key] = hits  # most recently used goes last
            while len(self._hits) > self.max_tracked:
                self._hits.popitem(last=False)  # forget the least recently seen visitor
            return None


class ConcurrencyLimiter:
    """At most `limit` turns running at once. Non-blocking: callers are told 'busy' instead of queueing."""

    def __init__(self, limit: int) -> None:
        self.limit, self._active, self._lock = limit, 0, threading.Lock()

    @property
    def active(self) -> int:
        return self._active

    def try_acquire(self) -> bool:
        with self._lock:
            if self._active >= self.limit:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
