# =============================================================================
# Copyright (C) 2026 Commissariat a l'energie atomique et aux energies alternatives (CEA)
#
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the names of CEA, nor the names of the contributors may be used to
#   endorse or promote products derived from this software without specific
#   prior written  permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
# =============================================================================
"""Prometheus exporter: a stdlib HTTP endpoint serving ``/metrics`` in the Deisa client process."""

from __future__ import annotations

import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from deisa.dask.export.base import Exporter
from deisa.dask.export.store import SampleStore

logger = logging.getLogger(__name__)

DEFAULT_PROMETHEUS_HOST = "0.0.0.0"
# Port 0 lets the OS pick a free port at start (the bound port is then ``self.port``), which is what concurrent
# runs on a shared head node need. Pass an explicit port (e.g. 9100) to scrape it from a fixed config.
DEFAULT_PROMETHEUS_PORT = 0

# Every exported sample carries exactly these two labels; unset ones are rendered as "".
_LABEL_NAMES = ("callback", "array")


class _MetricsHandler(BaseHTTPRequestHandler):
    """Serves ``/metrics`` for one :class:`Prometheus` (everything else is a 404)."""

    def do_GET(self) -> None:  # noqa: N802 (stdlib handler naming)
        exporter = getattr(self.server, "exporter", None)
        if exporter is None or urlparse(self.path).path != "/metrics":
            self.send_error(404, "not found")
            return
        try:
            body = exporter.render()
        except Exception as e:
            # A broken body must not kill the server thread (nor the analysis): answer 500 and keep serving.
            logger.error(f"Prometheus: rendering /metrics failed: {e}", exc_info=True)
            self.send_error(500, "metrics rendering failed")
            return
        self.send_response(200)
        self.send_header("Content-Type", exporter.content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (stdlib handler signature)
        logger.debug("Prometheus: %s - %s", self.address_string(), format % args)


class Prometheus(Exporter):
    """Expose the Deisa sample store as Prometheus gauges on ``http://<host>:<port>/metrics``.

    Pull-style backend: :meth:`Exporter.export` only remembers the store and discards the change-ordered pending
    view, and every scrape re-renders the newest value of each *series* (metric key + ``callback``/``array``
    label set) as a gauge. Prometheus therefore always sees the newest value per series and a scrape costs one
    step per series whatever the run length; no background sampler is needed.

    The endpoint is a plain ``http.server.ThreadingHTTPServer`` in the Deisa client process: no extra HTTP
    framework, and nothing is exposed from the scheduler/workers (their own ``dask_*`` metrics at 8787/8788 are
    independent). Requires the optional ``prometheus_client`` dependency (``deisa-dask[metrics]``); the endpoint
    is served regardless — only the rendering needs it, so the import is deferred to :meth:`Exporter.start`.

    - ``:param host:`` Bind address; defaults to ``0.0.0.0`` so a head-node scrape can reach a compute-node port.
    - ``:param port:`` Bind port; defaults to 0 (OS-assigned, readable as :attr:`port` after start, e.g. 9100).
    """

    def __init__(self, host: str = DEFAULT_PROMETHEUS_HOST, port: int = DEFAULT_PROMETHEUS_PORT) -> None:
        super().__init__()
        self.host = host
        self.port = int(port)
        self.content_type = "text/plain; version=0.0.4; charset=utf-8"
        self._prometheus_client: Any = None
        self._registry: Any = None
        self._gauges: Dict[str, Any] = {}
        self._gauge_lock = threading.Lock()
        self._store: Optional[SampleStore] = None
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def address(self) -> str:
        """``<host>:<actual port>`` of the endpoint (the port is final only after :meth:`Exporter.start`)."""
        return f"{self.host}:{self.port}"

    def _start(self) -> None:
        try:
            import prometheus_client
        except ImportError as e:  # fail fast at configuration time, with the fix in the message
            raise ImportError(
                "Prometheus requires the optional 'prometheus_client' dependency. "
                "Install it with: pip install 'deisa-dask[metrics]'"
            ) from e
        self._prometheus_client = prometheus_client
        self.content_type = prometheus_client.CONTENT_TYPE_LATEST
        self._registry = prometheus_client.CollectorRegistry()
        server = ThreadingHTTPServer((self.host, self.port), _MetricsHandler)
        server.daemon_threads = True
        setattr(server, "exporter", self)
        self._server = server
        self.port = server.server_address[1]
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="deisa-export-prometheus",
            daemon=True,
        )
        self._thread.start()
        logger.info(f"Prometheus: serving /metrics on http://{self.address}/metrics")

    def _stop(self) -> None:
        server, thread = self._server, self._thread
        self._server, self._thread = None, None
        if server is not None:
            # ``shutdown()`` blocks until the ``serve_forever`` loop acknowledges it, and never returns if that
            # loop cannot run any more. That is the normal case when the exporter is stopped from
            # ``Deisa.__del__`` during interpreter finalization: daemon threads (ours) are frozen before
            # finalizers run, so a script that simply exits after ``execute_callbacks()`` would hang forever
            # here. Ask only a live loop to stop; closing the socket is enough when it cannot answer.
            if thread is not None and thread.is_alive() and not sys.is_finalizing():
                server.shutdown()
            server.server_close()
        if thread is not None and thread.is_alive() and not sys.is_finalizing():
            thread.join(timeout=5)
        with self._gauge_lock:
            self._gauges.clear()
        self._registry = None
        self._store = None

    def _export(self, samples: SampleStore) -> None:
        # Pull backend: rendering happens at scrape time from the store's latest-per-series view, so the
        # change-ordered pending list would only grow. Discard it; the samples themselves stay in the store.
        samples.drain()
        self._store = samples

    def render(self) -> bytes:
        """Render the current store as the Prometheus text exposition format.

        One ``.set()`` per series (the store's latest-per-series view), so a scrape costs the same after 10 as
        after 10 000 timesteps. Called by the HTTP handler on every scrape, possibly from several handler
        threads at once; ``prometheus_client`` labels are thread-safe. Raises only if ``prometheus_client``
        misbehaves; the handler turns that into a 500 so neither the server thread nor the analysis dies.

        - ``:return:`` The exposition body, encoded as bytes.
        """
        store = self._store
        if store is not None:
            for sample in store.latest():
                gauge = self._gauge_for(sample.key)
                labels = {name: sample.tags.get(name, "") for name in _LABEL_NAMES}
                gauge.labels(**labels).set(sample.value)
        client = self._prometheus_client
        if client is None or self._registry is None:
            return b""
        return client.generate_latest(self._registry)

    def _gauge_for(self, key: str) -> Any:
        """Return (creating on first use) the labeled gauge of ``key``.

        - ``:param key:`` Validated metric name, used as the Prometheus metric name.
        """
        with self._gauge_lock:
            gauge = self._gauges.get(key)
            if gauge is None:
                gauge = self._prometheus_client.Gauge(
                    key,
                    f"Deisa exported metric {key}.",
                    labelnames=_LABEL_NAMES,
                    registry=self._registry,
                )
                self._gauges[key] = gauge
            return gauge

    def __repr__(self) -> str:
        return f"Prometheus(address={self.address!r}, started={self._started})"
