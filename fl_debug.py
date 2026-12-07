"""
Connection diagnostics for the federated run, written to a plain .txt log.

Both launchers (run_server.py on the SuperLink side, run_supernode.py at each
site) call start_session() first. From then on, one file per process start,
logs/connection_<role>_<YYYYmmdd_HHMMSS>.txt, records:

  * everything printed to the terminal by this process AND its children (the
    ServerApp / ClientApp subprocesses Flower spawns), timestamped
  * Flower's own DEBUG output — notably every failed HTTP attempt it retries
    ("Connection attempt failed with exception: ..."), which never reaches the
    console — plus every failed TCP connect / TLS handshake / read underneath
    it, each followed by a one-line diagnosis
  * (sites only) an independent probe that opens a fresh TCP + TLS connection
    to the SuperLink and requests /health every 30 s, so an outage is caught
    and classified even while Flower is busy or silent:
        REFUSED       RST came back: nothing listening, or a REJECT rule
        TIMEOUT       no answer at all: a firewall DROP rule or a dead path
        UNREACHABLE   ICMP unreachable / admin-prohibited: a REJECT rule
                      (firewalld's default) or a routing problem
        RESET         connection killed mid-exchange: middlebox or server crash
        TLS_*         handshake broken or the cert swapped: TLS inspection
    The local source address of each probe is logged when it changes, which
    catches a VPN or DHCP renumbering.
  * (server only) every peer's Fleet traffic: requests that fail, clients that
    hang up mid-request, and any peer that goes silent for longer than two
    heartbeats, with how long the gap lasted once it comes back
  * process, host and cgroup memory, GPU memory, and (on SLURM) the time left
    on the job, once a minute — a site killed by the OOM killer or by the
    walltime shows memory or time running out right before the log stops
  * every signal received (SIGTERM from scancel / walltime, SIGHUP from a
    closed SSH session, ...) and how the process ended. SIGHUP is logged and
    ignored, so closing the terminal no longer takes the site down.
  * at startup, whether the previous session's log ends without an exit
    record — the signature of a SIGKILL (OOM killer, SLURM hard kill, node loss)

Send `kill -USR1 <pid>` to a stuck process to dump every thread's stack here.
"""
import atexit
import errno
import faulthandler
import io
import logging
import json
import os
import platform
import re
import signal
import socket
import ssl
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

SESSION_END_MARK = "SESSION END"
PROBE_INTERVAL_S = 30.0
PROBE_TIMEOUT_S = 10.0
PROBE_SUMMARY_EVERY = 10          # cycles (~5 min at 30 s)
SYSTEM_INTERVAL_S = 60.0
PEER_SILENCE_S = 45.0             # Flower heartbeats every ~20-25 s
PEER_SUMMARY_S = 600.0
CONSOLE_PROGRESS_EVERY_S = 30.0   # rate limit for \r progress bars (tqdm)

_LOG = None  # the active DebugLog


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


class DebugLog:
    """Line-oriented, thread-safe, append-only text log. Never raises."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # line-buffered so a SIGKILL loses at most the line being written
        self._f = open(self.path, "a", buffering=1, encoding="utf-8",
                       errors="replace")
        self._lock = threading.Lock()

    def write(self, tag: str, msg: str) -> None:
        lines = str(msg).splitlines() or [""]
        stamp = ts()
        try:
            with self._lock:
                for line in lines:
                    self._f.write(f"{stamp} [{tag}] {line}\n")
        except Exception:
            pass

    def fileno(self):
        return self._f.fileno()


def log(tag: str, msg: str) -> None:
    if _LOG is not None:
        _LOG.write(tag, msg)


# ---------------------------------------------------------------- diagnosis

_TEXT_RULES = [
    (r"401 unauthorized|status_code=401|\b401\b.*send-node-heartbeat", "NODE_FORGOTTEN",
     "the SuperLink no longer recognises this SuperNode: it was restarted (its "
     "state is in memory) or the node was removed. Flower stops the SuperNode "
     "when this happens"),
    (r"connection refused|errno 111", "REFUSED",
     "TCP RST came back: the SuperLink is not listening on that port (stopped / "
     "crashed / restarting), or a firewall REJECT rule with tcp-reset"),
    (r"no route to host|errno 113|host is unreachable", "UNREACHABLE",
     "ICMP host-unreachable/admin-prohibited: a firewall REJECT rule (firewalld's "
     "default reply) or the route to the server is gone"),
    (r"network is unreachable|errno 101", "NET_UNREACHABLE",
     "this machine has no route out: local network / VPN down"),
    (r"connection reset|errno 104", "RESET",
     "connection killed mid-exchange: a firewall/NAT/proxy dropped its state "
     "(idle or session timeout, DPI) or the server process died"),
    (r"broken pipe|errno 32", "BROKEN_PIPE",
     "peer closed the connection while we were sending: middlebox reset or "
     "server-side close"),
    (r"server disconnected without sending a response|remoteprotocolerror|"
     r"peer closed connection without", "PEER_CLOSED",
     "TCP closed with no HTTP response: a middlebox cut it or the server "
     "closed/restarted"),
    (r"name or service not known|temporary failure in name resolution|"
     r"nodename nor servname|gaierror", "DNS",
     "DNS lookup failed: resolver / network down"),
    (r"certificate verify failed|certificate_verify_failed|"
     r"sslcertverificationerror", "TLS_CERT",
     "server certificate rejected: wrong --ca-cert, cert not covering this "
     "address, or a TLS-inspecting firewall/proxy substituting its own cert"),
    (r"connecttimeout|connect timeout|timed out while connecting", "TIMEOUT",
     "SYN got no answer: packets silently dropped (firewall DROP rule) or the "
     "path is down"),
    (r"readtimeout|read timeout|writetimeout|write timeout", "STALL",
     "connection open but data stopped flowing: path stalled, a middlebox "
     "black-holed the flow, or the peer is overloaded"),
    (r"timed out|timeout", "TIMEOUT",
     "no answer within the timeout: packets dropped (firewall DROP) or path "
     "down/stalled"),
    (r"ssl|tls", "TLS",
     "TLS-level failure: protocol mismatch, interception, or a reset during "
     "the handshake"),
    (r"503|504|502|service unavailable|gateway timeout|bad gateway", "HTTP_5XX",
     "an HTTP 5xx came back: the server (or a proxy in front of it) is "
     "overloaded or restarting"),
]


def diagnose_text(text: str):
    """(category, explanation) for an error message, or (None, None)."""
    low = str(text).lower()
    for pattern, cat, why in _TEXT_RULES:
        if re.search(pattern, low):
            return cat, why
    return None, None


_LAST_DIAGNOSIS = {}


def diagnosis(cat, why, every_s=60.0):
    """Log a diagnosis line, at most once per category per `every_s`."""
    now = time.time()
    if now - _LAST_DIAGNOSIS.get(cat, 0.0) < every_s:
        return
    _LAST_DIAGNOSIS[cat] = now
    log("DIAGNOSIS", f"{cat} — {why}")


def diagnose_exc(exc: BaseException):
    """(category, explanation) for a socket/ssl exception from the probe."""
    if isinstance(exc, ssl.SSLCertVerificationError):
        return diagnose_text("certificate verify failed")
    if isinstance(exc, socket.gaierror):
        return diagnose_text("gaierror")
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return diagnose_text("timed out")
    if isinstance(exc, ConnectionRefusedError):
        return diagnose_text("connection refused")
    if isinstance(exc, ConnectionResetError):
        return diagnose_text("connection reset")
    if isinstance(exc, BrokenPipeError):
        return diagnose_text("broken pipe")
    code = getattr(exc, "errno", None)
    if code == errno.EHOSTUNREACH:
        return diagnose_text("no route to host")
    if code == errno.ENETUNREACH:
        return diagnose_text("network is unreachable")
    if isinstance(exc, ssl.SSLError):
        return diagnose_text("ssl")
    return diagnose_text(f"{type(exc).__name__} {exc}")


# ---------------------------------------------------------------- logging bridges

# Flower's per-call DEBUG tracing that carries no connection information: the
# local SuperNode <-> ClientApp / ServerApp calls (127.0.0.1) and one line per
# 5 MB chunk. Failures are logged separately and are never matched here.
_ROUTINE_FLWR = re.compile(
    r"^(Runtime\.\w+$"
    r"|\[Fleet\.(PullObject|PushObject)\]"
    r"|\[Fleet\.(PullMessages|SendNodeHeartbeat|PushMessages|"
    r"ConfirmMessageReceived)\] (Request|node_id))"
)


def _is_problem(record):
    """uvicorn: keep warnings/errors and access lines with a 4xx/5xx status."""
    if record.levelno >= logging.WARNING:
        return True
    if record.name == "uvicorn.access" and isinstance(record.args, tuple) \
            and len(record.args) >= 5:
        try:
            return int(record.args[4]) >= 400
        except (TypeError, ValueError):
            return False
    return False



class _DiagnosingHandler(logging.Handler):
    """Python logging -> DebugLog, appending a diagnosis to error records."""

    def __init__(self, tag, max_level=None, require=None, problems_only=False):
        super().__init__(logging.DEBUG)
        self.tag = tag
        self.max_level = max_level
        self.require = require
        self.problems_only = problems_only

    def emit(self, record):
        try:
            if self.max_level is not None and record.levelno >= self.max_level:
                return
            if self.problems_only and not _is_problem(record):
                return
            msg = record.getMessage()
            if self.require and not any(s in msg for s in self.require):
                return
            if _ROUTINE_FLWR.match(msg):
                return
            if record.exc_info and record.exc_info[1] is not None:
                msg += f" | {type(record.exc_info[1]).__name__}: {record.exc_info[1]}"
            log(f"{self.tag}:{record.levelname}", f"{record.name}: {msg}")
            if record.levelno >= logging.WARNING or "fail" in msg.lower() \
                    or "401" in msg:
                cat, why = diagnose_text(msg)
                if cat:
                    diagnosis(cat, why)
        except Exception:
            pass


def _bridge_python_logging():
    # Flower's INFO and above already reach the terminal (and so this file,
    # through the console capture); add only what the console never shows.
    flwr = logging.getLogger("flwr")
    flwr.setLevel(logging.DEBUG)
    for h in flwr.handlers:
        if h.level == logging.NOTSET:
            h.setLevel(logging.INFO)
    flwr.addHandler(_DiagnosingHandler("flwr", max_level=logging.INFO))

    # httpx/httpcore underneath Flower: only the failures — a failed TCP
    # connect, TLS handshake, send or receive, with the exception it raised
    for name in ("httpcore.connection", "httpcore.http11", "httpcore.proxy"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.DEBUG)
        lg.propagate = False
        lg.addHandler(_DiagnosingHandler("http", require=(".failed",)))

    # asyncio reports TLS handshake failures on the server side
    aio = logging.getLogger("asyncio")
    aio.addHandler(_DiagnosingHandler("asyncio"))


def uvicorn_log_config_with_file(config: dict) -> dict:
    """Add a handler to the uvicorn logging dictConfig that Flower builds, so
    uvicorn's warnings/errors (bad requests, handshake errors, crashes) land in
    the debug log too."""
    config = dict(config)
    config.setdefault("handlers", {})
    config["handlers"]["fl_debug"] = {
        "()": _DiagnosingHandler, "tag": "uvicorn", "problems_only": True,
    }
    for name in ("uvicorn", "uvicorn.access"):
        lg = config.get("loggers", {}).get(name)
        if lg is not None:
            lg.setdefault("handlers", [])
            lg["handlers"] = list(lg["handlers"]) + ["fl_debug"]
    return config


# ---------------------------------------------------------------- console capture

def _capture_console():
    """
    Route fd 1 and fd 2 through a pipe so everything printed by this process
    and by every child it spawns (they inherit the fds) is copied into the log,
    while still reaching the terminal. If the terminal goes away (SSH dropped),
    output keeps flowing to the log and the loss is recorded once.
    """
    term_fd = os.dup(1)
    r, w = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(w, 1)
    os.dup2(w, 2)
    os.close(w)
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    state = {"term_ok": True, "last_progress": 0.0}

    def pump():
        buf = b""
        with io.open(r, "rb", buffering=0) as src:
            while True:
                try:
                    chunk = src.read(65536)
                except OSError:
                    break
                if not chunk:
                    break
                if state["term_ok"]:
                    try:
                        os.write(term_fd, chunk)
                    except OSError as e:
                        state["term_ok"] = False
                        log("EVENT", f"terminal output failed ({e}); the terminal "
                                     f"or SSH session is gone — the process keeps "
                                     f"running and logging here")
                buf += chunk
                while True:
                    m = re.search(rb"[\r\n]", buf)
                    if not m:
                        break
                    line, sep, buf = buf[:m.start()], buf[m.start():m.end()], buf[m.end():]
                    text = re.sub(r"\x1b\[[0-9;]*m", "",
                                  line.decode("utf-8", "replace")).rstrip()
                    if not text:
                        continue
                    if sep == b"\r":
                        # progress bar redraw: keep one every 30 s
                        now = time.time()
                        if now - state["last_progress"] < CONSOLE_PROGRESS_EVERY_S:
                            continue
                        state["last_progress"] = now
                    log("console", text)
                if len(buf) > 1 << 16:
                    log("console", buf.decode("utf-8", "replace"))
                    buf = b""

    threading.Thread(target=pump, name="fl-debug-console", daemon=True).start()


# ---------------------------------------------------------------- signals / exit

_SIGNAL_MEANING = {
    "SIGTERM": "polite kill: SLURM scancel, SLURM walltime reached (SIGKILL "
               "follows), system shutdown, or `kill <pid>`",
    "SIGINT": "Ctrl-C in the terminal, or Flower stopping itself",
    "SIGHUP": "the controlling terminal / SSH session closed",
    "SIGQUIT": "Ctrl-\\ in the terminal",
    "SIGUSR2": "user signal (some SLURM setups send it before preemption)",
    "SIGXCPU": "CPU time limit reached (ulimit / SLURM)",
}


def _install_signal_logging():
    watched = {}
    for name in ("SIGTERM", "SIGINT", "SIGQUIT", "SIGUSR2", "SIGXCPU"):
        if hasattr(signal, name):
            watched[getattr(signal, name)] = name

    orig_signal = signal.signal

    def wrap(signum, handler):
        if getattr(handler, "_fl_debug_wrapped", False):
            return handler  # e.g. uvicorn restoring the handler it replaced
        name = watched.get(signum, str(signum))

        def logged(sig, frame):
            log("SIGNAL", f"received {name} — {_SIGNAL_MEANING.get(name, '')}")
            if callable(handler):
                return handler(sig, frame)
            if handler == signal.SIG_DFL:
                log("EXIT", f"default action for {name}: terminating")
                _write_end(f"terminated by {name}")
                orig_signal(sig, signal.SIG_DFL)
                os.kill(os.getpid(), sig)
        logged._fl_debug_wrapped = True
        return logged

    def patched(signum, handler):
        # SIGHUP stays ignored-and-logged no matter who asks later
        if hasattr(signal, "SIGHUP") and signum == signal.SIGHUP:
            return signal.getsignal(signum)
        if signum in watched and (callable(handler) or handler == signal.SIG_DFL):
            return orig_signal(signum, wrap(signum, handler))
        return orig_signal(signum, handler)

    signal.signal = patched

    for signum in watched:
        current = signal.getsignal(signum)
        if current in (None, signal.SIG_IGN):
            continue
        orig_signal(signum, wrap(signum, current))

    if hasattr(signal, "SIGHUP"):
        def on_hup(sig, frame):
            log("SIGNAL", f"received SIGHUP — {_SIGNAL_MEANING['SIGHUP']}. "
                          f"Ignored: the process keeps running (use tmux/screen "
                          f"or nohup to keep the terminal output too)")
        orig_signal(signal.SIGHUP, on_hup)

    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, file=_LOG._f, all_threads=True,
                              chain=False)


_END_WRITTEN = False


def _write_end(reason: str) -> None:
    global _END_WRITTEN
    if _END_WRITTEN:
        return
    _END_WRITTEN = True
    log("EXIT", f"{SESSION_END_MARK}: {reason}")


def _install_exit_logging():
    prev_hook = sys.excepthook

    def hook(exc_type, exc, tb):
        import traceback
        log("CRASH", "".join(traceback.format_exception(exc_type, exc, tb)))
        _write_end(f"uncaught {exc_type.__name__}: {exc}")
        prev_hook(exc_type, exc, tb)

    sys.excepthook = hook

    def thread_hook(args):
        import traceback
        log("CRASH", f"in thread {args.thread.name if args.thread else '?'}:\n"
                     + "".join(traceback.format_exception(
                         args.exc_type, args.exc_value, args.exc_traceback)))
        cat, why = diagnose_text(f"{args.exc_type.__name__} {args.exc_value}")
        if cat:
            diagnosis(cat, why, every_s=0)

    threading.excepthook = thread_hook

    orig_exit = os._exit

    def logged_os_exit(code):
        _write_end(f"os._exit({code})")
        orig_exit(code)

    os._exit = logged_os_exit

    def at_exit():
        code = getattr(sys, "last_value", None)
        _write_end("interpreter exit" + (f" after {code!r}" if code else ""))

    atexit.register(at_exit)

    # segfaults, aborts, fatal errors in C code
    faulthandler.enable(file=_LOG._f, all_threads=True)


def _check_previous_session(log_dir: Path, role: str, current: Path):
    previous = sorted(p for p in log_dir.glob(f"connection_{role}_*.txt")
                      if p != current)
    if not previous:
        return
    last = previous[-1]
    try:
        with open(last, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return
    lines = [l for l in tail.splitlines() if l.strip()]
    if not lines:
        return
    # the tag must be this line's own, not text quoted from an older log
    end_re = re.compile(r"^\S+ \S+ \[EXIT\] " + SESSION_END_MARK + r": (.*)$")
    ends = [m.group(1) for m in map(end_re.match, lines[-50:]) if m]
    if ends:
        log("PREVIOUS", f"{last.name} ended with: {ends[-1]}")
        return
    log("PREVIOUS", f"{last.name} ends WITHOUT an exit record. Last line:")
    log("PREVIOUS", f"    {lines[-1][:300]}")
    log("DIAGNOSIS", "ABRUPT_KILL — the previous process got no chance to log "
                     "its end: SIGKILL (Linux OOM killer, SLURM hard kill after "
                     "walltime/memory limit), node crash or power loss. Check "
                     "the memory/SLURM lines just before its last line, and "
                     "`sacct -j <jobid> -o JobID,State,ExitCode,MaxRSS,Elapsed` "
                     "/ `dmesg -T | grep -i oom` on that machine.")


# ---------------------------------------------------------------- system monitor

def _cgroup_memory():
    try:
        with open("/proc/self/cgroup") as f:
            rel = None
            for line in f:
                parts = line.strip().split(":", 2)
                if len(parts) == 3 and parts[0] == "0":
                    rel = parts[2]
        if rel is None:
            return None
        base = Path("/sys/fs/cgroup") / rel.lstrip("/")
        cur = int((base / "memory.current").read_text().strip())
        mx = (base / "memory.max").read_text().strip()
        mx = None if mx == "max" else int(mx)
        return cur, mx
    except Exception:
        return None


def _slurm_time_left():
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def _gpu_line():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        rows = []
        for line in out.stdout.strip().splitlines():
            i, used, total, util = [x.strip() for x in line.split(",")]
            rows.append(f"gpu{i} {int(used)/1024:.1f}/{int(total)/1024:.0f}GiB {util}%")
        return " ".join(rows)
    except Exception:
        return None


def _system_line():
    gib = 1024 ** 3
    parts = []
    try:
        import psutil
        me = psutil.Process()
        rss = me.memory_info().rss
        kids = me.children(recursive=True)
        for k in kids:
            try:
                rss += k.memory_info().rss
            except Exception:
                pass
        vm = psutil.virtual_memory()
        parts.append(f"rss(self+{len(kids)} children)={rss/gib:.2f}GiB")
        parts.append(f"host avail={vm.available/gib:.1f}/{vm.total/gib:.0f}GiB")
        la = os.getloadavg()
        parts.append(f"load={la[0]:.1f}")
    except Exception as e:
        parts.append(f"(psutil unavailable: {e})")
    cg = _cgroup_memory()
    if cg:
        cur, mx = cg
        if mx:
            parts.append(f"cgroup={cur/gib:.2f}/{mx/gib:.1f}GiB ({100*cur/mx:.0f}%)")
        else:
            parts.append(f"cgroup={cur/gib:.2f}GiB (no limit)")
    g = _gpu_line()
    if g:
        parts.append(g)
    return "  ".join(parts)


class _SystemMonitor(threading.Thread):
    def __init__(self):
        super().__init__(name="fl-debug-system", daemon=True)
        self.n = 0

    def run(self):
        while True:
            try:
                line = _system_line()
                if self.n % 10 == 0:
                    left = _slurm_time_left()
                    if left:
                        line += f"  slurm time left={left}"
                log("SYSTEM", line)
                cg = _cgroup_memory()
                if cg and cg[1] and cg[0] / cg[1] > 0.9:
                    log("WARNING", "memory above 90% of the cgroup limit — the "
                                   "OOM killer (SIGKILL, no log line) is next")
            except Exception as e:
                log("SYSTEM", f"monitor error: {e}")
            self.n += 1
            time.sleep(SYSTEM_INTERVAL_S)


# ---------------------------------------------------------------- network probe (sites)

class NetworkProbe(threading.Thread):
    """Fresh TCP + TLS + GET /health against the SuperLink every 30 s."""

    def __init__(self, host, port, ca_cert):
        super().__init__(name="fl-debug-probe", daemon=True)
        self.host, self.port, self.ca_cert = host, int(port), ca_cert
        self.ctx = ssl.create_default_context(cafile=ca_cert) if ca_cert else None
        self.up = None
        self.down_since = None
        self.first_failure = None
        self.local_addr = None
        self.results = []

    def _once(self):
        t0 = time.monotonic()
        stage = "dns"
        try:
            infos = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
            addr = infos[0][4]
            stage = "tcp"
            sock = socket.create_connection(addr[:2], timeout=PROBE_TIMEOUT_S)
            t_tcp = time.monotonic()
            local = sock.getsockname()[0]
            try:
                if self.ctx is not None:
                    stage = "tls"
                    sock = self.ctx.wrap_socket(sock, server_hostname=self.host)
                t_tls = time.monotonic()
                stage = "http"
                sock.settimeout(PROBE_TIMEOUT_S)
                sock.sendall(f"GET /health HTTP/1.1\r\nHost: {self.host}\r\n"
                             f"Connection: close\r\n\r\n".encode())
                head = sock.recv(256).decode("latin-1", "replace")
                t_http = time.monotonic()
            finally:
                sock.close()
            status = head.split("\r\n", 1)[0] if head else "(empty reply)"
            if not head:
                raise ConnectionResetError("server closed without an HTTP reply")
            return True, {
                "tcp_ms": 1000 * (t_tcp - t0), "tls_ms": 1000 * (t_tls - t_tcp),
                "http_ms": 1000 * (t_http - t_tls), "status": status, "local": local,
            }
        except BaseException as exc:
            return False, {"stage": stage, "exc": exc,
                           "after_ms": 1000 * (time.monotonic() - t0)}

    def run(self):
        log("PROBE", f"probing {self.host}:{self.port} every {PROBE_INTERVAL_S:.0f}s "
                     f"(TCP connect, TLS handshake, GET /health; timeout "
                     f"{PROBE_TIMEOUT_S:.0f}s each)")
        n = 0
        while True:
            ok, info = self._once()
            now = time.time()
            if ok:
                self.results.append(info["tcp_ms"] + info["tls_ms"] + info["http_ms"])
                if self.local_addr and info["local"] != self.local_addr:
                    log("PROBE", f"local source address changed {self.local_addr} -> "
                                 f"{info['local']} (VPN / DHCP / interface change)")
                self.local_addr = info["local"]
                if self.up is not True:
                    if self.up is False:
                        log("PROBE", f"SuperLink reachable AGAIN after "
                                     f"{now - self.down_since:.0f}s outage "
                                     f"(down since {datetime.fromtimestamp(self.down_since):%H:%M:%S})")
                    else:
                        log("PROBE", f"SuperLink reachable: tcp {info['tcp_ms']:.0f}ms "
                                     f"tls {info['tls_ms']:.0f}ms http {info['http_ms']:.0f}ms "
                                     f"'{info['status']}' from {info['local']}")
                    self.up = True
            else:
                exc = info["exc"]
                cat, why = diagnose_exc(exc)
                detail = (f"{info['stage'].upper()} failed after {info['after_ms']:.0f}ms: "
                          f"{type(exc).__name__}: {exc}")
                if self.up is not False:
                    self.down_since = now
                    log("PROBE", f"SuperLink UNREACHABLE — {detail}")
                    log("DIAGNOSIS", f"{cat or 'UNKNOWN'} — {why or 'unclassified error'}")
                    self.up = False
                else:
                    log("PROBE", f"still unreachable ({now - self.down_since:.0f}s) — "
                                 f"{detail}")
            n += 1
            if n % PROBE_SUMMARY_EVERY == 0 and self.results:
                r = self.results
                log("PROBE", f"last {PROBE_SUMMARY_EVERY} probes: {len(r)} ok, "
                             f"{PROBE_SUMMARY_EVERY - len(r)} failed, round-trip "
                             f"median {statistics.median(r):.0f}ms max {max(r):.0f}ms")
                self.results = []
            elif n % PROBE_SUMMARY_EVERY == 0:
                log("PROBE", f"last {PROBE_SUMMARY_EVERY} probes: all failed")
            time.sleep(PROBE_INTERVAL_S)


# ---------------------------------------------------------------- peer watch (server)

class PeerWatch(threading.Thread):
    """Per-IP Fleet traffic bookkeeping; flags silent peers and their return."""

    def __init__(self):
        super().__init__(name="fl-debug-peers", daemon=True)
        self.lock = threading.Lock()
        self.peers = {}
        self.last_summary = time.time()

    def record(self, ip, path, status, dur_s, n_in, n_out, client_gone, error):
        now = time.time()
        with self.lock:
            p = self.peers.get(ip)
            if p is None:
                p = self.peers[ip] = {"first": now, "last": now, "last_path": "",
                                      "silent": False, "req": 0, "err": 0,
                                      "in": 0, "out": 0}
                log("PEER", f"{ip}: first Fleet request ({path})")
            if p["silent"]:
                log("PEER", f"{ip}: traffic RESUMED after {now - p['last']:.0f}s of "
                            f"silence (last request before the gap: {p['last_path']})")
                p["silent"] = False
            p["last"], p["last_path"] = now, f"{path} -> {status}"
            p["req"] += 1
            p["in"] += n_in
            p["out"] += n_out
            bad = client_gone or error or (status or 0) >= 400
            if bad:
                p["err"] += 1
        if client_gone:
            log("PEER", f"{ip}: CLIENT HUNG UP mid-request {path} after {dur_s:.1f}s "
                        f"({n_in} bytes in, {n_out} bytes out, status {status})")
            log("DIAGNOSIS", "PEER_CLOSED — the site's side of the TCP connection "
                             "went away during a request: middlebox reset/timeout on "
                             "the path, or the site process died")
        elif error:
            log("PEER", f"{ip}: {path} raised {error} after {dur_s:.1f}s")
        elif (status or 0) >= 400:
            log("PEER", f"{ip}: {path} -> HTTP {status} after {dur_s:.1f}s")
        elif dur_s > 60:
            log("PEER", f"{ip}: slow request {path} took {dur_s:.1f}s "
                        f"({n_in + n_out} bytes)")

    def run(self):
        while True:
            time.sleep(10)
            now = time.time()
            with self.lock:
                for ip, p in self.peers.items():
                    if not p["silent"] and now - p["last"] > PEER_SILENCE_S:
                        p["silent"] = True
                        log("PEER", f"{ip}: SILENT — no Fleet request for "
                                    f"{now - p['last']:.0f}s (heartbeats are due every "
                                    f"~25s). Last: {p['last_path']} at "
                                    f"{datetime.fromtimestamp(p['last']):%H:%M:%S}")
                if now - self.last_summary > PEER_SUMMARY_S:
                    self.last_summary = now
                    for ip, p in self.peers.items():
                        log("PEER", f"{ip}: {p['req']} requests, {p['err']} failed, "
                                    f"{p['in']/1024**2:.0f} MB in, "
                                    f"{p['out']/1024**2:.0f} MB out, last "
                                    f"{now - p['last']:.0f}s ago"
                                    + (" (SILENT)" if p["silent"] else ""))


_LOOPBACK = ("127.", "::1", "localhost")


class FleetGuardMiddleware:
    """
    Pure-ASGI middleware for the SuperLink.

    Flower 1.45 serves the Fleet, Control and Runtime APIs on one port. Only the
    Fleet API (and /health) may be reached from another machine: the Control API
    submits runs — i.e. executes code on this server — and is refused to any
    non-loopback peer. Fleet requests from every peer are timed and fed to
    PeerWatch.
    """

    def __init__(self, app, watch: PeerWatch, counter: "TransferCounter" = None):
        self.app = app
        self.watch = watch
        self.counter = counter

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        client = scope.get("client") or ("?", 0)
        ip = str(client[0])
        path = scope.get("path", "")
        is_fleet = path.startswith("/v1/fleet/")
        if not ip.startswith(_LOOPBACK) and not (is_fleet or path == "/health"):
            log("GUARD", f"refused {scope.get('method')} {path} from {ip} "
                         f"(only the Fleet API is open to other machines)")
            body = b'{"detail":"forbidden"}'
            await send({"type": "http.response.start", "status": 403,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})
            return
        if not is_fleet:
            return await self.app(scope, receive, send)

        t0 = time.monotonic()
        st = {"in": 0, "out": 0, "status": None, "done": False, "gone": False}
        # chunk bytes per SuperNode for the ServerApp's progress lines
        obj_dir = _OBJECT_PATHS.get(path) if self.counter is not None else None
        ob = {"head": b"", "node": None, "pending": 0}

        def count_in(body):
            if ob["node"] is None and len(ob["head"]) < 64:
                ob["head"] += body[:64]
                ob["node"] = node_id_from_request_head(ob["head"])
            if obj_dir == "up":
                if ob["node"] is None:
                    ob["pending"] += len(body)
                else:
                    self.counter.add(ob["node"], "up", ob["pending"] + len(body))
                    ob["pending"] = 0

        async def rx():
            msg = await receive()
            if msg.get("type") == "http.request":
                st["in"] += len(msg.get("body", b""))
                if obj_dir:
                    count_in(msg.get("body", b""))
            elif msg.get("type") == "http.disconnect" and not st["done"]:
                st["gone"] = True
            return msg

        async def tx(msg):
            if msg.get("type") == "http.response.start":
                st["status"] = msg.get("status")
            elif msg.get("type") == "http.response.body":
                st["out"] += len(msg.get("body", b""))
                if obj_dir == "down" and ob["node"] is not None:
                    self.counter.add(ob["node"], "down", len(msg.get("body", b"")))
                if not msg.get("more_body"):
                    st["done"] = True
            await send(msg)

        error = None
        try:
            await self.app(scope, rx, tx)
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.watch.record(ip, path, st["status"], time.monotonic() - t0,
                              st["in"], st["out"], st["gone"], error)


# ---------------------------------------------------------------- transfer progress

TRANSFER_MIN_BYTES = 20 * 1024**2   # smaller messages (join, finish) print nothing
TRANSFER_STEP_PCT = 10
TRANSFER_STALL_S = 60.0
_OBJECT_PATHS = {"/v1/fleet/pull-object": "down", "/v1/fleet/push-object": "up"}


def progress_bar(pct: float, width: int = 20) -> str:
    n = max(0, min(width, int(round(pct / 100 * width))))
    return "[" + "#" * n + "." * (width - n) + "]"


def fmt_duration(s: float) -> str:
    s = int(max(0, s))
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


class TransferProgress:
    """
    Progress of one message's chunks between this SuperNode and the SuperLink.
    Prints a line at every 10 % (to the console, hence the SLURM .out and the
    connection log), a line if no chunk arrives for 60 s, and a final line.
    `exact` = the total is known (uploads); downloads use the size of the
    weights this site last saw, so they are shown as approximate and held at
    99 % until the last chunk is in.
    """

    def __init__(self, label: str, total: int, exact: bool):
        self.label, self.total, self.exact = label, int(total or 0), exact
        self.done_bytes = 0
        self.t0 = time.monotonic()
        self.t_last = self.t0
        self.next_pct = TRANSFER_STEP_PCT
        self.next_mb = 100
        self.finished = False
        self.lock = threading.Lock()
        threading.Thread(target=self._watch_stall, name="fl-transfer-stall",
                         daemon=True).start()

    def _say(self, text: str) -> None:
        print(f"[transfer] {self.label:<22} {text}", flush=True)

    def _rate(self) -> float:
        return self.done_bytes / max(time.monotonic() - self.t0, 1e-6)

    def add(self, n: int) -> None:
        with self.lock:
            self.done_bytes += n
            self.t_last = time.monotonic()
            mb, rate = self.done_bytes / 1024**2, self._rate()
            if self.total >= TRANSFER_MIN_BYTES:
                pct = min(100.0 * self.done_bytes / self.total, 99.0)
                if pct >= self.next_pct:
                    while self.next_pct <= pct:
                        self.next_pct += TRANSFER_STEP_PCT
                    eta = (self.total - self.done_bytes) / max(rate, 1)
                    self._say(f"{progress_bar(pct)} {pct:3.0f}%  "
                              f"{'' if self.exact else '~'}{mb:.0f}/"
                              f"{self.total / 1024**2:.0f} MB  "
                              f"{rate / 1024**2:.1f} MB/s  ETA {fmt_duration(eta)}")
            elif mb >= self.next_mb:   # size unknown: report every 100 MB
                self.next_mb += 100
                self._say(f"{mb:.0f} MB so far  {rate / 1024**2:.1f} MB/s")

    def done(self) -> None:
        with self.lock:
            self.finished = True
            if self.done_bytes >= TRANSFER_MIN_BYTES:
                took = time.monotonic() - self.t0
                self._say(f"{progress_bar(100)} 100%  {self.done_bytes / 1024**2:.0f} MB "
                          f"in {fmt_duration(took)} "
                          f"({self._rate() / 1024**2:.1f} MB/s)")

    def fail(self, exc: BaseException) -> None:
        with self.lock:
            self.finished = True
            if self.done_bytes:
                self._say(f"FAILED after {self.done_bytes / 1024**2:.0f} MB "
                          f"({fmt_duration(time.monotonic() - self.t0)}): "
                          f"{type(exc).__name__}: {exc}")

    def _watch_stall(self) -> None:
        warned_at = 0.0
        while True:
            time.sleep(5)
            with self.lock:
                if self.finished:
                    return
                if self.total and self.total < TRANSFER_MIN_BYTES:
                    continue
                if not self.done_bytes and not self.total:
                    continue
                idle = time.monotonic() - self.t_last
                if idle >= TRANSFER_STALL_S and idle - warned_at >= TRANSFER_STALL_S:
                    warned_at = idle
                    pct = (f"{min(100.0 * self.done_bytes / self.total, 99.0):.0f}% "
                           if self.total else "")
                    self._say(f"NO DATA for {fmt_duration(idle)} — stuck at {pct}"
                              f"({self.done_bytes / 1024**2:.0f} MB)")
                    log("DIAGNOSIS", f"STALL — {self.label}: no chunk for "
                                     f"{idle:.0f}s at {self.done_bytes} bytes")
                elif idle < TRANSFER_STALL_S:
                    warned_at = 0.0


def install_transfer_progress() -> None:
    """
    SuperNode: wrap the per-chunk pull/push between this node and the SuperLink
    (flwr.supernode.start_client_internal) with TransferProgress. Download size
    comes from the last upload this node made, or before the first one from the
    model size the ClientApp writes at join ($FL_TRANSFER_HINT).
    """
    import flwr.supernode.start_client_internal as sci

    hint_path = os.environ.get("FL_TRANSFER_HINT", "")
    last = {"bytes": 0}

    def expected_download() -> int:
        if last["bytes"]:
            return last["bytes"]
        try:
            return int(Path(hint_path).read_text().strip())
        except Exception:
            return 0

    orig_pull = sci.pull_objects
    orig_push = sci.push_object_contents_from_iterable

    def pull_objects(object_ids, pull_object_fn, *a, **kw):
        tr = TransferProgress("download from server", expected_download(), exact=False)

        def fn(object_id):
            data = pull_object_fn(object_id)
            tr.add(len(data))
            return data
        try:
            out = orig_pull(object_ids, fn, *a, **kw)
        except BaseException as exc:
            tr.fail(exc)
            raise
        tr.done()
        return out

    def push_object_contents_from_iterable(object_contents, push_object_fn, *a, **kw):
        items = list(object_contents)   # references into the object store, no copy
        total = sum(len(c) for _, c in items)
        if total >= TRANSFER_MIN_BYTES:
            last["bytes"] = total       # the server sends back weights of this size
        tr = TransferProgress("upload to server", total, exact=True)

        def fn(object_id, content):
            push_object_fn(object_id, content)
            tr.add(len(content))
        try:
            orig_push(items, fn, *a, **kw)
        except BaseException as exc:
            tr.fail(exc)
            raise
        tr.done()

    sci.pull_objects = pull_objects
    sci.push_object_contents_from_iterable = push_object_contents_from_iterable


def _varint(b: bytes, i: int):
    v = shift = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << shift
        if not c & 0x80:
            return v, i
        shift += 7


def node_id_from_request_head(b: bytes):
    """
    node_id of a Fleet Pull/PushObjectRequest from the first bytes of its body:
    field 1 is `node` (Node{node_id=1}) and Flower serialises deterministically,
    so it comes first. Returns None if more bytes are needed or it is not there.
    """
    try:
        if not b or b[0] != 0x0A:
            return None
        ln, i = _varint(b, 1)
        sub = b[i:i + ln]
        if len(sub) < ln or not sub or sub[0] != 0x08:
            return None
        return _varint(sub, 1)[0]
    except IndexError:
        return None


class TransferCounter(threading.Thread):
    """
    SuperLink: cumulative chunk bytes per SuperNode — "down" = pulled by the
    site, "up" = pushed by the site — written every 0.5 s to a small JSON file
    ($FL_TRANSFER_STATS) that the ServerApp reads to print per-site progress.
    """

    def __init__(self, path):
        super().__init__(name="fl-transfer-stats", daemon=True)
        self.path = Path(path)
        self.lock = threading.Lock()
        self.counts = {}

    def add(self, node_id, key: str, n: int) -> None:
        if not n:
            return
        with self.lock:
            c = self.counts.setdefault(str(node_id), {"down": 0, "up": 0})
            c[key] += n

    def run(self):
        tmp = self.path.with_suffix(".tmp")
        while True:
            with self.lock:
                data = {"t": time.time(), "nodes": {k: dict(v) for k, v in
                                                    self.counts.items()}}
            try:
                tmp.write_text(json.dumps(data))
                os.replace(tmp, self.path)
            except OSError:
                pass
            time.sleep(0.5)


# ---------------------------------------------------------------- entry point

def start_session(role: str, log_dir, extra=None, capture_console=True):
    """
    Open logs/connection_<role>_<stamp>.txt and start every recorder that
    applies to all roles. Returns the log path. Probe / peer watch are started
    separately by the launcher that needs them.
    """
    global _LOG
    log_dir = Path(log_dir).resolve()
    path = log_dir / f"connection_{role}_{datetime.now():%Y%m%d_%H%M%S}.txt"
    _LOG = DebugLog(path)
    os.environ["FL_DEBUG_LOG"] = str(path)

    log("SESSION", "=" * 70)
    log("SESSION", f"role={role} pid={os.getpid()} host={platform.node()} "
                   f"python={platform.python_version()} cwd={os.getcwd()}")
    log("SESSION", f"argv={' '.join(sys.argv)}")
    try:
        import flwr
        log("SESSION", f"flwr={flwr.__version__}")
    except Exception:
        pass
    for k in sorted(os.environ):
        if k.startswith("SLURM_") and k in ("SLURM_JOB_ID", "SLURM_JOB_NAME",
                                             "SLURM_JOB_NODELIST", "SLURM_MEM_PER_NODE",
                                             "SLURM_MEM_PER_CPU", "SLURM_TIMELIMIT",
                                             "SLURM_JOB_PARTITION"):
            log("SESSION", f"{k}={os.environ[k]}")
    for k, v in (extra or {}).items():
        log("SESSION", f"{k}={v}")
    log("SESSION", "=" * 70)

    _check_previous_session(log_dir, role, path)
    if capture_console:
        _capture_console()
    _install_signal_logging()
    _install_exit_logging()
    _bridge_python_logging()
    _SystemMonitor().start()
    print(f"[fl-debug] connection log: {path}", flush=True)
    return path
