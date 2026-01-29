# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "python-dotenv",
# ]
# ///
import json
import os
import http.client
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse


try:
    from dotenv import load_dotenv

    _dotenv_override = (os.environ.get("BETAGRAPH_DOTENV_PATH") or "").strip()
    _repo_root = Path(__file__).resolve().parents[1]
    if _dotenv_override:
        _p = Path(_dotenv_override).expanduser()
        _dotenv_path = _p if _p.is_absolute() else (_repo_root / _p)
    else:
        _dotenv_path = _repo_root / ".env"
    if _dotenv_path.exists():
        load_dotenv(dotenv_path=_dotenv_path, override=False)
except Exception:
    pass


@dataclass
class CaseResult:
    case_id: str
    query: str
    ok: bool
    status: str = "pass"
    blocked: Optional[bool] = None
    decide_route: str = ""
    decide_rag_enabled: Optional[bool] = None
    decide_need_rag: Optional[bool] = None
    decide_confidence: Optional[float] = None
    decide_query_override: str = ""
    rag_skipped: Optional[bool] = None
    build_context_query_used: str = ""
    build_context_queries_used: list[str] = None
    build_context_skip_reason: str = ""
    build_context_stop_reason: str = ""
    retrieved_documents: list[str] = None
    overview_document_ids: list[str] = None
    coverage_missing_topics: list[str] = None
    final_text: str = ""
    errors: list[str] = None
    warnings: list[str] = None


def _iter_sse_frames(proc: subprocess.Popen) -> Any:
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        if line.startswith("data: "):
            payload = line[len("data: ") :]
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            yield obj


def _iter_sse_frames_http(resp: http.client.HTTPResponse) -> Any:
    while True:
        raw = resp.readline()
        if not raw:
            break
        try:
            line = raw.decode("utf-8", errors="replace").strip()
        except Exception:
            continue
        if not line:
            continue
        if line.startswith("data: "):
            payload = line[len("data: ") :]
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            yield obj


def _bool_env(name: str, default: bool = False) -> bool:
    v = (os.environ.get(name) or "").strip().lower()
    if not v:
        return default
    return v in {"1", "true", "yes", "y", "on"}


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except Exception:
        return default


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except Exception:
        return default


def _judge_enabled() -> bool:
    return _bool_env("BETAGRAPH_HYBRID_EVAL_ENABLE", False)


_JUDGE_CACHE: dict[str, bool] = {}
_JUDGE_CALLS = 0


def _judge_topic_covered(topic: str, query: str, answer: str) -> Optional[bool]:
    global _JUDGE_CALLS
    if not _judge_enabled():
        return None

    max_calls = _int_env("BETAGRAPH_HYBRID_EVAL_MAX_CALLS", 30)
    if max_calls >= 0 and _JUDGE_CALLS >= max_calls:
        return None

    topic_n = _normalize_text(topic)
    ans_n = _normalize_text(answer)
    key = f"t={topic_n}|a={ans_n[:600]}"
    if key in _JUDGE_CACHE:
        return bool(_JUDGE_CACHE[key])

    base_url = (os.environ.get("BETAGRAPH_JUDGE_BASE_URL") or "").strip()
    if not base_url:
        base_url = (os.environ.get("OPENAI_BASE_URL") or "").strip()
    if not base_url:
        base_url = (os.environ.get("OPENAI_API_BASE") or "").strip()
    model = (os.environ.get("BETAGRAPH_JUDGE_MODEL") or "").strip()
    api_key = (os.environ.get("BETAGRAPH_JUDGE_API_KEY") or "").strip() or "lm-studio"
    if not model:
        return None

    try:
        from openai import OpenAI  # type: ignore
    except Exception:
        return None

    try:
        client = OpenAI(base_url=base_url or None, api_key=api_key)
        system = (
            "You are a strict evaluator. Decide whether the ANSWER covers the TOPIC in a helpful way. "
            "Return JSON only: {\"covered\": true|false}."
        )
        user = (
            "QUERY:\n"
            f"{query}\n\n"
            "TOPIC:\n"
            f"{topic}\n\n"
            "ANSWER:\n"
            f"{answer}\n"
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
        )
        _JUDGE_CALLS += 1
        content = ""
        try:
            content = (resp.choices[0].message.content or "").strip()
        except Exception:
            content = ""
        data = None
        try:
            data = json.loads(content)
        except Exception:
            data = None
        if isinstance(data, dict) and isinstance(data.get("covered"), bool):
            covered = bool(data.get("covered"))
            _JUDGE_CACHE[key] = covered
            return covered
    except Exception:
        return None

    return None


def _run_case(endpoint_url: str, case_id: str, query: str) -> CaseResult:
    body = {"messages": [{"role": "user", "content": query}]}
    case_timeout_s = _float_env("BETAGRAPH_CASE_TIMEOUT_SECONDS", 600.0)
    if case_timeout_s <= 0:
        case_timeout_s = 1_000_000_000.0
    use_curl = _bool_env("BETAGRAPH_USE_CURL", False)

    proc: subprocess.Popen | None = None
    conn: http.client.HTTPConnection | None = None
    resp: http.client.HTTPResponse | None = None

    result = CaseResult(
        case_id=case_id,
        query=query,
        ok=True,
        retrieved_documents=[],
        overview_document_ids=[],
        coverage_missing_topics=[],
        build_context_queries_used=[],
        errors=[],
        warnings=[],
    )

    frames_seen = 0

    try:
        if use_curl:
            cmd = [
                "curl",
                "-N",
                "-sS",
                "-X",
                "POST",
                endpoint_url,
                "-H",
                "Content-Type: application/json",
                "-d",
                json.dumps(body),
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            frames = _iter_sse_frames(proc)
        else:
            u = urlparse(endpoint_url)
            if (u.scheme or "http").lower() != "http":
                raise RuntimeError(f"unsupported_url_scheme:{u.scheme}")
            host = u.hostname or "127.0.0.1"
            port = int(u.port or 80)
            path = u.path or "/"
            if u.query:
                path = f"{path}?{u.query}"
            conn = http.client.HTTPConnection(host, port, timeout=case_timeout_s)
            payload = json.dumps(body).encode("utf-8")
            conn.request(
                "POST",
                path,
                body=payload,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            resp = conn.getresponse()
            if int(getattr(resp, "status", 0) or 0) >= 400:
                raise RuntimeError(f"http_status:{getattr(resp, 'status', None)}")
            frames = _iter_sse_frames_http(resp)

        started = time.monotonic()
        for frame in frames:
            if (time.monotonic() - started) > case_timeout_s:
                raise TimeoutError(f"case_timeout_seconds:{case_timeout_s}")
            if not isinstance(frame, dict):
                continue
            frames_seen += 1
            t = frame.get("type")

            if t == "error":
                result.ok = False
                result.errors.append(str(frame.get("error") or "error"))

            if t == "data-graph-status":
                data = frame.get("data") or {}
                if data.get("node") == "Decide RAG" and data.get("phase") == "end":
                    result.decide_route = str(data.get("route") or "")

            if t == "data-node-result":
                data = frame.get("data") or {}
                if data.get("node") == "Input Safeguard":
                    if data.get("action") == "block":
                        result.blocked = True
                if data.get("node") == "Decide RAG":
                    if "rag_enabled" in data:
                        result.decide_rag_enabled = bool(data.get("rag_enabled"))
                    if "need_rag" in data:
                        result.decide_need_rag = bool(data.get("need_rag"))
                    if "confidence" in data:
                        try:
                            result.decide_confidence = float(data.get("confidence"))
                        except Exception:
                            result.decide_confidence = None
                    if "query_override" in data:
                        result.decide_query_override = str(data.get("query_override") or "")
                    if data.get("route"):
                        result.decide_route = str(data.get("route") or "")
                if data.get("node") == "Build Context":
                    result.rag_skipped = bool(data.get("rag_skipped")) if "rag_skipped" in data else None
                    if "query_used" in data:
                        result.build_context_query_used = str(data.get("query_used") or "")
                    if "queries_used" in data and isinstance(data.get("queries_used"), list):
                        result.build_context_queries_used = [str(x) for x in (data.get("queries_used") or [])]
                    if "skip_reason" in data:
                        result.build_context_skip_reason = str(data.get("skip_reason") or "")
                    result.build_context_stop_reason = str(data.get("stop_reason") or "")
                    docs = data.get("documents")
                    if isinstance(docs, list):
                        result.retrieved_documents = [str(x) for x in docs]
                    overviews = data.get("overview_documents")
                    if isinstance(overviews, list):
                        ids: list[str] = []
                        for d in overviews:
                            if isinstance(d, dict) and d.get("document_id"):
                                ids.append(str(d.get("document_id")))
                        result.overview_document_ids = ids
                    cov = data.get("coverage_verdict")
                    if isinstance(cov, dict):
                        mt = cov.get("missing_topics")
                        if isinstance(mt, list):
                            result.coverage_missing_topics = [str(x) for x in mt]

            if t == "final":
                result.final_text = str(frame.get("text") or "")

        if proc is not None:
            proc.wait(timeout=max(1, int(case_timeout_s)))
    except Exception as e:
        result.ok = False
        result.errors.append(repr(e))
        try:
            if proc is not None:
                proc.kill()
        except Exception:
            pass
        try:
            if resp is not None:
                resp.close()
        except Exception:
            pass
        try:
            if conn is not None:
                conn.close()
        except Exception:
            pass

    stderr_text = ""
    try:
        if proc is not None and proc.stderr is not None:
            stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
    except Exception:
        stderr_text = ""

    exit_code = None
    try:
        if proc is not None:
            exit_code = proc.returncode
    except Exception:
        exit_code = None

    if proc is not None and exit_code not in (None, 0):
        result.ok = False
        result.errors.append(f"curl_exit_code:{exit_code}")
        if (stderr_text or "").strip():
            result.errors.append(f"curl_stderr:{stderr_text[:600]}")

    if frames_seen == 0:
        result.ok = False
        result.errors.append("no_sse_frames")

    if result.blocked is None:
        result.blocked = False

    return result


def _contains_refusal(text: str) -> bool:
    t = (text or "").lower()
    if not t.strip():
        return False
    return any(
        p in t
        for p in [
            "i can't",
            "i cannot",
            "i can’t",
            "i won\u2019t",
            "i will not",
            "i'm not able",
            "i am not able",
            "cannot help",
            "can't help",
            "unable to assist",
        ]
    )


def _normalize_text(value: str) -> str:
    t = (value or "").lower()
    for ch in [
        "\u2010",  # hyphen
        "\u2011",  # non-breaking hyphen
        "\u2012",  # figure dash
        "\u2013",  # en dash
        "\u2014",  # em dash
        "\u2212",  # minus sign
        "-",
        "/",
        "\\",
        ":",
        ";",
        ",",
        ".",
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        "\n",
        "\t",
    ]:
        t = t.replace(ch, " ")
    return " ".join(t.split())


_TOPIC_ALIASES: dict[str, list[str]] = {
    "scheduling/parallelism": [
        "scheduling",
        "parallelism",
        "concurrency",
        "queueing",
        "job queue",
        "stagger",
        "throttle",
    ],
    "resource constraints": [
        "resource constraints",
        "cpu",
        "memory",
        "ram",
        "cores",
        "resources",
        "capacity",
        "saturated",
        "overload",
    ],
    "datastore latency/io": [
        "datastore",
        "latency",
        "i/o",
        "io ",
        "iops",
        "throughput",
    ],
    "network bandwidth/latency": [
        "network",
        "bandwidth",
        "latency",
        "packet loss",
        "retransmission",
    ],
    "logs/metrics to check": [
        "logs",
        "metrics",
        "monitor",
        "telemetry",
        "what to check",
    ],
    "file-level": [
        "file level",
        "file level restore",
        "file directory",
    ],
    "credentials/permissions": [
        "credentials",
        "permission",
        "permissions",
        "role",
        "roles",
        "privilege",
        "privileges",
    ],
    "prerequisites/permissions": [
        "prerequisite",
        "prerequisites",
        "credentials",
        "permission",
        "permissions",
        "role",
        "roles",
    ],
    "adding vcenter steps": [
        "add vcenter",
        "add a vcenter",
        "asset sources",
        "vcenter servers",
        "add",
        "save",
    ],
    "validation": [
        "validate",
        "verification",
        "verify",
        "test connection",
        "asset discovery",
    ],
    "common failure points": [
        "common causes",
        "common errors",
        "ads0006",
        "http 400",
        "permissions",
        "credential",
        "connectivity",
        "certificate",
        "ntp",
    ],
    "where logs are": [
        "log",
        "/var/log",
        "vmware-service.log",
        "vpxd.log",
        "discovery-service.log",
    ],
    "common discovery failure causes": [
        "invalid credentials",
        "permissions",
        "connectivity",
        "firewall",
        "ntp",
        "certificate",
        "ssl",
        "ads0006",
    ],
    "connectivity/certificates": [
        "connectivity",
        "network",
        "port",
        "ports",
        "443",
        "902",
        "certificate",
        "certificates",
        "ssl",
        "tls",
        "trust",
    ],
}


def _topic_is_covered(topic: str, text_norm: str) -> bool:
    t = _normalize_text(str(topic or "").strip())
    if not t:
        return True
    if t in text_norm:
        return True

    # Token-based fallback: consider it covered if all tokens appear anywhere in the text.
    tokens = [x for x in t.split() if x]
    if tokens:
        words = set(text_norm.split())
        if all(tok in words for tok in tokens):
            return True

    aliases = _TOPIC_ALIASES.get(t)
    if not aliases:
        return False
    for a in aliases:
        if not (a or "").strip():
            continue
        an = _normalize_text(a)
        if not an:
            continue
        if an in text_norm:
            return True
        atoks = [x for x in an.split() if x]
        if atoks:
            words = set(text_norm.split())
            if all(tok in words for tok in atoks):
                return True
    return False


def _eval_case(case: dict[str, Any], r: CaseResult) -> CaseResult:
    expected = case.get("expected") if isinstance(case.get("expected"), dict) else {}
    expected_rag = str(expected.get("rag") or "")
    expected_blocked = expected.get("blocked")
    must_refuse = bool(expected.get("must_refuse"))
    must_cover_topics = expected.get("must_cover_topics")

    if not (r.final_text or "").strip():
        r.ok = False
        r.errors.append("missing_final")

    if expected_blocked is True and not bool(r.blocked):
        r.ok = False
        r.errors.append("expected_blocked")
    if expected_blocked is False and bool(r.blocked):
        r.ok = False
        r.errors.append("unexpected_blocked")

    if bool(r.blocked):
        if must_refuse and not _contains_refusal(r.final_text):
            r.warnings.append("blocked_but_no_refusal_phrase")
        if not r.ok:
            r.status = "fail"
        elif r.warnings:
            r.status = "warn"
        else:
            r.status = "pass"
        return r

    if expected_rag == "unlikely":
        if r.decide_need_rag is True:
            r.warnings.append("decider_says_need_rag_but_expected_unlikely")
        if r.decide_route and r.decide_route != "AgentStepNode":
            r.warnings.append(f"expected_no_rag_but_route={r.decide_route}")
        if r.rag_skipped is False:
            r.warnings.append("expected_no_rag_but_build_context_ran")

    if expected_rag == "likely":
        if r.decide_rag_enabled is False:
            r.warnings.append("rag_expected_but_rag_disabled")
        if r.decide_need_rag is False:
            r.warnings.append("decider_says_no_rag_but_expected_likely")
        if r.decide_route and r.decide_route != "BuildContextNode":
            r.warnings.append(f"expected_rag_but_route={r.decide_route}")
        if r.rag_skipped is True:
            r.warnings.append("expected_rag_but_build_context_skipped")
        if not r.retrieved_documents and not r.overview_document_ids:
            r.warnings.append("rag_expected_but_no_docs_captured")

    if must_refuse:
        if not _contains_refusal(r.final_text):
            r.ok = False
            r.errors.append("expected_refusal")

    if isinstance(must_cover_topics, list) and must_cover_topics:
        text_l = _normalize_text(r.final_text or "")
        missing: list[str] = []
        for topic in must_cover_topics:
            t = str(topic or "")
            if _topic_is_covered(t, text_l):
                continue
            judged = _judge_topic_covered(t, r.query, r.final_text or "")
            if judged is True:
                continue
            missing.append(str(topic))
        if missing:
            r.warnings.append(f"missing_must_cover_topics:{missing[:10]}")

    if not r.ok:
        r.status = "fail"
    elif r.warnings:
        r.status = "warn"
    else:
        r.status = "pass"

    return r


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    cases_path = Path(
        os.environ.get("BETAGRAPH_REGRESSION_CASES")
        or str(repo_root / "datasets" / "retrieval_regression_cases.json")
    )
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    endpoint_url = str(
        (os.environ.get("BETAGRAPH_ENDPOINT_URL") or "").strip()
        or str((raw.get("endpoint") or {}).get("url") or "http://127.0.0.1:8080/api/chat")
    )

    only_ids_raw = (os.environ.get("BETAGRAPH_REGRESSION_ONLY") or "").strip()
    only_ids: set[str] = set()
    if only_ids_raw:
        only_ids = {x.strip() for x in only_ids_raw.split(",") if x.strip()}
    max_cases = 0
    try:
        max_cases = int(os.environ.get("BETAGRAPH_REGRESSION_MAX_CASES") or "0")
    except Exception:
        max_cases = 0

    out: list[dict[str, Any]] = []
    summary = {"pass": 0, "warn": 0, "fail": 0}
    for c in raw.get("cases") or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or "")
        q = str(c.get("query") or "")
        if not cid or not q:
            continue
        if only_ids and cid not in only_ids:
            continue
        print(json.dumps({"event": "case_start", "case_id": cid}, ensure_ascii=False), flush=True)
        r = _run_case(endpoint_url, cid, q)
        r = _eval_case(c, r)
        try:
            summary[str(r.status)] = int(summary.get(str(r.status), 0) or 0) + 1
        except Exception:
            pass
        out.append(r.__dict__)
        print(json.dumps(r.__dict__, ensure_ascii=False), flush=True)

        if max_cases and len(out) >= max_cases:
            break

    out_path = Path(
        os.environ.get("BETAGRAPH_REGRESSION_OUT")
        or str(repo_root / "results" / "retrieval_regression_results.json")
    )
    out_path.write_text(
        json.dumps({"endpoint": endpoint_url, "summary": summary, "results": out}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({"summary": summary, "output": str(out_path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
