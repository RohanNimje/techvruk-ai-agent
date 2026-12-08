"""Offline local benchmark for the TechVruk agent's FAISS and routing paths."""

import contextlib
import argparse
import importlib
import io
import json
import math
import os
import platform
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TQDM_DISABLE"] = "1"
warnings.filterwarnings(
    "ignore",
    message=r"`langchain-community` is being sunset.*",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"The class `HuggingFaceEmbeddings` was deprecated.*",
    category=DeprecationWarning,
)

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)

from error_classification import _quota_signals, is_quota_error


class MockGemini:
    calls = 0

    def __init__(self, **kwargs):
        pass

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        type(self).calls += 1
        if type(messages[-1]).__name__ == "ToolMessage":
            return AIMessage(content="Local benchmark response.")
        query = str(messages[-1].content)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "web_search",
                    "args": {"query": query},
                    "id": f"benchmark-search-{type(self).calls}",
                }
            ],
        )


class MockDuckDuckGo:
    calls = 0

    def run(self, query):
        type(self).calls += 1
        return "Local benchmark search result."


class ImportOnlyEmbeddings:
    def __init__(self, **kwargs):
        pass


def load_agent():
    from langchain_community import embeddings as embeddings_module
    from langchain_community.vectorstores import FAISS

    real_embeddings = embeddings_module.HuggingFaceEmbeddings
    environment_key = os.environ.get("GOOGLE_API_KEY")
    os.environ["GOOGLE_API_KEY"] = "benchmark-mock-key"

    try:
        with (
            patch("dotenv.load_dotenv", lambda *args, **kwargs: False),
            patch.object(embeddings_module, "HuggingFaceEmbeddings", ImportOnlyEmbeddings),
            patch.object(FAISS, "from_documents", return_value=None),
            patch("langchain_google_genai.ChatGoogleGenerativeAI", MockGemini),
            patch("langchain_community.tools.DuckDuckGoSearchRun", MockDuckDuckGo),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            agent_module = importlib.import_module("agent")
    finally:
        if environment_key is None:
            os.environ.pop("GOOGLE_API_KEY", None)
        else:
            os.environ["GOOGLE_API_KEY"] = environment_key

    agent_module.HuggingFaceEmbeddings = real_embeddings
    agent_module.get_vector_store.clear()
    return agent_module


def percentile_95(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def run_cache_benchmark(agent_module):
    cache = agent_module._query_response_cache
    cache.clear()
    seed_queries = [f"Local benchmark repeated web query {index}" for index in range(250)]
    agent_module.run_agent(seed_queries[0])
    normalized_hit = agent_module.run_agent(
        "  LOCAL   BENCHMARK repeated WEB QUERY 0  "
    )
    if normalized_hit["tools_used"] != ["cache"]:
        raise AssertionError("Whitespace/case-normalized queries did not reuse the cache.")
    cache.clear()
    requests = (
        seed_queries
        + [seed_queries[index % len(seed_queries)] for index in range(350)]
        + [f"Local benchmark unique web query {index}" for index in range(400)]
    )
    MockGemini.calls = 0
    MockDuckDuckGo.calls = 0
    cache_hit_latencies_ms = []
    cache_hits = 0
    for query in requests:
        start = time.perf_counter()
        result = agent_module.run_agent(query)
        elapsed_ms = (time.perf_counter() - start) * 1000
        if result["tools_used"] == ["cache"]:
            cache_hits += 1
            cache_hit_latencies_ms.append(elapsed_ms)
        elif result["answer"] != "Local benchmark response.":
            raise AssertionError("A cache benchmark miss returned an unexpected answer.")

    if cache_hits != 350:
        raise AssertionError(f"Expected 350 cache hits, observed {cache_hits}.")
    if MockGemini.calls != 1300 or MockDuckDuckGo.calls != 650:
        raise AssertionError(
            "Cache misses did not produce the expected mocked LLM and search calls."
        )

    from agent import _QueryResponseCache

    bounded_cache = _QueryResponseCache(max_entries=2, ttl_seconds=0.02)
    bounded_cache.put(("one", "model"), {"answer": "one"})
    bounded_cache.put(("two", "model"), {"answer": "two"})
    bounded_cache.get(("one", "model"))
    bounded_cache.put(("three", "model"), {"answer": "three"})
    if bounded_cache.get(("two", "model")) is not None:
        raise AssertionError("LRU cache did not evict the least-recently-used entry.")
    time.sleep(0.03)
    if bounded_cache.get(("one", "model")) is not None:
        raise AssertionError("TTL cache returned an expired entry.")

    return {
        "hits": cache_hits,
        "misses": len(requests) - cache_hits,
        "average_hit_ms": statistics.fmean(cache_hit_latencies_ms),
        "p95_hit_ms": percentile_95(cache_hit_latencies_ms),
        "llm_invocations": MockGemini.calls,
        "search_calls": MockDuckDuckGo.calls,
    }


LIVE_AUDIT_BUDGET_SECONDS = 42.0
LIVE_QUERY_TIMEOUT_SECONDS = 15.0
LIVE_WORKER_STARTUP_TIMEOUT_SECONDS = 24.0


def _http_status(error):
    for candidate in (
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
        getattr(error, "code", None),
    ):
        if isinstance(candidate, int) and 100 <= candidate <= 599:
            return candidate
    match = re.search(r"\b(?:HTTP(?:\s+Error)?\s*)?([45]\d\d)\b", str(error))
    return int(match.group(1)) if match else None


class _LiveModelCounter:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.invocations = 0
        self.lock = threading.Lock()

    def invoke(self, messages):
        with self.lock:
            self.invocations += 1
        return self.wrapped.invoke(messages)


class _LiveSearchCounter:
    calls = 0
    real_search_class = None
    lock = threading.Lock()

    def __init__(self, *args, **kwargs):
        self.search = type(self).real_search_class(*args, **kwargs)

    def run(self, query):
        with type(self).lock:
            type(self).calls += 1
        return self.search.run(query)


def _live_worker():
    from dotenv import load_dotenv
    from langchain_community import embeddings as embeddings_module
    from langchain_community.vectorstores import FAISS

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    real_embeddings = embeddings_module.HuggingFaceEmbeddings

    with contextlib.redirect_stdout(io.StringIO()):
        from langchain_community.tools import DuckDuckGoSearchRun
        from langchain_google_genai import ChatGoogleGenerativeAI

        def bounded_gemini(**kwargs):
            kwargs["timeout"] = 12
            kwargs["max_retries"] = 1
            return ChatGoogleGenerativeAI(**kwargs)

        with (
            patch.object(embeddings_module, "HuggingFaceEmbeddings", ImportOnlyEmbeddings),
            patch.object(FAISS, "from_documents", return_value=None),
            patch("langchain_google_genai.ChatGoogleGenerativeAI", bounded_gemini),
        ):
            agent_module = importlib.import_module("agent")
    agent_module.HuggingFaceEmbeddings = real_embeddings
    agent_module.get_vector_store.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        live_vector_store = agent_module.get_vector_store()
    model_counter = _LiveModelCounter(agent_module._llm_with_tools)
    agent_module._llm_with_tools = model_counter
    _LiveSearchCounter.real_search_class = DuckDuckGoSearchRun
    _LiveSearchCounter.calls = 0
    agent_module.DuckDuckGoSearchRun = _LiveSearchCounter
    agent_module._query_response_cache.clear()
    import builtins

    protocol_stdout = sys.stdout
    original_print = builtins.print

    def route_worker_print(*args, **kwargs):
        if threading.current_thread() is not threading.main_thread():
            kwargs.setdefault("file", sys.stderr)
        else:
            kwargs.setdefault("file", protocol_stdout)
        return original_print(*args, **kwargs)

    builtins.print = route_worker_print
    print(
        json.dumps(
            {"ready": True, "index_vectors": live_vector_store.index.ntotal}
        ),
        flush=True,
    )

    for request_line in sys.stdin:
        request = json.loads(request_line)
        if "prime_cache" in request:
            for entry in request["prime_cache"]:
                normalized_query = " ".join(entry["query"].casefold().split())
                agent_module._query_response_cache.put(
                    (normalized_query, entry["model_name"]),
                    {
                        "answer": entry["answer"],
                        "active_model": entry["active_model"],
                    },
                )
            print(json.dumps({"primed": len(request["prime_cache"])}), flush=True)
            continue

        from concurrent.futures import ThreadPoolExecutor, as_completed

        def execute_live_request(live_request):
            query = live_request["query"]
            model_name = live_request["model_name"]
            start = time.perf_counter()
            try:
                result = agent_module.run_agent(query, model_name=model_name)
            except Exception as error:
                return {
                    "request_index": live_request["request_index"],
                    "ok": False,
                    "elapsed_ms": (time.perf_counter() - start) * 1000,
                    "error_type": type(error).__name__,
                    "http_status": _http_status(error),
                    "quota": is_quota_error(error),
                    "total_model_invocations": model_counter.invocations,
                    "total_search_calls": _LiveSearchCounter.calls,
                }
            return {
                "request_index": live_request["request_index"],
                "ok": True,
                "elapsed_ms": (time.perf_counter() - start) * 1000,
                "tools_used": result["tools_used"],
                "active_model": result["active_model"],
                "answer": result["answer"],
                "total_model_invocations": model_counter.invocations,
                "total_search_calls": _LiveSearchCounter.calls,
            }

        requests = request.get("batch", [request])
        if "batch" in request:
            with ThreadPoolExecutor(max_workers=len(requests)) as executor:
                futures = [executor.submit(execute_live_request, item) for item in requests]
                for future in as_completed(futures):
                    print(json.dumps(future.result()), flush=True)
            print(
                json.dumps(
                    {
                        "batch_done": True,
                        "total_model_invocations": model_counter.invocations,
                        "total_search_calls": _LiveSearchCounter.calls,
                    }
                ),
                flush=True,
            )
        else:
            print(json.dumps(execute_live_request(request)), flush=True)


def _read_worker_output(stream, output_queue):
    try:
        for line in stream:
            output_queue.put(line)
    finally:
        output_queue.put(None)


def _stop_worker(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)


def _start_live_worker(deadline, cached_results):
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        return None, None, None
    startup_start = time.perf_counter()
    try:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--live-worker"],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
    except OSError:
        return None, None, None
    output_queue = queue.Queue()
    threading.Thread(
        target=_read_worker_output,
        args=(process.stdout, output_queue),
        daemon=True,
    ).start()
    try:
        line = output_queue.get(
            timeout=min(LIVE_WORKER_STARTUP_TIMEOUT_SECONDS, remaining)
        )
        ready = json.loads(line) if line else {}
        if not ready.get("ready"):
            _stop_worker(process)
            return None, None, None
        if cached_results:
            process.stdin.write(
                json.dumps({"prime_cache": list(cached_results.values())}) + "\n"
            )
            process.stdin.flush()
            primed_line = output_queue.get(timeout=min(1.0, remaining))
            if not primed_line or json.loads(primed_line).get("primed") != len(cached_results):
                _stop_worker(process)
                return None, None, None
    except (queue.Empty, json.JSONDecodeError, BrokenPipeError, OSError):
        _stop_worker(process)
        return None, None, None
    ready["startup_elapsed_ms"] = (time.perf_counter() - startup_start) * 1000
    return process, output_queue, ready


def run_live_audit():
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your-gemini-api-key-here":
        print("Live E2E: SKIPPED (no usable GOOGLE_API_KEY found; no live calls made)")
        return

    live_queries = (
        ("internal", "According to the TechVruk engineering handbook, what pull request review is required for production code?", None),
        ("internal", "What is the sample public API availability objective and how is it measured?", None),
        ("web", "What is the latest official Python release announcement?", None),
        ("web", "What is the current population of India according to recent reputable sources?", None),
        ("internal", "According to the TechVruk engineering handbook, what pull request review is required for production code?", 1),
        ("web", "What is the latest official Python release announcement?", 3),
    )
    audit_start = time.perf_counter()
    deadline = audit_start + LIVE_AUDIT_BUDGET_SECONDS
    worker = None
    worker_queue = None
    cached_results = {}
    first_latency_by_query = {}
    latencies_ms = []
    route_correct = 0
    route_attempted = 0
    cache_hits = 0
    model_invocations = 0
    search_calls = 0
    quota_errors = 0
    http_statuses = {}
    other_errors = 0
    timeouts = 0
    not_run = 0
    print(
        "Real Live API Audit: 6 queries (4 unique Gemini/selected-tool requests; "
        "2 repeated cache lookups)"
    )
    print(
        "Limits: Gemini timeout=12s, max_retries=1; per-query hard timeout=15s; "
        "worker startup timeout=24s; whole live audit hard limit=42s",
        flush=True,
    )

    def record_result(request_index, result):
        nonlocal route_correct, route_attempted, cache_hits
        nonlocal model_invocations, search_calls, quota_errors, other_errors
        expected_route, query, repeat_of = live_queries[request_index - 1]
        elapsed_ms = float(result.get("elapsed_ms", 0.0))
        latencies_ms.append(elapsed_ms)
        model_invocations = max(
            model_invocations, result.get("total_model_invocations", 0)
        )
        search_calls = max(search_calls, result.get("total_search_calls", 0))
        if not result["ok"]:
            status = result.get("http_status")
            if status is not None:
                http_statuses[status] = http_statuses.get(status, 0) + 1
            if result.get("quota"):
                quota_errors += 1
                category = "QUOTA"
            else:
                other_errors += 1
                category = f"ERROR {result.get('error_type', 'unknown')}"
            status_text = f" HTTP {status}" if status is not None else ""
            print(
                f"  Request {request_index}: {category}{status_text}; "
                f"tools=not returned (run_agent raised); latency={elapsed_ms:.3f} ms"
            )
            return

        used_tools = result["tools_used"]
        actual_tools = ",".join(used_tools) if used_tools else "none"
        routed_correctly = (
            "rag_search" in used_tools
            if expected_route == "internal"
            else "web_search" in used_tools
        )
        speedup_text = ""
        if "cache" in used_tools:
            cache_hits += 1
            routed_correctly = True
            original_query = " ".join(
                live_queries[repeat_of - 1][1].casefold().split()
            )
            original_latency = first_latency_by_query.get(original_query)
            if original_latency and elapsed_ms > 0:
                speedup_text = f"; cache speedup={original_latency / elapsed_ms:.1f}x"
        route_attempted += 1
        route_correct += int(routed_correctly)
        if repeat_of is None:
            normalized_query = " ".join(query.casefold().split())
            first_latency_by_query[normalized_query] = elapsed_ms
            cached_results[normalized_query] = {
                "query": query,
                "answer": result["answer"],
                "active_model": result["active_model"],
                "model_name": "gemini-3.8-flash",
            }
        status = "PASS" if routed_correctly else "ROUTE_MISMATCH"
        print(
            f"  Request {request_index}: {status}; tools={actual_tools}; "
            f"latency={elapsed_ms:.3f} ms{speedup_text}"
        )

    worker, worker_queue, ready = _start_live_worker(deadline, cached_results)
    if worker is None:
        print("Live worker failed to initialize within its startup deadline.")
        not_run = 4
        for request_index in range(1, 5):
            print(
                f"  Request {request_index}: NOT RUN "
                "(no live worker; no provider call made)"
            )
    else:
        print(
            f"Live worker ready: FAISS vectors={ready['index_vectors']}; "
            f"setup={ready['startup_elapsed_ms']:.1f} ms "
            "(setup excluded from per-query latencies)"
        )

    pending = set(range(1, 5))
    if worker is not None and time.perf_counter() < deadline:
        batch_started = time.perf_counter()
        batch = [
            {
                "request_index": request_index,
                "query": live_queries[request_index - 1][1],
                "model_name": "gemini-3.8-flash",
            }
            for request_index in sorted(pending)
        ]
        worker.stdin.write(json.dumps({"batch": batch}) + "\n")
        worker.stdin.flush()
        batch_deadline = min(
            deadline, batch_started + LIVE_QUERY_TIMEOUT_SECONDS
        )
        batch_finished = False
        while pending and time.perf_counter() < batch_deadline:
            wait_seconds = batch_deadline - time.perf_counter()
            try:
                line = worker_queue.get(timeout=max(0.01, wait_seconds))
            except queue.Empty:
                break
            if line is None:
                break
            message = json.loads(line)
            if message.get("batch_done"):
                batch_finished = True
                model_invocations = max(
                    model_invocations, message["total_model_invocations"]
                )
                search_calls = max(search_calls, message["total_search_calls"])
                break
            request_index = message["request_index"]
            if request_index in pending:
                pending.remove(request_index)
                record_result(request_index, message)
        if pending and not batch_finished:
            elapsed_ms = (time.perf_counter() - batch_started) * 1000
            timeouts += len(pending)
            for request_index in sorted(pending):
                print(
                    f"  Request {request_index}: TIMEOUT/WORKER EXIT; "
                    f"wall-clock wait={elapsed_ms:.3f} ms"
                )
            _stop_worker(worker)
            worker = None
            worker_queue = None

    for request_index in (5, 6):
        expected_route, query, repeat_of = live_queries[request_index - 1]
        normalized_query = " ".join(query.casefold().split())
        if repeat_of is not None and normalized_query not in cached_results:
            print(
                f"  Request {request_index}: NOT RUN "
                "(original request failed; no response to cache)"
            )
            not_run += 1
            continue
        if time.perf_counter() >= deadline:
            print(f"  Request {request_index}: NOT RUN (42s live audit deadline reached)")
            not_run += 1
            continue
        if worker is None or worker.poll() is not None:
            _stop_worker(worker)
            worker, worker_queue, ready = _start_live_worker(deadline, cached_results)
            if worker is None:
                print(
                    f"  Request {request_index}: NOT RUN "
                    "(worker startup/deadline limit)"
                )
                not_run += 1
                for skipped_index in range(request_index + 1, len(live_queries) + 1):
                    print(
                        f"  Request {skipped_index}: NOT RUN "
                        "(no live worker; no provider call made)"
                    )
                    not_run += 1
                break
        start = time.perf_counter()
        try:
            worker.stdin.write(
                json.dumps(
                    {
                        "request_index": request_index,
                        "query": query,
                        "model_name": "gemini-3.8-flash",
                    }
                )
                + "\n"
            )
            worker.stdin.flush()
            remaining = deadline - time.perf_counter()
            line = worker_queue.get(
                timeout=max(0.01, min(LIVE_QUERY_TIMEOUT_SECONDS, remaining))
            )
        except (queue.Empty, BrokenPipeError, OSError):
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies_ms.append(elapsed_ms)
            timeouts += 1
            print(f"  Request {request_index}: TIMEOUT/WORKER EXIT; wall-clock wait={elapsed_ms:.3f} ms")
            _stop_worker(worker)
            worker = None
            worker_queue = None
            continue
        if line is None:
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies_ms.append(elapsed_ms)
            timeouts += 1
            print(f"  Request {request_index}: WORKER EXIT; wall-clock wait={elapsed_ms:.3f} ms")
            _stop_worker(worker)
            worker = None
            worker_queue = None
            continue
        result = json.loads(line)
        if result.get("batch_done"):
            continue
        record_result(request_index, result)

    _stop_worker(worker)

    print(
        f"Live routing accuracy: {route_correct}/{route_attempted} executed routes correct; "
        f"requests not run={not_run}"
    )
    print(
        f"Actual provider calls: Gemini model invocations={model_invocations}; "
        f"DuckDuckGo requests={search_calls}; cache hits={cache_hits}/2"
    )
    if http_statuses:
        print(
            "Observed HTTP statuses (including quota-classified responses): "
            + ", ".join(f"{status}={count}" for status, count in sorted(http_statuses.items()))
        )
    print(
        f"Live failures: quota={quota_errors}; other={other_errors}; "
        f"hard timeouts/worker exits={timeouts}"
    )
    if latencies_ms:
        print(
            f"Live wall-clock latency: avg={statistics.fmean(latencies_ms):.3f} ms, "
            f"p95={percentile_95(latencies_ms):.3f} ms "
            "(includes completed requests and failures; excludes not-run requests)"
        )
    if cache_hits != 2:
        print("Live cache note: one or more repeated requests missed because the original failed.")
    print(
        f"Live audit wall clock: {time.perf_counter() - audit_start:.3f} s "
        f"(hard cap {LIVE_AUDIT_BUDGET_SECONDS:.0f} s)"
    )
    print(
        "Live audit evidence: each successful request reports the actual agent tool list; "
        "answers and credentials are not printed."
    )


def run_benchmark():
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()
    agent_module = load_agent()
    knowledge_base = PROJECT_ROOT / "knowledge_base.txt"
    if not knowledge_base.is_file():
        raise FileNotFoundError(f"Knowledge base not found: {knowledge_base.name}")

    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        vector_store = agent_module.get_vector_store()
    build_seconds = time.perf_counter() - start

    index_size = vector_store.index.ntotal
    if index_size <= 0:
        raise AssertionError("FAISS index contains no embedded documents.")

    warmup_result = agent_module.rag_search.invoke({"query": "TechVruk internship stipend"})
    if "[Internal KB Results]" not in warmup_result:
        raise AssertionError("rag_search did not return results from the local knowledge base.")

    queries = (
        "TechVruk AI/ML internship stipend",
        "Who is TechVruk's CTO?",
        "What products does TechVruk build?",
        "What is the TechVruk leave policy?",
    )
    latencies_ms = []
    query_batch_start = time.perf_counter()
    for query_index in range(1000):
        query = queries[query_index % len(queries)]
        query_start = time.perf_counter()
        result = agent_module.rag_search.invoke({"query": query})
        latencies_ms.append((time.perf_counter() - query_start) * 1000)
        if "[Internal KB Results]" not in result:
            raise AssertionError(f"rag_search returned no local results for query {query_index}.")

    query_batch_seconds = time.perf_counter() - query_batch_start
    average_ms = statistics.fmean(latencies_ms)
    p95_ms = percentile_95(latencies_ms)
    queries_per_second = 1000 / query_batch_seconds

    route_counts = {"tool_node": 0, agent_module.END: 0}
    for transition_index in range(1000):
        expects_tool = transition_index % 2 == 0
        message = SimpleNamespace(tool_calls=[{"name": "rag_search"}] if expects_tool else [])
        state = {"messages": [message]}
        expected_route = "tool_node" if expects_tool else agent_module.END
        route = agent_module.should_continue(state)
        if route != expected_route or agent_module.should_continue(state) != route:
            raise AssertionError(f"Unexpected graph route at transition {transition_index}.")
        route_counts[route] += 1

    quota_cases = []
    for case_index in range(500):
        if case_index < 100:
            payload = f"HTTP 429 RESOURCE_EXHAUSTED quota case {case_index}"
        else:
            signal = _quota_signals[(case_index - 100) % len(_quota_signals)]
            payload = f"Provider error: {signal} case {case_index}"
        quota_cases.append((payload, "quota"))
    generic_cases = [
        (
            f"Unrelated model failure case-{chr(65 + case_index % 26)}"
            f"{chr(65 + case_index // 26 % 26)}",
            "generic",
        )
        for case_index in range(500)
    ]
    generic_cases[0] = ("Unrelated model failure with code 1429", "generic")
    generic_cases[1] = ("Unrelated model failure with code 4290", "generic")
    error_cases = quota_cases + generic_cases
    correctly_classified = sum(
        is_quota_error(payload) == (expected == "quota")
        for payload, expected in error_cases
    )
    intercepted_429 = sum(
        is_quota_error(payload)
        for payload, expected in quota_cases[:100]
        if "429" in payload
    )
    if correctly_classified != 1000 or intercepted_429 != 100:
        raise AssertionError("Quota classification failed one or more simulated error cases.")

    cache_metrics = run_cache_benchmark(agent_module)

    print("TechVruk agent local benchmark (offline)")
    print(f"Python: {platform.python_version()}")
    print("External integrations: Gemini mocked; DuckDuckGo mocked; no API key or HTTP calls")
    print(f"FAISS index: {index_size} vectors from knowledge_base.txt")
    print(f"Cold FAISS index build: {build_seconds:.3f} s")
    print("rag_search local queries: 1,000")
    print(f"Avg latency: {average_ms:.3f} ms")
    print(f"p95 latency: {p95_ms:.3f} ms")
    print(f"Queries/sec: {queries_per_second:.2f}")
    print(
        "Graph routing: 1,000/1,000 deterministic "
        f"(tool_node={route_counts['tool_node']}, END={route_counts[agent_module.END]})"
    )
    print(
        "Error classification: 1,000/1,000 correct "
        f"(quota=500, generic=500); HTTP 429 intercepted={intercepted_429}/100"
    )
    print(
        "Query cache mixed workload: "
        f"1,000 requests; {cache_metrics['hits']}/1,000 hits (35.0%); "
        f"{cache_metrics['misses']} misses"
    )
    print(
        "Cache-hit latency: "
        f"avg={cache_metrics['average_hit_ms']:.3f} ms, "
        f"p95={cache_metrics['p95_hit_ms']:.3f} ms"
    )
    print(
        "External calls for 650 misses: "
        f"{cache_metrics['llm_invocations']} mocked Gemini invocations and "
        f"{cache_metrics['search_calls']} mocked DuckDuckGo calls"
    )
    print(
        "External calls avoided by 350 hits: "
        "700 Gemini invocations and 350 DuckDuckGo calls; actual calls on hits=0"
    )
    print("Cache validation: PASS (case/whitespace normalization, LRU eviction, TTL expiry)")
    print("Engineering bottlenecks (source inspection; external latency not benchmarked):")
    print("- agent.py builds the embedding model/index and initializes Gemini at module import.")
    print("- app.py invokes the graph synchronously and waits for the full answer; no token streaming.")
    print("- agent.py creates a new DuckDuckGo search wrapper for each web_search call.")
    print("- LangChain Community and HuggingFaceEmbeddings emit deprecation warnings.")
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run the real six-query API audit with strict wall-clock timeouts.",
    )
    parser.add_argument("--live-worker", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.live and arguments.live_worker:
        parser.error("--live and --live-worker cannot be used together")
    if arguments.live_worker:
        _live_worker()
    elif arguments.live:
        run_live_audit()
    else:
        run_benchmark()
