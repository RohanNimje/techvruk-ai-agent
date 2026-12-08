D:\03_Downloads_&_Media\Downloads\techvruk agent clone\techvruk-ai-agent\agent.py:84: LangChainDeprecationWarning: The class `HuggingFaceEmbeddings` was deprecated in LangChain 0.2.2 and will be removed in 1.0. An updated version of the class exists in the `langchain-huggingface package and should be used instead. To use it run `pip install -U `langchain-huggingface` and import as `from `langchain_huggingface import HuggingFaceEmbeddings``.
  embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
TechVruk agent local benchmark (offline)
Python: 3.14.3
External integrations: Gemini mocked; DuckDuckGo mocked; no API key or HTTP calls
FAISS index: 197 vectors from knowledge_base.txt
Cold FAISS index build: 3.218 s
rag_search local queries: 1,000
Avg latency: 13.805 ms
p95 latency: 17.670 ms
Queries/sec: 72.42
Graph routing: 1,000/1,000 deterministic (tool_node=500, END=500)
Error classification: 1,000/1,000 correct (quota=500, generic=500); HTTP 429 intercepted=100/100
Query cache mixed workload: 1,000 requests; 350/1,000 hits (35.0%); 650 misses
Cache-hit latency: avg=0.001 ms, p95=0.002 ms
External calls for 650 misses: 1300 mocked Gemini invocations and 650 mocked DuckDuckGo calls
External calls avoided by 350 hits: 700 Gemini invocations and 350 DuckDuckGo calls; actual calls on hits=0
Cache validation: PASS (case/whitespace normalization, LRU eviction, TTL expiry)
Engineering bottlenecks (source inspection; external latency not benchmarked):
- agent.py builds the embedding model/index and initializes Gemini at module import.
- app.py invokes the graph synchronously and waits for the full answer; no token streaming.
- agent.py creates a new DuckDuckGo search wrapper for each web_search call.
- LangChain Community and HuggingFaceEmbeddings emit deprecation warnings.

Real Live API Audit: 6 queries (4 unique Gemini/selected-tool requests; 2 repeated cache lookups)
Limits: Gemini timeout=12s, max_retries=1; per-query hard timeout=15s; worker startup timeout=24s; whole live audit hard limit=42s
Live worker ready: FAISS vectors=197; setup=18708.6 ms (setup excluded from per-query latencies)
  Request 4: QUOTA HTTP 503; tools=not returned (run_agent raised); latency=4223.124 ms
  Request 1: QUOTA HTTP 503; tools=not returned (run_agent raised); latency=7580.119 ms
  Request 2: ERROR GoogleAPIError HTTP 504; tools=not returned (run_agent raised); latency=10449.586 ms
  Request 3: ERROR GoogleAPIError HTTP 504; tools=not returned (run_agent raised); latency=11927.650 ms
  Request 5: NOT RUN (original request failed; no response to cache)
  Request 6: NOT RUN (original request failed; no response to cache)
Live routing accuracy: 0/0 executed routes correct; requests not run=2
Actual provider calls: Gemini model invocations=4; DuckDuckGo requests=0; cache hits=0/2
Observed quota HTTP statuses: 503=2, 504=2
Live failures: quota=2; other=2; hard timeouts/worker exits=0
Live wall-clock latency: avg=8545.120 ms, p95=11927.650 ms (includes completed requests and failures; excludes not-run requests)
Live cache note: one or more repeated requests missed because the original failed.
Live audit wall clock: 30.711 s (hard cap 42 s)
Live audit evidence: each successful request reports the actual agent tool list; answers and credentials are not printed.
