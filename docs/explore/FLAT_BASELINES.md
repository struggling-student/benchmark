# llama.cpp and vLLM on Flat nodes: Quadrant vs SNC4, HBM only vs HBM and DDR

Status: measured on 2026-12-22 and 2026-12-23 at harness commit `8d67de9` (ADR-050). Exploratory. 82 runs, all `valid`.
The run records name it `722d735`, its id before a commit message was edited; the files are identical.
Llama 3.1 8B Q8 unless stated. Every number is the median over separate launches, with [min–max]; each launch is one
warm-up and three measured requests after a 30 s prewarm. vLLM is `vllm-hbm` with one spare core per CPU node (`-r1d`);
llama.cpp is stock on all cores.

The two nodes are identical and differ only in the clustering mode (Quadrant or SNC4), so the differences below are the effect
of the mode.

**Limit.** vLLM with four ranks per socket was not run on Quadrant, so part of its SNC4 gain may come from the rank count.

## 1. Decode, 128 input and 128 output tokens (tok/s, n = 3)

| Engine | Memory | Sockets | Quadrant | SNC4 | Change |
| --- | --- | --- | --- | --- | --- |
| llama.cpp | HBM | 1 | 40.4 [40.3–40.6] | 30.0 [30.0–30.1] | −26 % |
| llama.cpp | HBM | 2 | 19.8 [19.6–20.2] | 19.5 [19.4–19.5] | −2 % |
| llama.cpp | HBM and DDR | 1 | 36.0 [35.9–36.0] | 25.8 [25.8–25.9] | −28 % |
| llama.cpp | HBM and DDR | 2 | 23.2 [22.8–23.2] | 21.6 [21.2–21.6] | −7 % |
| vLLM, domain ranks on SNC4 | HBM | 1 | 40.7 [40.6–40.8] | 49.5 [49.3–49.5] | +22 % |
| vLLM, domain ranks on SNC4 | HBM | 2 | 61.0 [60.6–61.7] | 73.1 [73.0–73.6] | +20 % |
| vLLM, domain ranks on SNC4 | HBM and DDR | 1 | 35.1 [34.7–35.1] | 41.1 [41.1–41.3] | +17 % |
| vLLM, domain ranks on SNC4 | HBM and DDR | 2 | 55.1 [54.5–55.5] | 62.5 [62.5–63.0] | +13 % |
| vLLM, socket ranks | HBM | 1 | 40.7 (same runs as above) | 31.0 [30.4–31.1] | −24 % |
| vLLM, socket ranks | HBM | 2 | 61.0 (same runs as above) | 46.9 [46.1–47.2] | −23 % |

- An engine that spreads one rank over the four domains loses about a quarter on SNC4, on one socket. This holds for both
  engines. vLLM gets it back, and more, with one rank per domain; llama.cpp has no such mode (ADR-050).
- HBM read bandwidth in decode, one socket, follows: llama.cpp 354 GB/s on Quadrant and 261 GB/s on SNC4; vLLM
  320 GB/s on Quadrant, 246 GB/s on SNC4 with a socket rank and 392 GB/s with domain ranks (first launch of each cell).
- llama.cpp is slower on two sockets than on one in both modes.
- Interleaving over HBM and DDR costs 10–17 %, except for llama.cpp on two sockets, where it is 11–17 % faster than HBM
  only and still slower than one socket.

## 2. Prefill, 2048 input tokens (time to first token, s)

| Engine | Sockets | Ranks | Quadrant | SNC4 |
| --- | --- | --- | --- | --- |
| vLLM | 1 | socket (Quadrant), domain (SNC4) | 0.593 [0.588–0.595] | 0.618 [0.617–0.618] |
| vLLM | 2 | socket | 0.337 [0.337–0.338] | 0.362 [0.361–0.363] |
| vLLM | 2 | domain | not run | 0.694 [0.690–0.694] |
| llama.cpp | 1 | none | 4.543 [4.539–4.564] | 4.740 (n = 1) |
| llama.cpp | 2 | none | 4.063 [3.943–4.066] | 4.904 (n = 1) |

With eight domain ranks a 2048-token prompt takes about twice as long as with two socket ranks on the same node. The cause was
not investigated. From these medians, domain ranks still win end to end at 2048 input tokens once the output is longer than
about 45 tokens: they lose 0.33 s once and save 7.6 ms per output token.

## 3. Models that need more memory

Llama 3.1 70B Q8, HBM and DDR interleaved, one socket, 128 input and 128 output tokens, n = 1:

| Engine | Quadrant (tok/s) | SNC4 (tok/s) | Change |
| --- | --- | --- | --- |
| llama.cpp | 4.46 | 3.48 | −22 % |
| vLLM (domain ranks on SNC4) | 5.12 | 6.14 | +20 % |

Llama 3.1 8B FP32 on vLLM with eight domain ranks (`snc4-hbm-2s-dom-r1d`) fits in HBM and decodes at 27.2 tok/s (n = 1).

## 4. Checks

- Memory went where the placement asked: pages split evenly over the HBM nodes on `hbm-*`, and over both tiers on `mixed-*`.
- Greedy output: llama.cpp gives the same tokens in every placement. vLLM gives three variants of the 8B Q8 output, which follow
  the rank count (2 ranks differ from token 126, 4 ranks from token 58, 8 ranks equal 1 rank). On 70B, 1 and 4 ranks
  differ from token 17. The likely reason is the order of floating-point sums across ranks; it was not checked.

## 5. Settings to use

| Engine | Quadrant | SNC4 |
| --- | --- | --- |
| vLLM, one socket | `hbm-1s-r1d` | `snc4-hbm-1s-dom-r1d` |
| vLLM, two sockets | `hbm-2s-r1d` | `snc4-hbm-2s-dom-r1d`; `snc4-hbm-2s-sock-r1d` when only prefill counts |
| llama.cpp | `hbm-1s` | `snc4-hbm-1s-sock` |
| Model larger than HBM | `mixed-*` | `snc4-mixed-*` (`-dom-r1d` for vLLM, `-sock` for llama.cpp) |
