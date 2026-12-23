# What I measured

I compared two exports of the same `flare-balanced50` checkpoint on two DGX Sparks on 23 December 2026. Both used the same reader, two GB10s per request, a 65,536-token KV pool, one active request and a fixed depth of three native drafts. I changed the recipe and kernels. The original prompt chunk was 256 tokens. The final chunk was 16,384.

[Benchmark summary](benchmark.json) · [Calculation](../tools/results.py) · [GPU test list](gpu-tests.txt)

## Streaming results

| Workload | Prompts per trial | First token, original → tuned | Pooled decode, original → tuned | Best full trial, original → tuned |
| --- | ---: | ---: | ---: | ---: |
| Short, 26 to 131 tokens | 48 | 398.255 → 183.522 ms | 29.37 → 39.34 tok/s | 29.56 → 40.23 tok/s |
| 8,192 tokens | 12 | 17.594 → 3.100 s | 28.50 → 38.32 tok/s | 28.91 → 38.47 tok/s |
| 64,998 tokens | 1 | 119.78 → 23.04 s | 32.30 → 40.78 tok/s | 32.54 → 40.82 tok/s |

Each build ran each workload three times on a loaded reader. A cold prompt had zero reused tokens. The same prompts appeared in all trials. Best trial rates round down to two decimals.

I took the median first-token time for each prompt across the three trials, then the median across prompts. A reasoning token counts. I divided the sum of generated tokens after each first token by the total time from first to last token. Loading the model and processing the prompt are outside the decode rate. Both devices work on the same output tokens.

* **Short.** I used 12 prompts each for agents, software, structured output and prose. I set reasoning effort to high for 36 and low for 12. Each request used seed `1220 + row` with zero-based rows and `ignore_eos` enabled. Every request produced 64 tokens, giving 63 decode intervals. The tuned build improved both first-token time and decode rate for all 48 prompt medians. Decode speedup was 1.34× with a paired 95% interval of 1.31× to 1.37×.
* **8K.** I used four prompts each from MultiFieldQA English, 2WikiMQA and GovReport. I trimmed context to 8,192 rendered tokens per request. I used high reasoning effort, seed `7810 + row`, temperature 1, `top_p` 1, `min_p` 0.005 and a 2,048-token output limit. First-token speedup was 5.68× with a paired 95% interval of 5.64× to 5.73×. The original stopped naturally on 30 of 36 requests. The tuned build stopped naturally on 29. The others hit the output limit. Output length affects total time.
* **Long retrieval.** Each of the six trials recovered all nine facts. Median time to visible answer text fell from 124.34 to 26.20 seconds. This is one repeated prompt.

The short and 8K intervals use 20,000 paired prompt resamples within domain or task with seed `20261222`. Each prompt keeps all its repetitions. The intervals describe the recorded runs and exclude machine drift. The JSON stores point estimate, lower bound and upper bound in that order. `elapsed_factor` compares the sum of first-token and decode times across requests.

## Quality

On English MultiFieldQA from [LongBench](https://huggingface.co/datasets/THUDM/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672), I kept the 146 requests whose source documents fell outside the original 12-prompt set. They cover 108 documents and 145 distinct inputs. Both builds processed all 995,366 prompt tokens without truncation.

| Metric | Original | Tuned |
| --- | ---: | ---: |
| [English QA F1](https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py) | 51.28 | 50.88 |
| Normalized exact answers | 28/146 | 26/146 |
| Natural stops | 146/146 | 146/146 |
| Empty responses | 0 | 0 |
| Total recorded request time | 49.51 min | 16.34 min |

The paired change in F1 was −0.40 points. The 95% interval was −2.37 to +1.33 points from 10,000 bootstrap draws over documents. That leaves room for a quality loss. One English task cannot establish general accuracy.

I checked the five highest target scores at 261 positions under matched teacher forcing. Both builds matched exactly at 92 cold, 92 incremental and 77 shared incremental positions. Against the top token from previous generation, each agreed at 256 of 261 positions. These checks cover sampled scores. I did not compare full logits.

## What limits decode

The tuned short trials produced 9,072 decode intervals in 3,360 rounds, or 2.700 per round. Each round took 68.64 ms on average. A separate read-only replay modeled 13.36 and 13.35 GB of weight traffic on the two ranks. The slower rank took 56.52 ms.

Holding traffic and yield fixed, `2.700 / 0.056515` gives 47.77 tok/s. The observed rate was **82.3% of that synthetic reference**. The calculation uses the slower rank because each round needs both. It omits arithmetic, attention, routing, synchronization and communication. Real cache behavior and draft acceptance can change traffic and yield. I had no hardware DRAM counters. The 17.7% gap cannot tell us how much bandwidth remains or how much faster the model can run.

A different estimate assumes each GB10 can sustain [NVIDIA’s specified 273 GB/s](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) for the entire round. At 2.700 tokens and 13,358,599,424 modeled bytes on the busier rank, that gives 55.18 tok/s. The observed rate reached **71.3% of this estimate**. A separate contiguous 1 GiB read test reached 246.0 and 254.8 GB/s on the two devices. The two estimates use different access patterns. Neither establishes a hard limit.

The final kernel change skips zero activation pairs in expert contraction and preserves the reduction order. In isolation, contraction time fell 3.01% and 3.79% at four rows on the two ranks. At 64 rows the reductions were 24.20% and 24.17%. Each rank matched 3,359,938,560 output values byte for byte over 22 layers, 12 widths and 61 inputs. The streaming table measures the full set of changes.

## Recheck the numbers

```sh
python3.12 tools/results.py
```

The script checks the per-prompt totals against the three trials, rebuilds the timing table and the paired speedup intervals, and recalculates both bandwidth estimates. The QA interval comes from the original document-level evaluation. The [summary](benchmark.json) includes the original input digests, core manifest hashes and test counts. I kept evaluation prompts, answers, host logs and signing material out of this repository. The public [benchmark command](../HANDOVER.md#run-a-local-check) uses four built-in prompts. Its results are a fresh local comparison on a different workload.
