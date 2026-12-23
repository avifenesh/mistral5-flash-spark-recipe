# Mistral 5 Flash on two DGX Sparks

I cut time to first token on 8,192-token prompts from 17.59 to **3.10 seconds** on two GB10s. On 48 short prompts, single-stream decode went from 29.37 to **39.34 tokens/s** pooled across three trials. I measured **up to 40.23 tokens/s** on a complete short trial.

I used the same [NemoChonk Flash 422B-A24B Preview checkpoint](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-MXFP4-Flare-TP2/tree/2c001c46bae38eeb1a149ea6d376b091906c1be8) and Hyperflare reader for both builds. Each request ran on both Sparks. This recipe covers text at concurrency one with a 65,536-token KV pool.

[Handover and commands](HANDOVER.md) · [Exact quant](quant/README.md) · [Results and limits](measurements/README.md)

## Start here

**To inspect the result**, run these checks with Python 3.12 from the repository root. They need no GPU, checkpoint or network.

```sh
python3.12 tools/results.py
python3.12 tools/checkpoint.py manifest
python3.12 -m unittest discover -s tests
```

**To run it**, follow the [two-host handover](HANDOVER.md). The Hugging Face download is the exact 219.21 GB `flare-balanced50` preparation checkpoint. Export a signed runtime core locally. Stock Transformers cannot load the compact banks.

**To inspect the changes**, start with [the TP2 loader](patches/01-balanced50.patch) and [the Spark patch](patches/02-spark.patch). The [source builder](tools/sources.py) downloads the three pinned upstream revisions, applies both patches and verifies the reconstructed files against the [measured hashes](sources.json).

## What changed

* I increased the prompt chunk from 256 to 16,384 tokens. To fit it, I reduced communication scratch space, sharded residual work and captured only the graph widths needed for three MTP drafts.
* The routed experts stay on the MXFP4 grid. The exporter packs GDP projections as MXFP8 with 16-bit activations. The draft screen uses 256 coordinates ranked by their contribution to differences between logits.
* The last kernel change skips zero activation pairs in expert contraction. In the isolated replay, all 3,359,938,560 compared values on each rank matched byte for byte.

## What I could verify

| Cold prompt | First token, original → tuned | Decode, original → tuned |
| --- | ---: | ---: |
| 26 to 131 tokens | 398.255 → 183.522 ms | 29.37 → 39.34 tok/s |
| 8,192 tokens | 17.59 → 3.10 s | 28.50 → 38.32 tok/s |
| 64,998 tokens | 119.78 → 23.04 s | 32.30 → 40.78 tok/s |

The reader was already loaded. Time to first token is the median of the per-prompt medians across three trials. Decode counts intervals after the first token. The long case repeats one nine-fact prompt. Both builds found all nine facts in every trial.

On 146 English MultiFieldQA requests, F1 moved from 51.28 to 50.88. The paired 95% interval for the change was −2.37 to +1.33 points. The tuned build matched the original top five target scores at all 261 sampled positions. These checks leave broader quality and other modalities open.

At the observed draft yield, short decode reached 82.3% of a read-only replay estimate and 71.3% of an estimate using peak memory bandwidth. [Both calculations](measurements/README.md#what-limits-decode) assume fixed weight traffic. I could not establish a physical ceiling.

## License

The recipe uses [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for the upstream code. The model weights have a [separate Mistral license](licenses/Mistral-LICENSE.md).
