# The 50/50 checkpoint

I exported the model from [this exact checkpoint](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-MXFP4-Flare-TP2/tree/2c001c46bae38eeb1a149ea6d376b091906c1be8). It contains 80 files, 219,210,480,552 bytes. The [Myron source pack](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-MXFP4/tree/2de9704f6d66491ec06ce11361c729661f55cfb1) uses a different layout. All 36 routed tensor files and `dense.safetensors` differ from that pack.

[Immutable revisions](origin.json) · [SHA-256 and byte counts](checkpoint.json) · [Checksums](SHA256SUMS)

## Download or verify

Run these commands from the recipe root on the coordinator. The download checks existing files, fetches missing ones from the pinned revision and checks each new file. It stops on a mismatch. A retry reuses files that passed verification.

```sh
WORK="$HOME/flash-tp2"
uv run --no-project --python 3.12 --with huggingface-hub==2.5.0 \
    python tools/checkpoint.py fetch "$WORK/flare-balanced50"
```

For an existing copy, this command reads every byte and checks the index, expert layout and declared sizes. It works offline.

```sh
python3.12 tools/checkpoint.py verify "$WORK/flare-balanced50"
```

To check the public revision without downloading 219 GB, use the Hub's object digests and direct reads of the smaller Git files.

```sh
uv run --no-project --python 3.12 --with huggingface-hub==2.5.0 \
    python tools/checkpoint.py hub
```

## Layout

| File group | Count | Role |
| --- | ---: | --- |
| `experts-*.safetensors` | 36 | MXFP4 expert banks. Each holds two variable-width partitions. |
| `experts-*.json` | 36 | Per-rank widths and payload sizes, source manifest, partition percentage and bank digest. |
| `dense.safetensors` | 1 | Dense weights prepared for Flare. GDP quantization happens at runtime-core export. |
| `mtp.safetensors` | 1 | Native multi-token prediction weights. |
| `vision.safetensors` | 1 | Original vision weights preserved in the input. The text-only export omits them. |
| `tekken.json` | 1 | Original tokenizer. |
| `params.json`, `config.json`, `consolidated.safetensors.index.json` | 3 | TP2 layout, architecture and tensor map. |
| `LICENSE.md` | 1 | Mistral's model license. |

The expert bank numbers are layer IDs. The loader expects the names in the index. Each partition describes 512 experts. The two rank-local widths for each expert add up to its retained width.

The checkpoint audit matched 77,432 source tensor keys and accounted for 18,432 experts. Of 132,120,576 intermediate channels, 110,535,680 remain. Every omitted channel had zero magnitude across the entire down projection. All 180 deliberately altered controls failed the audit as expected. That comparison concerns the stored weights. The [quality measurements](../measurements/README.md#quality) also include export-time changes.

## Recreate the layout from Myron

The simplest way to get byte identity is the pinned download above. To inspect the conversion, use [Myron at the measured revision](https://github.com/avifenesh/myron/tree/4ce6fd87781ae6f39d2ab95a1d4f8734d2a7d3bf) and its [setup instructions](https://github.com/avifenesh/myron/blob/4ce6fd87781ae6f39d2ab95a1d4f8734d2a7d3bf/docs/quant/flash.md). The original model is [Mistral's Flash preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29).

From that Myron checkout, set `PACK` to the pinned Myron pack and `BASE` and `OUT` to fresh destinations on the same volume. This route needs extra space for the source and intermediate files.

```sh
python -m myron.quant.flash_flare "$PACK" "$BASE"
python -m myron.quant.flash_resident "$PACK" "$BASE" "$OUT" --percent 50
```

Set `--percent 50` explicitly. The resident exporter defaults to 55. I left out `--draft` and used the native MTP head. The file `tether8k.json` inside the patched recipe contains a fixed list of token IDs used in screening. It contains no draft weights. Verify the output with `tools/checkpoint.py verify` before comparing a rebuild with these numbers.

Review the [Mistral 5 Ecosystem Open-Weight License](../licenses/Mistral-LICENSE.md) before using or distributing the checkpoint.
