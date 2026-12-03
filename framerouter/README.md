# FrameRouter

This directory contains the implementation of FrameRouter, a training-free fixed-mean frame-budget router for long-video multiple-choice QA. For each test instance, it first parses the current question and options, assigns one frame budget, and then runs exactly one selected full-video uniform policy.

## Code Structure

- `run_framerouter.py`: minimal CLI entry point.
- `framerouter/config.py`: frame-budget and runtime configuration.
- `framerouter/router_prompt.py`: frozen question-only routing prompt.
- `framerouter/router.py`: parser call, JSON extraction, parser TSV normalization.
- `framerouter/allocation.py`: deterministic fixed-mean budget allocation.
- `framerouter/policy.py`: selected 48/64/96-frame Video-MME-v2 inference.
- `framerouter/scoring.py`: Video-MME-v2 scoring wrapper.
- `framerouter/pipeline.py`: end-to-end orchestration.
- `framerouter/cli.py`: command-line arguments.
- `run_videommev2.sh`: example command for the main Video-MME-v2 setting.

The module boundaries mirror the paper:

```text
current question/options
  -> framerouter.router       # question-side evidence-demand scores
  -> framerouter.allocation   # fixed-mean budget assignment
  -> framerouter.policy       # run only the selected full-video policy
  -> framerouter.scoring      # Video-MME-v2 metrics
```

## Environment

The experiments in the paper were run with:

- GPU: 8 x NVIDIA H200
- Inference server: vLLM with the OpenAI-compatible chat-completions API
- Client runtime: Python 3.10 or newer
- Input data: Video-MME-v2 parquet metadata, extracted video files, and subtitle JSONL files
- Frame transport: either base64-encoded JPEG frames or local media paths supported by the vLLM server

The server must accept OpenAI-compatible multimodal chat completions, the configured number of images, and the chat-template options used by the selected model.

## Run

Follow the [Quick Start](../README.md#quick-start) to install the client dependencies, prepare Video-MME-v2, and connect a vLLM server. Then run the wrapper from the repository root:

```bash
bash framerouter/run_videommev2.sh
```

## Outputs

The script writes:

- `parser.tsv`: question-only parser scores.
- `routes.tsv`: route assignment and allocated frame count.
- `predictions.tsv`: selected-policy predictions and raw responses.
- `predictions_scored.tsv`: scored question-level output.
- `predictions_rating.json`: aggregate Video-MME-v2 metrics.
