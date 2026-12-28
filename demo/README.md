# Synthetic dashboard demo

This directory renders a report and an HTML dashboard from **made-up** LIBERO-style traces. The model names, success
rates, failure clusters, and "promoted" tasks are all written by `generate_libero_traces.py`; none of them are
measurements. Use it to see what the reports look like.

To watch the loop itself run (real rollouts, mining, mutation, and gates, on a toy task), use `sepa-eval demo` instead.

## Run it

From the repository root, after `pip install -e .`:

```bash
./demo/run_customer_demo.sh               # interactive, pauses between stages
./demo/run_customer_demo.sh --no-pause    # fully automatic
./demo/run_customer_demo.sh --regenerate  # rebuild the traces first
```

It writes `demo/output/report.md` and `demo/output/report.html`.

Individual steps:

```bash
MEM=demo/demo_eval_memory

sepa-eval --memory-dir $MEM status
sepa-eval --memory-dir $MEM report --output demo/output/report.md
sepa-eval --memory-dir $MEM diff QwenOFT-v2.1 NeuroVLA-v1.2
sepa-eval --memory-dir $MEM review list
python demo/render_report_html.py --input demo/output/report.md --output demo/output/report.html
```

To write a fresh set of traces somewhere else:

```bash
python demo/generate_libero_traces.py --output-dir /tmp/sepa_demo --seed 123
```

One run writes 100 traces: 60 `libero_spatial` and 40 `libero_goal`, over 20 tasks and two invented models.
