"""
Connection to AI2's vla-evaluation-harness (``vla-eval``, Apache 2.0, https://github.com/allenai/vla-evaluation-harness).

The harness runs the simulator and talks to the model; SEPA-Eval decides what to run and what the outcome means.

* ``config``    — writes an eval config the harness understands, for a LIBERO suite or for SEPA-Eval scenes
* ``benchmark`` — the benchmark class that config names; the harness imports it, usually inside its container
* ``runner``    — starts ``vla-eval`` and turns that into an ``eval_fn`` for the promotion gates
* ``results``   — reads the harness's result files back as traces and success rates

Only ``benchmark`` imports ``vla_eval``.  Everything else goes through its command line and its files, so the two can
live in different Python environments.  Written against version 0.11.0.
"""
