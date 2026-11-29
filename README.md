Virtual Qubit: stage 1 feasibility harness

Measures temperature-zero logprob fluctuations through OpenRouter. Python 3.9+, standard library only.

Setup

    export OPENROUTER_API_KEY=sk-or-...

1. Find candidate models and providers

    python vq.py models
    python vq.py models --endpoints meta-llama/llama-3.1-8b-instruct

The "missing" column shows parameters a provider doesn't support. Pin one provider per run with --provider SLUG; fallbacks are always disabled, so every call in a run goes to the same provider.

2. Probe compatibility, precision and bias behaviour

    python vq.py probe --model MODEL --provider SLUG --id-a ID_OF_1 --id-b ID_OF_0

--id-a and --id-b are token IDs in that model's tokenizer. The probe confirms them by banning each with bias -100. Without IDs it runs only the baseline precision checks. Step 3 reports whether the logprobs returned are calculated before or after bias. Step 4 checks whether the output follows diff + bias for fractional bias values.

3. Collect

    python vq.py collect --model MODEL --provider SLUG --n 1000 --concurrency 1 --run seq1
    python vq.py collect --model MODEL --provider SLUG --n 1000 --concurrency 10 --run conc10 --id-a 16 --bias-a -0.875

Each call is stored in vq.sqlite with timestamp, latency, the provider and model actually served, system_fingerprint, the exact logprob text and the signed difference lp(A) - lp(B).

4. Analyse

    python vq.py analyse --run seq1 --export seq1.bin

Reports distinct signed-difference values and how often each occurs, the smallest gap between them compared with float32 resolution, output balance, an MCV min-entropy bound, lag-1 autocorrelation, a runs test, clusters by provider and by concurrency, and the correlation between latency and difference. The exported file (one byte per sample) is formatted for the NIST SP 800-90B tool: ea_non_iid -v seq1.bin 1

Tests

    python -m unittest discover -s tests

The tests run against a local mock that simulates discrete reduction-path clusters. They check the code paths, not the real API.
