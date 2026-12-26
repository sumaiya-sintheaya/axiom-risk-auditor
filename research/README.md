# AXIOM research catalog

| Note | Question | Evidence | Review scope |
|---|---|---|---|
| [01 · VaR exception clustering](01-var-clustering/) | Can unconditional coverage miss clustered losses? | [Python](01-var-clustering/experiment.py), [results](01-var-clustering/results.csv), [timing](01-var-clustering/timing.png), [tests](01-var-clustering/tests.png) | Supplied results reproduced byte-for-byte |
| [02 · Matched-volatility tail assumptions](02-tail-assumptions/) | Do heavier tails always imply higher VaR at the same volatility? | [Python](02-tail-assumptions/experiment.py), [results](02-tail-assumptions/results.csv), [figure](02-tail-assumptions/tails.png), [notebook](02-tail-assumptions/tail_assumptions.ipynb) | Analytical experiment executed; notebook code checked outside Jupyter |

Numerical results are restricted to the public synthetic/analytical designs. Historical benchmark findings are reported in prior release notes but require non-distributed source data and forecast records; no independent replication claim is made.

## Research process

```mermaid
flowchart LR
    A["Question"] --> B["Controlled assumptions and design"]
    B --> C["Executable experiment"]
    C --> D["Expected-result assertions"]
    D --> E["Tables and figures"]
    E --> F["Interpretation and limitations"]
    F --> G["Independent replication"]
```

[Note 01 design and exact checks](01-var-clustering/README.md) · [Note 02 design and analytical checks](02-tail-assumptions/README.md).
