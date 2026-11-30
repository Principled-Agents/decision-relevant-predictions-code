# Decision-Relevant Predictions

Code for the experiments of the paper "Decision-Relevant Predictions: Attention Management with
Joint Scoring Rules" by Rubi Hudson, Baram Sosis, and Artem Petrov.

## Experiments

Each experiment lives in its own top-level directory and is self-contained: its own README with
setup and run instructions, its own dependencies, and its own outputs.

| Directory | Experiment |
|---|---|
| [`mnist/`](mnist/README.md) | An agent reveals pixels of MNIST digits to a frozen judge |
| [`coding-prompting/`](coding-prompting/README.md) | A prompted LLM agent proposes tests for two buggy programs to an LLM judge |
| [`coding-training/`](coding-training/README.md) | LLM agents are trained to propose tests for two programs to an LLM judge |

## License

MIT; see [`LICENSE`](LICENSE).
