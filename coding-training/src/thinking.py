"""The thinking tags of the models' chat templates.

Every model reasons between `<think>` and `</think>`, and its chat template
ends the generation prompt with `<think>`, so completions carry only the
closing tag (policy.ChatTokenizer.thinking_open). The training and evaluation
code samples reasoning up to the closing tag and, when the budget runs out
first, appends a cutoff text ending in that tag (policy.PolicyBackend.generate,
config.THINKING_CUTOFF).
"""

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
