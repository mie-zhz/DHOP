"""DHOP — Dual-Harness Observable Prompt Optimization.

A dual-harness framework for optimizing generative NER prompts. The inner
inference harness evaluates candidate prompts on the optimization set and
materializes diagnostic artifacts; the outer optimization harness (an LLM
agent) retrieves that evidence and proposes improved candidates through a
Propose–Evaluate–Learn loop. The two harnesses communicate only through the
shared evidence store.
"""

__version__ = "1.0.0"
