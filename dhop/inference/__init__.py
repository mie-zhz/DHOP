"""Inference harness: data types, dataset adapter, NER inference, and the
inner inference harness that evaluates candidate prompts."""

from dhop.inference.harness import InnerInferenceHarness, load_config

__all__ = ["InnerInferenceHarness", "load_config"]
