"""Pytest config for omnibrain.

Tests are split so the foundation (sub-goal predicate, terminator, safety
clamps, env loading) runs without ML deps (torch/transformers/PEFT). Tests
for VLM/LoRA/training are gated on those deps being installed.

Run: pytest tests/ -v
"""
