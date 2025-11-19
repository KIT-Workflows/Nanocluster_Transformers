"""Explainable AI orchestration utilities.

This package provides a post-finetune explainability flow that chains together:
- Conformal artifacts consumption and decision triage
- Residual analysis and subgroup diagnostics
- Drift/OOD analysis (population-level) and targeted OOD for escalations
- Targeted SHAP explanations for selected samples
- Embedding extraction and nearest-neighbor retrieval

Modules are designed to be callable from a single orchestration script.
"""


