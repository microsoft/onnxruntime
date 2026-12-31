# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""
Implements ONNX's backend API.
"""

import numpy as np
from onnx.backend.base import BackendRep

from onnxruntime import RunOptions

# Allowlist of RunOptions attributes that are safe to set via the backend API.
# 'terminate' excluded: setting it True would deny the current inference call.
# 'training_mode' excluded: silently switches inference behavior in training builds.
_ALLOWED_RUN_OPTIONS = frozenset(
    {
        "log_severity_level",
        "log_verbosity_level",
        "logid",
        "only_execute_path_to_fetches",
    }
)

# Allowlist of RunOptions config entry keys safe to set via the backend API.
# Dangerous keys intentionally excluded:
#   qnn.lora_config — reads a LoRA configuration file from disk
_ALLOWED_RUN_CONFIG_KEYS = frozenset(
    {
        "disable_synchronize_execution_providers",
        "gpu_graph_id",
        "memory.enable_memory_arena_shrinkage",
        "qnn.htp_perf_mode",
        "qnn.htp_perf_mode_post_run",
        "qnn.rpc_control_latency",
    }
)


def _config_value_string(value):
    return str(int(value)) if isinstance(value, bool) else str(value)


def _validate_run_config(run_config):
    if not isinstance(run_config, dict):
        raise TypeError(f"run_config must be a dict mapping config keys to values, got {type(run_config).__name__}.")
    validated = {}
    for k, v in run_config.items():
        if not isinstance(k, str):
            raise TypeError(f"run_config key must be a str, got {type(k).__name__}.")
        if k not in _ALLOWED_RUN_CONFIG_KEYS:
            raise ValueError(
                f"Run config entry '{k}' is not permitted via the backend API. "
                f"Allowed keys: {', '.join(sorted(_ALLOWED_RUN_CONFIG_KEYS))}"
            )
        if not isinstance(v, (str, int, float)):
            raise TypeError(f"run_config value for '{k}' must be a str, int, float, or bool, got {type(v).__name__}.")
        validated[k] = _config_value_string(v)
    return validated


def _normalize_numpy_scalar(value):
    return np.asarray(value) if isinstance(value, np.generic) else value


class OnnxRuntimeBackendRep(BackendRep):
    """
    Wraps an :class:`onnxruntime.InferenceSession` to implement ONNX's
    :class:`onnx.backend.base.BackendRep` interface for running predictions.
    """

    def __init__(self, session):
        """
        :param session: :class:`onnxruntime.InferenceSession`
        """
        self._session = session

    def run(self, inputs, run_config=None, **kwargs):  # type: (Any, Optional[dict[str, Any]], **Any) -> Tuple[Any, ...]
        """
        Computes the prediction.
        See :meth:`onnxruntime.InferenceSession.run`.

        :param inputs: a list of input arrays (one per model input) or a single
            array when the model has exactly one input
        :param run_config: optional dict of allowlisted ``RunOptions`` config entries
        :param kwargs: only a safe subset of :class:`onnxruntime.RunOptions` attributes are
            accepted; see ``_ALLOWED_RUN_OPTIONS`` for the list
        :return: list of output arrays
        """

        validated_run_config = _validate_run_config(run_config) if run_config is not None else None

        options = RunOptions()
        if validated_run_config is not None:
            for k, v in validated_run_config.items():
                options.add_run_config_entry(k, v)
        for k, v in kwargs.items():
            if k in _ALLOWED_RUN_OPTIONS:
                setattr(options, k, v)
            elif hasattr(options, k):
                raise RuntimeError(
                    f"RunOptions attribute '{k}' is not permitted via the backend API. "
                    f"Allowed attributes: {', '.join(sorted(_ALLOWED_RUN_OPTIONS))}"
                )
            # else: silently ignore unknown keys

        if isinstance(inputs, list):
            inps = {}
            for i, inp in enumerate(self._session.get_inputs()):
                inps[inp.name] = _normalize_numpy_scalar(inputs[i])
            outs = self._session.run(None, inps, options)
            if isinstance(outs, list):
                return outs
            else:
                output_names = [o.name for o in self._session.get_outputs()]
                return [outs[name] for name in output_names]
        else:
            inp = self._session.get_inputs()
            if len(inp) != 1:
                raise RuntimeError(f"Model expect {len(inp)} inputs")
            inps = {inp[0].name: _normalize_numpy_scalar(inputs)}
            return self._session.run(None, inps, options)
