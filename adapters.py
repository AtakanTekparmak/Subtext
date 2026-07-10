# adapters.py — generic LoRA adapter manager for Subtext.
#
# Opt-in: peft is imported lazily inside load_adapter (only when an adapter is
# actually requested). With no adapters configured, this module touches nothing.
#
# Safe over the jlens wrapper: transformers' native load_adapter() injects LoRA
# into the inner projection Linears of each decoder block; it does NOT replace
# the block modules (which model.layers exposes and the lens/intervention hooks
# read) nor wrap hf_model, so hf_model(...) and all forward hooks are unchanged.

from contextlib import contextmanager


class AdapterManager:
    def __init__(self, specs: dict | None, model):
        # specs: {name: "repo"|"/local/path" | {"repo":..,"subfolder"?:..,"revision"?:..}}
        # model: the HF AutoModelForCausalLM (hf_model), NOT the jlens wrapper.
        self._specs = dict(specs or {})
        self._model = model
        self._loaded: set[str] = set()

    def names(self) -> list[str]:
        return list(self._specs)                 # [] when none configured

    def _ensure(self, name: str):
        if name in self._loaded:
            return
        s = self._specs[name]
        if isinstance(s, str):
            s = {"repo": s}
        kw = {"adapter_name": name}
        if s.get("subfolder"):
            kw["subfolder"] = s["subfolder"]
        if s.get("revision"):
            kw["revision"] = s["revision"]
        # load_adapter imports peft internally; raises a clear error if peft
        # is missing or the source is invalid.
        self._model.load_adapter(s["repo"], **kw)
        self._loaded.add(name)

    @contextmanager
    def use(self, name: str | None):
        """Apply `name` for the duration; base model when name is falsy.
        Every request is wrapped in this so adapter state is deterministic."""
        if not name:
            # base: only toggle if some adapter has ever been loaded
            if self._loaded:
                self._model.disable_adapters()
            yield
            return
        if name not in self._specs:
            raise KeyError(f"unknown adapter {name!r}")
        self._ensure(name)
        self._model.set_adapter(name)
        self._model.enable_adapters()
        try:
            yield
        finally:
            self._model.disable_adapters()       # base is the resting state
