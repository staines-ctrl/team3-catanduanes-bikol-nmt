# Model adapter — publication pending

The fine-tuned adapter must be published separately as a **GitHub Release asset** (or Hugging Face model repository) once its identity is confirmed.

Expected local directory for serving:

```text
models/best_adapter/
    adapter_config.json
    adapter_model.safetensors
    tokenizer_config.json (if supplied)
    added_tokens.json (if supplied)
```

Final metrics archive reports a selected continuation epoch 3 adapter at `02_direct_continuation/best_adapter` of run `RUN_20261201-055526-696520`. An uploaded adapter ZIP is available, but the ZIP by itself has no run ID or checkpoint hash proving it is that run. Verify its origin against Google Drive before publishing. Do not confuse the pretrained base (downloaded as `google/byt5-small`) with the adapter.
