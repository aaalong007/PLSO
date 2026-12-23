# LLM prompt and protocol

The exact message builder is in [Study.messages](selection_v14.py), extended by [policy.Study.messages](policy.py). It creates one system message and a JSON string as the user message on each request. The following rendering preserves fixed instructions and labels dynamic fields with angle brackets. Run the offline demo to inspect complete machine-readable examples in `example_coarse.json` and `example_fine.json`.

## System

> You guide a coarse-to-fine sample-subset search using actual measured feedback. Return strict JSON only. selected_count is the rounded mean across internal training folds.

## User message template

```json
{
  "task": "Choose sample-selection operations from this exact menu. Predictors are fixed and all three share a subset.",
  "phase": "<coarse or fine>",
  "required_count": "<batch size, at most four>",
  "coarse_elite_ids": "<array of shortlisted parents>",
  "objective": "Maximize the minimum of all three models R2 gains, relative RMSE gains and relative MAE gains on identical fixed validation rows; then mean gains and stability.",
  "parents_and_feedback": "<scored parent records and operation histories>",
  "single_sample_measured_effects": "<array of probe results in fine search>",
  "menu": "<array of admissible operations and IDs>",
  "response_format": "<choices object with illustrative IDs>",
  "constraints": [
    "Return 1..required_count distinct menu IDs only. The example is a schema, not a recommended answer.",
    "Fine phase must extend genuine scored LLM candidates; never restart from a warm start in this phase.",
    "The final output must contain fewer than <development_size> samples. All-sample training is a reference only.",
    "Model parameters, features and prediction backends cannot be changed.",
    "Choose complementary operations to repair the weakest model/metric, not only XGBoost.",
    "Single-sample measured effects are conditional observations, not additive causal or Shapley values.",
    "High error or spectral atypicality alone does not prove an incorrect measurement."
  ],
  "format_error": "<null or validation feedback>"
}
```

## Response and execution

An example response for a menu containing IDs 0 and 2 is `{"choices":[0,2]}`. The model ranks allowed menu entries. The local code applies the operations separately in each training fold. It checks menu IDs and cardinality, removes duplicates while preserving order and allows up to two repair requests. Invalid responses cannot introduce arbitrary code or new operations. There is no fallback to the entire training pool.

During coarse search, alternatives start from reference or warm-start subsets or from scored candidates. Local single-sample probes measure how a change affects validation scores. Fine search extends scored candidates. The ranking compares the worst of nine mean gains first (three models × three metrics), then R², relative error gains and stability. The final policy is chosen on the confirmation folds. See `assess` and `frontier` in [selection_v14.py](selection_v14.py).

## Live requests

- The study settings in [clients.py](clients.py) use GLM-5.3-flash, temperature 0.7, max_tokens 32768, reasoning_effort low and non-streamed chat completions.
- Set `LLM_ENDPOINT` to the full trusted HTTPS chat-completions URL and `LLM_API_KEY` using a private process environment or a secret manager. These names are read only in live mode. Do not paste tokens into repository files, links, notebooks or screenshots.
- Enable `--live` only with permission to send aggregate metrics, fold summaries, group statistics, candidate counts and menu history to the selected service. Local checkpoints include more detail than the messages. Never publish them.
- The offline demo uses a deterministic menu stub. Its messages and results are synthetic and cannot be used to assess the performance of the language model.
