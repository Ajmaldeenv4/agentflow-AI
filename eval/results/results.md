# AgentFlow evaluation results

Questions: 3 · claims judged by ollama:mistral:7b-instruct (no GEMINI_API_KEY).

| Metric | Without validation | With validation loop |
|---|---|---|
| Unsupported-claim rate | 17% (1/6) | 0% (0/7) |
| Avg corrections per run | – | 0.0 |
| Avg LLM calls per run | 3.0 | 4.0 |
| Avg run time (s) | 21 | 21 |

| Metric (avg per run) | First run | Repeat question | Similar question |
|---|---|---|---|
| LLM calls | 5.3 | 0.0 | 1.3 |
| Tokens | 11275 | 0 | 2652 |
| Memory hits | 0.0 | 5.3 | 4.0 |
| Run time (s) | 53 | 1 | 14 |

| Engine / mode | Succeeded | Unsupported-claim rate | Avg LLM calls | Avg run time (s) |
|---|---|---|---|---|
| crewai / sequential | 3/3 | 0% (0/7) | 4.0 | 21 |
| crewai / hierarchical | 1/3 | 0% (0/1) | 7.0 | 126 |
| autogen / sequential | 3/3 | 0% (0/5) | 4.0 | 16 |

Failed runs:

- q01 engine-crewai-hierarchical: LLMError: Ollama returned 500: model runner has unexpectedly stopped, this may be due to resource limitations or an internal error, check ollama server logs for details
- q03 engine-crewai-hierarchical: DraftParseError: Draft is not valid JSON for the Draft schema, even after one OutputFixingParser attempt: Failed to parse Draft from completion {"$defs": {"Claim": {"properties": {"text": {"minLength": 1, "title": "Text", "type": "string"}, "evidence_ids": {"items": {"type": "string"}, "title": "Evidence Ids", "type": "array"}}, "required": ["text"], "title": "Claim", "type": "object"}}, "properties": {"claims": {"items": {"$ref": "#/$defs/Claim"}, "title": "Claims", "type": "array"}, "recommendation": {"default": "", "title": "Recommendation", "type": "string"}}, "required": ["claims"]}. Got: 1 validation error for Draft
claims
  Field required [type=missing, input_value={'$defs': {'Claim': {'pro... 'required': ['claims']}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.12/v/missing
For troubleshooting, visit: https://docs.langchain.com/oss/python/langchain/errors/OUTPUT_PARSING_FAILURE
