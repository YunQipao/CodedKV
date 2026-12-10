| Model | Control | Max selected-KV L2 vs singleton | Max selected-KV L2 vs full prefill | Greedy equal to singleton |
|---|---|---:|---:|---:|
| Mistral-7B-Instruct-v0.3-c170c708c41d | none | 0.019640 | 0.018826 | 3/4 |
| Mistral-7B-Instruct-v0.3-c170c708c41d | first8 | 0.011122 | 0.019539 | 4/4 |
| Mistral-7B-Instruct-v0.3-c170c708c41d | last8 | 0.019640 | 0.018826 | 3/4 |
| Mistral-7B-Instruct-v0.3-c170c708c41d | random8 | 0.019030 | 0.019579 | 2/4 |
| Qwen3-1.7B | none | 0.406772 | 0.415313 | 4/4 |
| Qwen3-1.7B | first8 | 0.013785 | 0.018204 | 3/4 |
| Qwen3-1.7B | last8 | 0.406772 | 0.415313 | 3/4 |
| Qwen3-1.7B | random8 | 0.302642 | 0.311158 | 4/4 |
| Qwen3-14B | none | 0.015994 | 0.025009 | 4/4 |
| Qwen3-14B | first8 | 0.024842 | 0.042125 | 4/4 |
| Qwen3-14B | last8 | 0.015994 | 0.025009 | 4/4 |
| Qwen3-14B | random8 | 0.016259 | 0.018123 | 4/4 |
