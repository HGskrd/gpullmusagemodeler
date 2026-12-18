# Hosted API audit, December 18, 2026

The audit of revision `da53114` found 45 material issues and three entries with
proxy assumptions among 48 hosted identities. Each entry now records
`terms_reviewed_at` and `terms_sources` alongside the original list price
capture. The review used provider documentation and local calculations.
No provider inference calls or new quality measurements were made.

## Routing and units

The planner combines independent input and output distributions. A pair's share
of useful tokens is its request probability times its useful length, divided by
the mean useful length. For each pair, the planner expands generated tokens by
the inverse of token efficiency, checks capabilities and limits, and ranks
eligible API quotes. It divides the cost per attempt by success probability
once. This is an expected cost under the planner's existing retry, quality and
verbosity assumptions. Media support gates eligibility. Supply converted token
counts separately when pricing media. Tool calls, reseller terms and charges
for long-decode continuation are outside the text-token estimate.

The interactive projection estimates local throughput at the mean request
shape within each set of compatible deployments. The detailed study probes
individual shapes. The interactive projection combines cloud quotes only when
the same endpoint wins and price gates give the same booking choices. The
`cloud_pm` reference covers eligible demand. `cloud_routes` records actual
useful tokens and USD/day by endpoint. A missing route leaves unserved demand
in the lost category. A project's batch scheduling flag concerns local hours.
A quote uses Standard unless `cloud_service_tier` explicitly requests another
supported service.

For example, one million daily useful tokens with Long doc input and output,
difficulty 0.1, a 50% success floor, no local supply and only Command R7B
previously all went to that API. Its 128,000-token context and 4,000-token
output limits leave about 515,547 eligible tokens. The remaining 484,453 can
use other eligible endpoints in the full gateway. The regression tests in
[the hosted pricing suite](../tests/test_hosted_pricing.py) reproduce both cases.

## Quote assumptions

- `pricing_as_of` selects dated terms. Date-only boundaries use midnight UTC.
  The [OpenAI Ultrafast](https://developers.openai.com/api/docs/pricing.md)
  promotion for GPT-6.2 ends at 08:00 UTC on March 1, 2027. GPT-6.1 Sol and
  GPT-6 Astra use the regular sixfold rate. The existing 922,000 prompt bound
  remains a conservative planning limit where only combined context and
  output limits were independently confirmed.
- [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching)
  automatic caching assumes an eligible final message ending at the prompt
  boundary. Supply `cacheable_prefix_tokens` for a known last breakpoint or
  `cache_write_tokens` for an observed write count. Zero suppresses writes.
  `cache_mode` can select implicit, explicit or disabled caching. Prompt
  reuse is treated as a shared prefix per request. A prefix below the minimum
  earns no discount. Tokens pay exactly one of the ordinary, read or write
  rates. Cache eviction, actual message boundaries and refreshes need traces.
- [Gemini 4](https://aistudio.google.com/docs/caching#limitations) recomputes
  2,050 tokens of the previous turn when fewer than 2,050 tokens were added.
  The planner infers the increment from the unshared prompt. Paid automatic
  writes begin January 12, 2027, excluding Batch. Storage is billed separately
  where published. Gemini 3 uses separate input and output limits.
- [Kimi K3](https://platform.kimi.ai/docs/pricing/chat) writes cost $3/M for
  five minutes and $6/M for one hour. [Batch](https://platform.kimi.ai/docs/pricing/batch)
  applies 60% to each component. [Amazon Ergo](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html)
  supports explicit 30-minute checkpoints. Supply their size for system and
  tool prefixes. No implicit write volume is inferred for Ergo or Claude.
- [Alibaba](https://www.alibabacloud.com/help/en/model-studio/context-cache)
  excludes both Qwen4 models from generic cache ratios. The planner retains
  previously captured Max explicit prices and conservatively budgets full
  input for unknown reads. Unknown writes require contracted pricing. Use
  `implicit_cached_in_per_m` for a mode-specific negotiated read rate.
  Qwen4-Max uses 131,072 generated tokens by default and 262,144 including
  reasoning when `thinking=True` or reasoning is required. Qwen4-35B has
  no independently confirmed separate output ceiling.
- [Mistral](https://docs.mistral.ai/models) Large 3 is pinned to
  `mistral-large-2512`. Deprecated rows retain historical prices through
  their last eligible day. Large 2 is kept for historical policies.
  [Small 4](https://docs.mistral.ai/inference/pricing) has no model-specific
  read rate in the price table, so its default quote budgets full input.
  Confirm regional and preview access with the provider. Mistral and
  [Tencent](https://cloud.tencent.com/document/product/1823/130051) limits
  given only in K use 1,000 tokens per K conservatively. Tencent USD amounts
  remain fixed currency estimates.
- Unsupported tiers, named billing regions and mandatory capabilities fail
  closed. Provider redirects require permission for both the requested key
  and its destination. Field-level overrides apply after dated, regional,
  time-band and long-context rate selection. Specific long-context overrides
  take precedence over flat overrides. Service and regional multipliers then
  apply to the selected rates. The default DeepSeek week excludes holidays
  unless a billing date is provided. Availability dates and tariff changes
  invalidate projection caches.
