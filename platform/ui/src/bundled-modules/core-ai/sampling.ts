/**
 * What a chat request may say of how its model samples and how long it may answer. Models differ here, and one that is
 * sent a field it does not take refuses the whole request.
 */

/**
 * Whether a model takes a `temperature`. Claude has not from 4.7 on: Anthropic answers 400 to one that is not the
 * default, and its newest models to any. The step has no field for it and sent 0.7, so every step on such a model failed.
 * Named by the models that do take it, so that one released after this is asked as its line is today.
 * https://platform.claude.com/docs/en/about-claude/model-deprecations#api-parameter-deprecations
 */
export function takesTemperature(model: string): boolean {
  if (!/claude/i.test(model)) return true;
  return /claude-(?:instant|[123](?!\d))|claude-(?:opus|sonnet|haiku)-4(?![-.](?:[7-9]|\d\d)(?!\d))/i.test(model);
}

/**
 * Whether a service refused a request for its `temperature`. OpenAI's reasoning models do, and what else does is not
 * known here: the request is then asked once more without it. (A gateway passes the refusal on under a status of its
 * own, so it goes by the words.)
 */
export function refusesTemperature(said: string): boolean {
  return /\btemperature\b/i.test(said);
}

/**
 * What Claude may write where the step sets no limit, which Anthropic has to be told. Its current models think before
 * they answer, and that counts: under 4,096 a longer answer ended in the middle, or never began.
 */
export const CLAUDE_MAX_TOKENS = 16_000;

/** The name of the limit at this address: OpenAI's own reasoning models refuse `max_tokens`, and other servers read only that. */
export function maxTokensField(endpoint: string): 'max_tokens' | 'max_completion_tokens' {
  try {
    return new URL(endpoint).hostname === 'api.openai.com' ? 'max_completion_tokens' : 'max_tokens';
  } catch {
    return 'max_tokens';
  }
}
