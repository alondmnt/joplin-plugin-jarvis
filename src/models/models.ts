import { escapeHtml } from '../ux/html';
import joplin from 'api';
let nodeFs: typeof import('fs') | null = null;
function requireNodeFs(): typeof import('fs') {
  if (!nodeFs) {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    nodeFs = require('fs');
  }
  return nodeFs;
}
// TensorFlow.js lazy loading - these are only needed for Universal Sentence Encoder
// By not importing them at the top level, we avoid bundling ~5MB of TensorFlow code
// into the main plugin bundle, dramatically reducing load time on mobile
let tf: typeof import('@tensorflow/tfjs') | null = null;
let use: typeof import('@tensorflow-models/universal-sentence-encoder') | null = null;
async function loadTensorFlow(): Promise<typeof import('@tensorflow/tfjs')> {
  if (!tf) {
    // Suppress TensorFlow.js kernel registration warnings during backend setup
    const originalWarn = console.warn;
    console.warn = (...args) => {
      if (args[0]?.includes?.('kernel') && args[0]?.includes?.('already registered')) {
        return; // Suppress "kernel already registered" warnings
      }
      originalWarn.apply(console, args);
    };
    
    tf = await import('@tensorflow/tfjs');
    
    // Try to use WebGPU for best GPU performance, fall back to WebGL
    // WebGPU is faster but only available in newer Electron/Chrome versions
    try {
      await tf.setBackend('webgpu');
      await tf.ready();
      console.log('TensorFlow.js using WebGPU backend (GPU accelerated)');
    } catch (e) {
      try {
        await tf.setBackend('webgl');
        await tf.ready();
        console.log('TensorFlow.js using WebGL backend (GPU accelerated)');
      } catch (e2) {
        // Fall back to CPU if neither WebGPU nor WebGL available
        await tf.setBackend('cpu');
        await tf.ready();
        console.warn('TensorFlow.js using CPU backend (no GPU acceleration available)');
      }
    }
    
    // Restore original console.warn
    console.warn = originalWarn;
  }
  return tf;
}
async function loadUSE(): Promise<typeof import('@tensorflow-models/universal-sentence-encoder')> {
  if (!use) {
    use = await import('@tensorflow-models/universal-sentence-encoder');
  }
  return use;
}

import { GoogleGenAI } from '@google/genai';
// js-tiktoken removed - using estimation only (always was in practice)
// Better token estimation that handles various text types more accurately than length/4
// This is what we were using as fallback, now it's the only method
function estimateTokens(text: string): number {
  if (!text) return 0;
  
  // More sophisticated estimation based on empirical BPE tokenizer behavior:
  // - ASCII/English: ~4 chars per token
  // - Mixed case with punctuation: ~3.5 chars per token  
  // - Unicode/CJK: ~2-3 chars per token
  // - Code: ~3 chars per token
  
  const hasUnicode = /[^\x00-\x7F]/.test(text);
  const hasCJK = /[\u4E00-\u9FFF\u3040-\u309F\u30A0-\u30FF]/.test(text);
  const punctuationRatio = (text.match(/[.,:;!?(){}[\]"'`]/g) || []).length / text.length;
  
  let charsPerToken = 4.0;
  
  if (hasCJK) {
    // CJK characters are typically 2-3 chars per token
    charsPerToken = 2.5;
  } else if (hasUnicode) {
    // Other Unicode is typically 3-3.5 chars per token
    charsPerToken = 3.2;
  } else if (punctuationRatio > 0.1) {
    // Heavy punctuation (like code) is ~3-3.5 chars per token
    charsPerToken = 3.5;
  }
  
  return Math.ceil(text.length / charsPerToken);
}

import { HfInference } from '@huggingface/inference'
import { JarvisSettings, clear_model_first_build_completed } from '../ux/settings';
import { consume_rate_limit, timeout_with_retry, escape_regex, replace_last, ModelError, truncateErrorForDialog } from '../utils';
import * as openai from './openai';
import * as google from './google';
import * as ollama from './ollama';
import * as joplinAI from './joplinAI';
import { BlockEmbedding } from '../notes/embeddings';  // maybe move definition to this file
import { clear_deleted_notes, connect_to_db, get_all_embeddings, init_db } from '../notes/db';

export type EmbeddingKind = 'doc' | 'query';
export type ConditioningMode = 'flag' | 'prefix' | 'none';

export interface ConditioningAdapter {
  mode: ConditioningMode;
  query?: string;
  doc?: string;
}

export interface EmbedContext {
  kind: EmbeddingKind;
  conditioning: ConditioningMode;
  adapterKey: string | null;
  prefix?: string;
  flagValue?: string;
  originalText: string;
}

/**
 * Platform configuration context passed to embedding models.
 * Models use this to configure their behavior based on platform and settings.
 */
interface EmbeddingPlatformContext {
  isMobile: boolean;
  dbInUserData: boolean;
  firstBuildCompleted: boolean;
}

interface PreparedEmbedding {
  payload: string;
  context: EmbedContext;
}

const DEFAULT_ADAPTERS: Record<string, ConditioningAdapter> = {
  // OpenAI family (flags)
  'text-embedding-3': { mode: 'flag', query: 'search_query', doc: 'search_document' },
  'text-embedding-ada-002': { mode: 'none' },

  // Google Gemini (flags)
  'gemini': { mode: 'flag', query: 'RETRIEVAL_QUERY', doc: 'RETRIEVAL_DOCUMENT' },

  // OSS / Ollama (prefix / none)
  'e5': { mode: 'prefix', query: 'query: ', doc: 'passage: ' },
  'bge': { mode: 'prefix', query: 'Represent this sentence for searching relevant passages: ', doc: '' },
  'nomic': { mode: 'prefix', query: 'search_query:', doc: 'search_document:' },
  'gte': { mode: 'none' },

  // USE (none)
  'universal sentence encoder': { mode: 'none' },
};

function normalizeAdapterKey(id: string | null | undefined): string {
  return (id ?? '').trim().toLowerCase();
}

function candidateKeysFor(modelId: string): string[] {
  if (!modelId) { return []; }
  const normalized = normalizeAdapterKey(modelId);
  const candidates = new Set<string>();
  const seeds: string[] = [];

  const addSeed = (value: string | null | undefined) => {
    if (!value) { return; }
    const trimmed = value.trim();
    if (!trimmed) { return; }
    if (!candidates.has(trimmed)) {
      candidates.add(trimmed);
      seeds.push(trimmed);
    }
  };

  const addHyphenVariants = (value: string) => {
    if (!value || !value.includes('-')) { return; }
    const parts = value.split('-');
    for (let i = parts.length - 1; i > 0; i -= 1) {
      const joined = parts.slice(0, i).join('-');
      if (joined.length >= 3) {
        candidates.add(joined);
      }
    }
  };

  const addSuffixVariants = (value: string) => {
    if (!value || value.length < 3) { return; }
    const substrings = value.split(/[^a-z0-9]+/).filter(Boolean);
    for (const chunk of substrings) {
      if (chunk.length >= 3) {
        candidates.add(chunk);
      }
    }
    for (let i = value.length - 3; i >= 0; i -= 1) {
      const suffix = value.slice(i);
      if (/^[a-z0-9][a-z0-9\-]*$/.test(suffix) && suffix.length >= 3) {
        candidates.add(suffix);
        addHyphenVariants(suffix);
        break;
      }
    }
  };

  const addSegmentVariants = (value: string) => {
    if (!value) { return; }
    const segments = value.split(/[\/@]/).filter(Boolean);
    for (const segment of segments) {
      if (segment.length >= 3) {
        candidates.add(segment);
        addHyphenVariants(segment);
        addSuffixVariants(segment);
      }
    }
    addHyphenVariants(value);
    addSuffixVariants(value);
  };

  addSeed(normalized);

  if (normalized.includes(':')) {
    const parts = normalized.split(':');
    const tail = parts.slice(1).join(':');
    if (tail) {
      addSeed(tail);
    }
  }

  for (const seed of seeds) {
    addSegmentVariants(seed);
  }

  return Array.from(candidates).filter(Boolean);
}

function resolveAdapterKey(modelId: string): string | null {
  const normalizedEntries = Object.entries(DEFAULT_ADAPTERS).map(([key, value]) => ({
    original: key,
    normalized: normalizeAdapterKey(key),
    adapter: value,
  }));

  const candidates = candidateKeysFor(modelId);
  if (candidates.length === 0) {
    return null;
  }

  const normalizedMap = new Map<string, string>();
  for (const entry of normalizedEntries) {
    normalizedMap.set(entry.normalized, entry.original);
  }

  for (const candidate of candidates) {
    const match = normalizedMap.get(candidate);
    if (match) {
      return match;
    }
  }

  let bestMatch: { key: string; length: number } | null = null;
  for (const candidate of candidates) {
    for (const entry of normalizedEntries) {
      if (candidate.startsWith(entry.normalized)) {
        if (!bestMatch || entry.normalized.length > bestMatch.length) {
          bestMatch = { key: entry.original, length: entry.normalized.length };
        }
      }
      if (entry.normalized.startsWith(candidate)) {
        if (!bestMatch || candidate.length > bestMatch.length) {
          bestMatch = { key: entry.original, length: candidate.length };
        }
      }
      if (entry.normalized.endsWith(candidate)) {
        if (!bestMatch || candidate.length > bestMatch.length) {
          bestMatch = { key: entry.original, length: candidate.length };
        }
      }
      if (candidate.endsWith(entry.normalized)) {
        if (!bestMatch || entry.normalized.length > bestMatch.length) {
          bestMatch = { key: entry.original, length: entry.normalized.length };
        }
      }
    }
  }

  return bestMatch?.key ?? null;
}

const COMM_TEST_ON_LOAD = false;  // disable to speed up startup and avoid wasting API calls (#65)
// Output cap for the legacy /v1/completions path. The chat paths omit the cap
// and let the provider apply its own default, but completion-style servers vary
// too widely to rely on that, and deriving it from `max_tokens` is what this
// replaces: that number is an input budget, so `max_tokens - prompt` asked for
// an output the size of the whole context window. A flat cap is plenty for a
// completion and keeps the request independent of the context setting. (#84)
const COMPLETION_MAX_TOKENS = 4096;
const test_prompt = 'I am conducting a communitcation test. I need you to reply with a single word and absolutely nothing else: "Ack".';
const dialogPreview = joplin.views.dialogs.create('joplin.preview.dialog');

export async function load_generation_model(settings: JarvisSettings): Promise<TextGenerationModel> {
  let model: TextGenerationModel = null;
  console.log(`load_generation_model: ${settings.model}`);

  if (settings.model === 'none') {
    model = new NoOpGeneration(settings);

  } else if (settings.model === 'Hugging Face') {
    model = new HuggingFaceGeneration(settings);

  } else if (settings.model.startsWith('claude') ||
             (settings.model === 'openai-custom' &&
              settings.chat_openai_model_id.startsWith('claude'))) {
    model = new AnthropicGeneration(settings);

  } else if (settings.model.startsWith('gpt') ||
             settings.model.startsWith('o4') ||
             settings.model.startsWith('o3') ||
             settings.model.startsWith('o1') ||
             settings.model.startsWith('openai')) {
    model = new OpenAIGeneration(settings);

  } else if (settings.model.startsWith('gemini')) {
    model = new GeminiGeneration(settings);

  } else if (settings.model === 'joplin-ai') {
    model = new JoplinAIGeneration(settings);

  } else {
    console.error(`Unknown model: ${settings.model}`);
    return model;
  }

  await model.initialize();
  return model
}

export async function load_embedding_model(settings: JarvisSettings): Promise<TextEmbeddingModel> {
  let model: TextEmbeddingModel = null;
  console.log(`load_embedding_model: ${settings.notes_model}`);

  if (settings.notes_model === 'none') {
    model = new NoOpEmbedding();

  } else if (settings.notes_model === 'Universal Sentence Encoder') {
    model = new USEEmbedding(
      settings.notes_max_tokens,
      settings.notes_parallel_jobs,
      settings.notes_abort_on_error,
      settings.notes_embed_timeout);

  } else if (settings.notes_model === 'Hugging Face') {
    model = new HuggingFaceEmbedding(
      settings.notes_hf_model_id,
      settings.notes_max_tokens,
      settings.notes_parallel_jobs,
      settings.notes_abort_on_error,
      settings.notes_embed_timeout,
      settings.notes_hf_endpoint);

  } else if (settings.notes_model === 'text-embedding-3-small') {
    model = new OpenAIEmbedding(
      'text-embedding-3-small',
      settings.notes_max_tokens,
      settings.notes_parallel_jobs,
      settings.notes_abort_on_error,
      settings.notes_embed_timeout);

  } else if (settings.notes_model === 'text-embedding-3-large') {
    model = new OpenAIEmbedding(
      'text-embedding-3-large',
      settings.notes_max_tokens,
      settings.notes_parallel_jobs,
      settings.notes_abort_on_error,
      settings.notes_embed_timeout);

  } else if (settings.notes_model === 'text-embedding-ada-002') {
    model = new OpenAIEmbedding(
      'text-embedding-ada-002',
      settings.notes_max_tokens,
      settings.notes_parallel_jobs,
      settings.notes_abort_on_error,
      settings.notes_embed_timeout);

  } else if (settings.notes_model === 'openai-custom') {
    model = new OpenAIEmbedding(
      settings.notes_openai_model_id,
      settings.notes_max_tokens,
      settings.notes_parallel_jobs,
      settings.notes_abort_on_error,
      settings.notes_embed_timeout,
      settings.notes_openai_endpoint);

  } else if (settings.notes_model.startsWith('gemini')) {
    model = new GeminiEmbedding(
      settings.notes_model,
      settings.notes_max_tokens,
      settings.notes_parallel_jobs,
      settings.notes_abort_on_error,
      settings.notes_embed_timeout);

  } else if (settings.notes_model === 'ollama') {
    model = new OllamaEmbedding(
      settings.notes_openai_model_id,
      settings.notes_max_tokens,
      settings.notes_parallel_jobs,
      settings.notes_abort_on_error,
      settings.notes_embed_timeout,
      settings.notes_openai_endpoint);

  } else {
    console.error(`Unknown model: ${settings.notes_model}`);
    return model;
  }

  if (!settings.notes_embed_title) { model.version += 'n'; }
  if (!settings.notes_embed_path) { model.version += 'p'; }
  if (!settings.notes_embed_heading) { model.version += 'h'; }
  if (!settings.notes_embed_tags) { model.version += 't'; }

  // Build platform context for model configuration
  const isMobile = settings.notes_device_platform === 'mobile';
  let firstBuildCompleted = Boolean(settings.notes_model_first_build_completed?.[model?.id ?? '']);

  // Clear firstBuildCompleted when userData is disabled (enables migration when re-enabled)
  if (!settings.notes_db_in_user_data && firstBuildCompleted && model?.id) {
    clear_model_first_build_completed(model.id);
    firstBuildCompleted = false;
  }

  const platformContext: EmbeddingPlatformContext = {
    isMobile,
    dbInUserData: settings.notes_db_in_user_data,
    firstBuildCompleted,
  };

  // Let the model configure itself based on platform context
  model.configurePlatform(platformContext);

  await model.initialize();
  return model
}

export class TextEmbeddingModel {
  // embeddings
  public embeddings: BlockEmbedding[] = [];  // in-memory
  public db: any = null;  // file system
  public embedding_version: number = 3;
  public disableModelLoad = false;
  public disableDbLoad = false;
  public allowFsCache = true;
  public initialized = false;

  // model
  public id: string = null;
  public db_idx: number = null;
  public version: string = null;
  public max_block_size: number = null;
  public online: boolean = null;
  public model: any = null;
  // Using estimation-only for token counting (simpler, instant, good enough)

  // error handling
  public abort_on_error: boolean = true;

  // rate limits
  public page_size: number = 10;  // external: notes
  public page_cycle: number = 20;  // external: pages (pause every ~200 notes on desktop for responsive cancellation)
  public wait_period: number = 0.25;  // external: sec
  public request_queue = [];  // internal rate limit
  public requests_per_second: number = null;  // internal rate limit
  public last_request_time: number = 0;  // internal rate limit
  public embed_timeout: number = 60 * 1000;

  protected adapterSourceId: string | null = null;
  protected adapterKey: string | null = null;
  protected adapter: ConditioningAdapter | undefined;
  protected defaultQueryPrefix = 'Query: ';

  constructor() {
  }

  /**
   * Configure platform-specific behavior based on context.
   * Called by factory before initialize(). Subclasses can override to customize.
   *
   * Default implementation:
   * - disableModelLoad: true on mobile without userData
   * - disableDbLoad: true on mobile OR after migration completed
   * - allowFsCache: true on desktop, false on mobile
   */
  public configurePlatform(context: EmbeddingPlatformContext): void {
    this.disableModelLoad = context.isMobile && !context.dbInUserData;
    this.disableDbLoad = context.isMobile || (context.dbInUserData && context.firstBuildCompleted);
    this.allowFsCache = !context.isMobile;

    console.info(`Jarvis: model platform config - platform=${context.isMobile ? 'mobile' : 'desktop'}, firstBuild=${context.firstBuildCompleted}, disableDbLoad=${this.disableDbLoad}, disableModelLoad=${this.disableModelLoad}, dbInUserData=${context.dbInUserData}`);
  }

  protected configureAdapter(modelId: string | null | undefined): void {
    this.adapterSourceId = modelId ?? null;
    if (!modelId) {
      this.adapterKey = null;
      this.adapter = undefined;
      return;
    }
    const resolvedKey = resolveAdapterKey(modelId);
    this.adapterKey = resolvedKey;
    this.adapter = resolvedKey ? DEFAULT_ADAPTERS[resolvedKey] : undefined;
  }

  protected ensureAdapter(): void {
    if (this.id !== this.adapterSourceId) {
      this.configureAdapter(this.id);
    }
  }

  protected prepareEmbedding(text: string, kind: EmbeddingKind): PreparedEmbedding {
    this.ensureAdapter();
    const adapter = this.adapter;

    if (adapter?.mode === 'flag') {
      const flagValue = kind === 'query' ? adapter.query : adapter.doc;
      return {
        payload: text,
        context: {
          kind,
          conditioning: 'flag',
          adapterKey: this.adapterKey,
          flagValue: flagValue || undefined,
          originalText: text,
        },
      };
    }

    if (adapter?.mode === 'prefix') {
      const prefix = kind === 'query' ? (adapter.query ?? '') : (adapter.doc ?? '');
      const payload = prefix ? `${prefix}${text}` : text;
      return {
        payload,
        context: {
          kind,
          conditioning: 'prefix',
          adapterKey: this.adapterKey,
          prefix: prefix || undefined,
          originalText: text,
        },
      };
    }

    if (adapter?.mode === 'none') {
      return {
        payload: text,
        context: {
          kind,
          conditioning: 'none',
          adapterKey: this.adapterKey,
          originalText: text,
        },
      };
    }

    const prefix = kind === 'query' ? this.defaultQueryPrefix : '';
    const payload = prefix ? `${prefix}${text}` : text;
    return {
      payload,
      context: {
        kind,
        conditioning: prefix ? 'prefix' : 'none',
        adapterKey: this.adapterKey,
        prefix: prefix || undefined,
        originalText: text,
      },
    };
  }

  protected l2Normalize(vec: Float32Array): Float32Array {
    let denom = 0;
    for (let i = 0; i < vec.length; i += 1) {
      const value = vec[i];
      denom += value * value;
    }
    if (!Number.isFinite(denom) || denom <= 0) {
      return vec;
    }
    const scale = 1 / Math.sqrt(denom);
    const result = new Float32Array(vec.length);
    for (let i = 0; i < vec.length; i += 1) {
      result[i] = vec[i] * scale;
    }
    return result;
  }

  // parent method
  async initialize() {
    // Allow retry if model loading was attempted but failed (not intentionally disabled)
    const modelLoadFailed = this.model === null && !this.disableModelLoad;
    if (this.initialized && !modelLoadFailed) {
      return;
    }
    if (!this.disableModelLoad) {
      await this._load_model();  // model-specific initialization
    }
    if (!this.disableDbLoad) {
      await this._load_db();  // post-model initialization
    }
    this.initialized = true;
  }

  // parent method with rate limiter
  async embed(text: string, kind: EmbeddingKind = 'doc', abortSignal?: AbortSignal): Promise<Float32Array> {
    if (abortSignal?.aborted) {
        throw new Error('Model embedding operation cancelled');
    }
    if (!this.model) {
        throw new Error('Model not initialized');
    }

    const prepared = this.prepareEmbedding(text, kind);

    await this.limit_rate();

    // Then set up abort handling for the actual embedding operation
    return new Promise((resolve, reject) => {
        const handleAbort = () => {
            abortSignal?.removeEventListener('abort', handleAbort);
            reject(new Error('Model embedding operation cancelled'));
        };
        abortSignal?.addEventListener('abort', handleAbort);

        // The listener above rejects this promise on abort; the signal also
        // goes into the transport so the request itself is cancelled rather
        // than left running server-side after nobody is waiting for it. Under
        // a timeout that signal comes from with_timeout, which folds in
        // abortSignal, so the deadline cancels the request as well.
        const runner = (signal?: AbortSignal) => this._calc_embedding(prepared.payload, prepared.context, signal);
        const embeddingPromise = (this.embed_timeout && this.embed_timeout > 0)
            ? timeout_with_retry(this.embed_timeout, runner, { interactive: false, signal: abortSignal })
            : runner(abortSignal);

        embeddingPromise
            .then(result => {
                const vector = result instanceof Float32Array ? result : new Float32Array(result);
                
                // DIAGNOSTIC: Check raw API response for invalid values
                let invalidCount = 0;
                const invalidIndices: number[] = [];
                for (let i = 0; i < vector.length; i++) {
                  if (!isFinite(vector[i])) {
                    invalidCount++;
                    if (invalidIndices.length < 10) { // Only log first 10 indices
                      invalidIndices.push(i);
                    }
                  }
                }
                
                if (invalidCount > 0) {
                  const invalidPct = (invalidCount / vector.length) * 100;
                  console.error(`Model ${this.id} API returned ${invalidCount} invalid values (${invalidPct.toFixed(1)}%) - indices: ${invalidIndices.slice(0, 5).join(', ')}`);
                  
                  // If more than 50% of values are invalid, this embedding is unusable
                  if (invalidPct > 50) {
                    throw new ModelError(`Model API returned too many invalid values (${invalidPct.toFixed(1)}% > 50%) - refusing to use corrupted embedding`);
                  }
                  
                  // Sanitize for now but this should NOT happen
                  for (let i = 0; i < vector.length; i++) {
                    if (!isFinite(vector[i])) {
                      vector[i] = 0;
                    }
                  }
                  console.warn(`Sanitized invalid values to 0 - this indicates an API bug`);
                }
                
                const normalized = this.l2Normalize(vector);
                
                // DIAGNOSTIC: Check after normalization
                let postNormInvalid = 0;
                for (let i = 0; i < normalized.length; i++) {
                  if (!isFinite(normalized[i])) {
                    postNormInvalid++;
                    if (postNormInvalid === 1) {
                      const norm = Math.sqrt(vector.reduce((sum, v) => sum + v*v, 0));
                      console.error(`L2 normalization created NaN (input norm: ${norm.toFixed(6)})`);
                    }
                  }
                }
                
                if (postNormInvalid > 0) {
                  throw new ModelError(`L2 normalization produced ${postNormInvalid} invalid values - likely zero-norm vector`);
                }
                
                abortSignal?.removeEventListener('abort', handleAbort);
                resolve(normalized);
            })
            .catch(error => {
                abortSignal?.removeEventListener('abort', handleAbort);
                reject(error);
            });
    });
  }

  // estimate the number of tokens in the given text
  count_tokens(text: string): number {
    return estimateTokens(text);
  }

  // rate limiter
  async limit_rate() {
    const request_promise = new Promise((resolve, reject) => {
      const request = { resolve, reject };

      this.request_queue.push(request);
      consume_rate_limit(this);
    });

    // wait for the request promise to resolve before generating the embedding
    await request_promise;
  }

  // placeholder method, to be overridden by subclasses.
  // Subclasses whose transport cannot be cancelled (SDK-based ones) accept
  // abortSignal and ignore it; embed() still rejects on abort.
  async _calc_embedding(text: string, _context: EmbedContext, _abortSignal?: AbortSignal): Promise<Float32Array> {
    throw new Error('Method not implemented');
  }

  // placeholder method, to be overridden by subclasses
  async _load_model() {
    throw new Error('Method not implemented');
  }

  // load embedding database
  async _load_db() {
    if (this.disableDbLoad) {
      console.info('Jarvis: _load_db skipped (disableDbLoad=true)', { modelId: this.id });
      return;
    }
    if ( this.model == null ) {
      console.info('Jarvis: _load_db skipped (model is null)', { modelId: this.id });
      return;
    }

    console.info('Jarvis: Loading legacy SQLite embeddings', { modelId: this.id });
    this.db = await connect_to_db(this);
    await init_db(this.db, this);
    this.embeddings = await clear_deleted_notes(await get_all_embeddings(this.db), this.db);
    console.info(`Jarvis: Loaded ${this.embeddings.length} embeddings from legacy SQLite`, { modelId: this.id });
  }
}

class USEEmbedding extends TextEmbeddingModel {

  constructor(max_tokens: number, jobs: number, abort_on_error: boolean, timeout_secs: number) {
    super();
    this.id = 'Universal Sentence Encoder';
    this.version = '1.3.3';
    this.max_block_size = max_tokens;
    this.online = false;
    this.page_size = jobs;
    this.abort_on_error = abort_on_error;
    this.embed_timeout = (timeout_secs > 0) ? timeout_secs * 1000 : 0;

    // rate limits
    this.request_queue = [];  // internal rate limit
    this.requests_per_second = 100;  // internal rate limit
    this.last_request_time = 0;  // internal rate limit
    this.configureAdapter(this.id);
  }

  async _load_model() {
    try {
      // Lazy-load TensorFlow and USE only when this model is actually selected
      console.log('Loading TensorFlow.js (this may take a moment on first use)...');
      const [tfModule, useModule] = await Promise.all([loadTensorFlow(), loadUSE()]);
      console.log('TensorFlow.js loaded successfully');
      
      const data_dir = await joplin.plugins.dataDir();
      try {
        this.model = await useModule.load({
          modelUrl: 'indexeddb://jarvisUSEModel',
          vocabUrl: data_dir + '/use_vocab.json'
        });
        console.log('USEEmbedding loaded from cache');

      } catch (e) {
        this.model = await useModule.load();
        console.log('USEEmbedding loaded from web');

        if (this.allowFsCache) {
          try {
            this.model.model.save('indexeddb://jarvisUSEModel');
            console.log('USEEmbedding saved to cache');
            const vocabString = JSON.stringify(this.model.tokenizer.vocabulary);
            const fs = requireNodeFs();
            fs.writeFileSync(data_dir + '/use_vocab.json', vocabString);
            console.log('USEEmbedding vocabulary saved to cache');
          } catch (e) {
            console.log(`USEEmbedding failed to save to cache: ${e}`);
          }
        }
      }

    } catch (e) {
      const errorMessage = e instanceof Error ? e.message : String(e);
      console.error(`USEEmbedding failed to load: ${errorMessage}`);
      await joplin.views.dialogs.showMessageBox(
        `Error: USEEmbedding failed to load. ${truncateErrorForDialog(errorMessage)}`
      );
      this.model = null;
    }
  }

  async _calc_embedding(text: string, _context: EmbedContext): Promise<Float32Array> {
    if (!this.model) {
      throw new Error('Model not initialized');
    }

    try {
      const embeddings = await this.model.embed([text]);
      const vec = (await embeddings.data()) as Float32Array;
      return vec;
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      const error = new ModelError(`USEEmbedding failed: ${message}`);
      (error as any).cause = e;
      throw error;
    }
  }
}

class HuggingFaceEmbedding extends TextEmbeddingModel {
  public endpoint: string = null;

  constructor(id: string, max_tokens: number, jobs: number, abort_on_error: boolean, timeout_secs: number, endpoint: string=null) {
    super();
    this.id = id
    this.version = '1';
    this.max_block_size = max_tokens;
    this.endpoint = endpoint;
    this.online = true;
    this.page_size = jobs;
    this.abort_on_error = abort_on_error;
    this.embed_timeout = (timeout_secs > 0) ? timeout_secs * 1000 : 0;

    // rate limits
    this.request_queue = [];  // internal rate limit
    this.requests_per_second = 20;  // internal rate limit
    this.last_request_time = 0;  // internal rate limit
    this.configureAdapter(this.id);
  }

  async _load_model() {
    const token = await joplin.settings.value('hf_api_key');
    if (!token) {
      joplin.views.dialogs.showMessageBox('Please specify a valid Hugging Face API key in the settings');
      this.model = null;
      return;
    }
    if (!this.id) {
      joplin.views.dialogs.showMessageBox('Please specify a valid notes Hugging Face model in the settings');
      this.model = null;
      return;
    }
    console.log(this.id);

    const options = {retry_on_error: true};
    this.model = new HfInference(token, options);
    if ( this.endpoint ) {
      this.model = this.model.endpoint(this.endpoint);
    }

    if (COMM_TEST_ON_LOAD) {
      try {
        const vec = await this.embed(test_prompt);
      } catch (e) {
        const errorMessage = e instanceof Error ? e.message : String(e);
        console.error(`HuggingFaceEmbedding failed to load: ${errorMessage}`);
        await joplin.views.dialogs.showMessageBox(
          `Error: Hugging Face embedding model failed to load. ${truncateErrorForDialog(errorMessage)}`
        );
        this.model = null;
      }
    }
  }

  async _calc_embedding(text: string, context: EmbedContext): Promise<Float32Array> {
    if (!this.model) {
      throw new Error('Model not initialized');
    }

    let vec: Float32Array;
    try {
      vec = await this.query(text);
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      console.warn(`HuggingFaceEmbedding error: ${message}`);

      if (message.includes('too long')) {
        const text_trunc = text.substring(0, Math.floor(this.parse_error(message) * text.length));
        vec = await this.query(text_trunc);

      } else if (message.includes('overload')) {
        console.log('Server overload, waiting and trying again');
        return await this.embed(context.originalText, context.kind);

      } else {
        const error = new ModelError(`HuggingFaceEmbedding failed: ${message}`);
        (error as any).cause = e;
        throw error;
      }
    }
    return vec;
  }

  async query(text:string): Promise<Float32Array> {
    if ( this.endpoint ) {
      return new Float32Array(await this.model.featureExtraction({ inputs: text }));
    } else {
      return new Float32Array(await this.model.featureExtraction({ model: this.id, inputs: text }));
    }
  }

  parse_error(error: string): number {
    const regex = /\((\d+)\)/g;
    const numbers = error.match(regex);

    if (numbers && numbers.length >= 2) {
      const current = parseInt(numbers[0].substring(1, numbers[0].length - 1));
      const limit = parseInt(numbers[1].substring(1, numbers[1].length - 1));

      return limit / current;
    }

    return 0.8;
  }
}

class OpenAIEmbedding extends TextEmbeddingModel {
  private api_key: string = null;
  private endpoint: string = null;

  constructor(id: string, max_tokens: number, jobs: number, abort_on_error: boolean, timeout_secs: number, endpoint: string=null) {
    super();
    this.id = id
    this.version = '1';
    this.max_block_size = max_tokens;
    this.endpoint = endpoint;
    this.online = true;
    this.page_size = jobs;
    this.abort_on_error = abort_on_error;
    this.embed_timeout = (timeout_secs > 0) ? timeout_secs * 1000 : 0;

    // rate limits
    this.request_queue = [];  // internal rate limit
    this.requests_per_second = 50;  // internal rate limit
    this.last_request_time = 0;  // internal rate limit
    this.configureAdapter(this.id);
  }

  async _load_model() {
    this.api_key = await joplin.settings.value('openai_api_key');
    if (!this.api_key) {
      joplin.views.dialogs.showMessageBox('Please specify a valid OpenAI API key in the settings');
      this.model = null;
      return;
    }
    this.model = this.id;  // anything other than null
    console.log(this.id);

    if (COMM_TEST_ON_LOAD) {
      try {
        const vec = await this.embed(test_prompt);
      } catch (e) {
        const errorMessage = e instanceof Error ? e.message : String(e);
        console.error(`OpenAIEmbedding failed to load: ${errorMessage}`);
        await joplin.views.dialogs.showMessageBox(
          `Error: OpenAI embedding model failed to load. ${truncateErrorForDialog(errorMessage)}`
        );
        this.model = null;
      }
    }
  }

  async _calc_embedding(text: string, context: EmbedContext, abortSignal?: AbortSignal): Promise<Float32Array> {
    if (!this.model) {
      throw new Error('Model not initialized');
    }

    return openai.query_embedding(text, this.id, this.api_key, this.abort_on_error, this.endpoint, context, abortSignal);
  }
}

class GeminiEmbedding extends TextEmbeddingModel {
  private api_key: string = null;

  constructor(id: string, max_tokens: number, jobs: number, abort_on_error: boolean, timeout_secs: number, endpoint: string=null) {
    super();
    this.id = id;
    this.version = '1';
    this.max_block_size = max_tokens;
    this.online = true;
    this.page_size = jobs;
    this.abort_on_error = abort_on_error;
    this.embed_timeout = (timeout_secs > 0) ? timeout_secs * 1000 : 0;

    // rate limits
    this.request_queue = [];  // internal rate limit
    this.requests_per_second = 20;  // internal rate limit
    this.last_request_time = 0;  // internal rate limit
    this.configureAdapter(this.id);
  }

  async _load_model() {
    this.api_key = await joplin.settings.value('google_api_key');
    if (!this.api_key) {
      joplin.views.dialogs.showMessageBox('Please specify a valid Google AI API key in the settings');
      this.model = null;
      return;
    }
    this.model = new GoogleGenAI({apiKey: this.api_key});
    console.log(this.id);

    if (COMM_TEST_ON_LOAD) {
      try {
        const vec = await this.embed(test_prompt);
      } catch (e) {
        const errorMessage = e instanceof Error ? e.message : String(e);
        console.error(`GeminiEmbedding failed to load: ${errorMessage}`);
        await joplin.views.dialogs.showMessageBox(
          `Error: Gemini embedding model failed to load. ${truncateErrorForDialog(errorMessage)}`
        );
        this.model = null;
      }
    }
  }

  async _calc_embedding(text: string, context: EmbedContext): Promise<Float32Array> {
    if (!this.model) {
      throw new Error('Model not initialized');
    }

    return google.query_embedding(text, this.model, this.id, this.abort_on_error, context);
  }
}

class OllamaEmbedding extends TextEmbeddingModel {
  private endpoint: string = null;
  private api_key: string = null;

  constructor(id: string, max_tokens: number, jobs: number, abort_on_error: boolean, timeout_secs: number, endpoint: string) {
    super();
    this.id = id
    this.version = '1';
    this.max_block_size = max_tokens;
    this.endpoint = endpoint;
    this.online = true;
    this.page_size = jobs;
    this.abort_on_error = abort_on_error;
    this.embed_timeout = (timeout_secs > 0) ? timeout_secs * 1000 : 0;

    // rate limits
    this.request_queue = [];  // internal rate limit
    this.requests_per_second = 50;  // internal rate limit
    this.last_request_time = 0;  // internal rate limit
    this.configureAdapter(this.id);
  }

  async _load_model() {
    this.api_key = await joplin.settings.value('openai_api_key');
    this.model = this.id;  // anything other than null
    console.log(this.id);

    if (COMM_TEST_ON_LOAD) {
      try {
        const vec = await this.embed(test_prompt);
      } catch (e) {
        const errorMessage = e instanceof Error ? e.message : String(e);
        console.error(`OllamaEmbedding failed to load: ${errorMessage}`);
        await joplin.views.dialogs.showMessageBox(
          `Error: Ollama embedding model failed to load. ${truncateErrorForDialog(errorMessage)}`
        );
        this.model = null;
      }
    }
  }

  async _calc_embedding(text: string, context: EmbedContext, abortSignal?: AbortSignal): Promise<Float32Array> {
    if (!this.model) {
      throw new Error('Model not initialized');
    }

    return ollama.query_embedding(text, this.api_key, this.id, this.abort_on_error, this.endpoint, context, abortSignal);
  }
}

interface ChatEntry {
  role: string;
  content: string;
}

/** Cross-cutting modifiers for a single chat() / complete() call.
 *
 *  One bag rather than a trailing parameter per modifier: the two that exist
 *  are already awkward positionally, and a caller that wants the second but
 *  not the first would otherwise pass a placeholder.
 *
 *  `interactive` decides where a timeout is reported. Left unset it keeps the
 *  retry dialog, which is right for the editor commands - several of them
 *  (ask, complete) don't catch a ModelError at all, so a thrown timeout would
 *  vanish. A caller with its own error surface, like the chat panel, sets it
 *  false. */
export interface ModelCallOptions {
  abortSignal?: AbortSignal;
  interactive?: boolean;
}

export class TextGenerationModel {
  // model
  public model: any = null;
  public id: string = null;
  public max_tokens: number = null;
  public online: boolean = true;
  public type: string = 'completion';  // this may be used to process the prompt differently
  public temperature: number = 0.5;
  public top_p: number = 1;
  // Using estimation-only for token counting (simpler, instant, good enough)

  // chat
  public base_chat: Array<ChatEntry> = [];
  public memory_tokens: number = null;
  public context_tokens: number = null;
  public user_prefix: string = null;
  public model_prefix: string = null;

  // rate limits
  public timeout: number = 60*1000;  // miliseconds
  public request_queue: any[] = null;
  public requests_per_second: number = null;
  public last_request_time: number = 0;

  constructor(id: string, max_tokens: number, type: string, memory_tokens: number,
              context_tokens: number, user_prefix: string, model_prefix: string, timeout: number) {
    this.id = id;
    this.max_tokens = max_tokens;
    this.type = type;

    this.memory_tokens = memory_tokens;
    this.context_tokens = context_tokens;
    this.user_prefix = user_prefix;
    this.model_prefix = model_prefix;

    this.request_queue = [];
    this.requests_per_second = null;
    this.last_request_time = 0;

    // 0 disables the timeout, matching notes_embed_timeout. Without this a
    // 0 setting armed a 0ms timer that always won the race, so every request
    // failed instantly.
    this.timeout = (timeout > 0) ? timeout * 1000 : 0;  // convert to miliseconds
  }

  // parent method
  async initialize() {
    await this._load_model();  // model-specific initialization
  }

  async chat(prompt: string, preview: boolean=false, opts: ModelCallOptions = {}): Promise<string> {
    const { abortSignal, interactive } = opts;
    if (abortSignal?.aborted) {
      throw new Error('Model chat operation cancelled');
    }
    await this.limit_rate();

    let response = '';
    if (preview) {
      await this._preview_chat(prompt);
      return;
    }

    // Set up abort handling for the actual generation operation
    return new Promise((resolve, reject) => {
      abortSignal?.addEventListener('abort', () => {
        reject(new Error('Model chat operation cancelled'));
      });

      if (this.type === 'chat') {
        const chat_prompt = this._parse_chat(prompt);
        const runner = (signal?: AbortSignal) => this._chat(chat_prompt, signal);
        (this.timeout > 0
          ? timeout_with_retry(this.timeout, runner, { interactive, signal: abortSignal })
          : runner(abortSignal))
          .then(resolve)
          .catch(reject);
      } else {
        prompt = this._parse_chat(prompt, true).map((message: ChatEntry) => {
          return `${message.role}${message.content}`;
        }).join('') + this.model_prefix;
        this.complete(prompt, opts)
          .then(resolve)
          .catch(reject);
      }
    }).then((response: string) => {
      return this.model_prefix + response.replace(this.model_prefix.trim(), '').trim() + this.user_prefix;
    });
  }

  async complete(prompt: string, opts: ModelCallOptions = {}): Promise<string> {
    const { abortSignal, interactive } = opts;
    if (abortSignal?.aborted) {
      throw new Error('Model completion operation cancelled');
    }
    await this.limit_rate();

    // Set up abort handling for the actual generation operation
    return new Promise((resolve, reject) => {
      abortSignal?.addEventListener('abort', () => {
        reject(new Error('Model completion operation cancelled'));
      });

      const runner = (signal?: AbortSignal) => this._complete(prompt, signal);
      (this.timeout > 0
        ? timeout_with_retry(this.timeout, runner, { interactive, signal: abortSignal })
        : runner(abortSignal))
        .then(resolve)
        .catch(reject);
    });
  }

  // estimate the number of tokens in the given text
  count_tokens(text: string): number {
    return estimateTokens(text);
  }

  // strip the role prefixes this model wraps around a reply (chat() returns
  // model_prefix + text + user_prefix), leaving the bare completion text
  clean_completion(text: string): string {
    return (text || '')
      .replace(this.model_prefix, '')
      .replace(this.user_prefix, '')
      .trim();
  }

  // rate limiter
  async limit_rate() {
    const request_promise = new Promise((resolve, reject) => {
      const request = { resolve, reject };

      this.request_queue.push(request);
      consume_rate_limit(this);
    });

    // wait for the request promise to resolve before generating the embedding
    await request_promise;
  }

  // placeholder method, to be overridden by subclasses
  async _chat(prompt: ChatEntry[], abortSignal?: AbortSignal): Promise<string> {
    throw new Error('Not implemented');
  }

  // placeholder method, to be overridden by subclasses
  async _complete(prompt: string, abortSignal?: AbortSignal): Promise<string> {
    throw new Error('Not implemented');
  }

  // placeholder method, to be overridden by subclasses
  async _load_model() {
    throw new Error('Not implemented');
  }

  // extract chat history from the prompt
  _parse_chat(text: string, convert_roles_to_names=false): ChatEntry[] {
    const chat: ChatEntry[] = [...this.base_chat];
    if (convert_roles_to_names) {
      chat[0].role = 'Context: ';
    }
    const lines: string[] = text.split('\n');
    let current_role: string = null;
    let current_message: string = null;
    let first_role = false;

    const fence = '===';  // multi-line string delimiter
    // the one used in chat_with_notes prompt to separate sections
    let inside_fence = false;  // using this to skip quoted conversations with Jarvis

    const user_regex = new RegExp(escape_regex(this.user_prefix));
    const model_regex = new RegExp(escape_regex(this.model_prefix));

    for (const line of lines) {
      const trimmed_line = line.trim();
      if (trimmed_line === fence) {
        inside_fence = !inside_fence;
      }

      // skip lines inside fences
      if (!inside_fence && trimmed_line.match(user_regex)) {
        if (current_role && current_message) {
          if (first_role) {
            // apparently, the first role was assistant (now it's the user)
            current_role = convert_roles_to_names ? this.model_prefix : 'assistant';
            first_role = false;
          }
          chat.push({
            role: current_role,
            content: replace_last(current_message, '---', '').trim()
          });
        }
        current_role = convert_roles_to_names ? this.user_prefix : 'user';
        current_message = trimmed_line.replace(user_regex, '').trim();

      } else if (!inside_fence && trimmed_line.match(model_regex)) {
        if (current_role && current_message) {
          chat.push({
            role: current_role,
            content: replace_last(current_message, '---', '').trim()
          });
        }
        current_role = convert_roles_to_names ? this.model_prefix : 'assistant';
        current_message = trimmed_line.replace(model_regex, '').trim()

      } else {
        if (current_role && current_message) {
          current_message += trimmed_line;
        } else {
          // init the chat with the first message
          first_role = true;
          current_role = convert_roles_to_names ? this.user_prefix : 'user';
          current_message = trimmed_line;
        }
      }
      if (current_message) {
        current_message += '\n';
      }
    }

    if (current_role && current_message) {
      chat.push({ role: current_role, content: current_message });
    }

    // Collapse consecutive same-role entries and drop empty user/assistant
    // turns. Notes can contain two User: or two Jarvis: blocks in a row
    // (e.g. after a failed turn, or a draft the user split across blocks),
    // and the first_role heuristic above can attribute leading separator
    // lines (e.g. `---` from the default chat_suffix) to an empty assistant
    // turn after replace_last+trim. Strict chat templates such as Gemma's
    // reject both shapes; system entries are exempt because an empty
    // system message can be intentional.
    const collapsed: ChatEntry[] = [];
    for (const entry of chat) {
      if (entry.role !== 'system' && !entry.content.trim()) {
        continue;
      }
      const last = collapsed[collapsed.length - 1];
      if (last && last.role === entry.role) {
        last.content = `${last.content}\n\n${entry.content}`.trim();
      } else {
        collapsed.push(entry);
      }
    }

    return collapsed;
  }

  async _preview_chat(chat: string) {
    let chat_entries = this._parse_chat(chat);
    // get the last chat entry
    const last_entry = chat_entries[chat_entries.length - 1].content.split('User Notes\n===');
    chat_entries[chat_entries.length - 1].content = last_entry[0];
    if (last_entry.length > 1) {
      chat_entries.push({role: 'context', content: 'User notes\n===' + last_entry[1]});
    }

    // const chat_entries = [{role: "assistant", content: chat}]
    await joplin.views.dialogs.setHtml(await dialogPreview, `
      <style>
        .jarvis-preview-wrap {
          max-height: 100vh;
          width: 100vw;
          overflow-y: auto;
          background: var(--joplin-background-color);
          color: var(--joplin-color);
          font-family: Avenir, Arial, sans-serif;
          font-size: var(--joplin-font-size);
          padding: 5px;
          box-sizing: border-box;
        }
        .jarvis-preview-row {
          margin-bottom: 5px;
          padding: 5px 8px;
          border-radius: 3px;
          line-height: 1.45;
          word-break: break-word;
        }
        .jarvis-preview-role {
          display: block;
          font-weight: 700;
          font-size: 0.85em;
          letter-spacing: 0.03em;
          text-transform: uppercase;
          opacity: 0.75;
          margin-bottom: 3px;
        }
        .jarvis-preview-row.system {
          border-left: 3px solid #8a8a8a;
          background: rgba(127, 127, 127, 0.10);
        }
        .jarvis-preview-row.user {
          border-left: 3px solid #5b9bd5;
          background: rgba(91, 155, 213, 0.08);
        }
        .jarvis-preview-row.assistant {
          border-left: 3px solid #d4a054;
          background: rgba(212, 160, 84, 0.08);
        }
        .jarvis-preview-row.context {
          border-left: 3px solid #9876b8;
          background: rgba(152, 118, 184, 0.08);
        }
      </style>
      <div class="jarvis-preview-wrap">
      ${chat_entries.map((entry) => {
        return `
          <div class="jarvis-preview-row ${escapeHtml(entry.role)}">
            <span class="jarvis-preview-role">${escapeHtml(entry.role)}</span>
            ${escapeHtml(entry.content).replace(/\n/g, '<br>')}
          </div>
        `;
      }).join('')}
      </div>
    `);
    await joplin.views.dialogs.setFitToContent(await dialogPreview, false);
    await joplin.views.dialogs.open(await dialogPreview);
  }

}

export class HuggingFaceGeneration extends TextGenerationModel {
  public endpoint: string = null;

  constructor(settings: JarvisSettings) {
    super(settings.chat_hf_model_id,
      settings.max_tokens,
      'completion',
      settings.memory_tokens,
      settings.notes_context_tokens,
      settings.chat_suffix,
      settings.chat_prefix,
      settings.chat_timeout);
    this.endpoint = settings.chat_hf_endpoint;
    this.online = true;
    this.base_chat = [{role: 'system', content: settings.chat_system_message}];

    // rate limits
    this.request_queue = [];  // internal rate limit
    this.requests_per_second = 20;  // internal rate limit
    this.last_request_time = 0;  // internal rate limit
  }

  async _load_model() {
    const token = await joplin.settings.value('hf_api_key');
    if (!this.id) {
      joplin.views.dialogs.showMessageBox('Please specify a valid chat Hugging Face model in the settings');
      this.model = null;
      return;
    }
    console.log(this.id);

    const options = {retry_on_error: true};
    this.model = new HfInference(token, options);
    if ( this.endpoint ) {
      this.model = this.model.endpoint(this.endpoint);
    }

    if (COMM_TEST_ON_LOAD) {
      try {
        const response = await this.complete(test_prompt);
      } catch (e) {
        const errorMessage = e instanceof Error ? e.message : String(e);
        console.error(`HuggingFaceGeneration failed to load: ${errorMessage}`);
        await joplin.views.dialogs.showMessageBox(
          `Error: Hugging Face generation model failed to load. ${truncateErrorForDialog(errorMessage)}`
        );
        this.model = null;
      }
    }
  }

  async _complete(prompt: string): Promise<string> {
    try {
      // Caps what the model generates, so it takes the completion cap rather
      // than max_tokens, which is the input ceiling. Note the HF schema names
      // this max_new_tokens; max_length reaches the endpoint only through the
      // parameter bag's index signature, and its transformers meaning is
      // prompt + generated on decoder-only models.
      const params = {
        max_length: COMPLETION_MAX_TOKENS,
      };
      const result = await this.model.textGeneration({
        model: this.id,
        inputs: prompt,
        parameters: params,
      });
      return result['generated_text'].replace(prompt, '');

    } catch (e) {
      // display error message (truncated for dialog, full message logged)
      const errorMessage = e instanceof Error ? e.message : String(e);
      console.error(`HuggingFaceGeneration error: ${errorMessage}`);
      const errorHandler = await joplin.views.dialogs.showMessageBox(
        `Error in HuggingFaceGeneration: ${truncateErrorForDialog(errorMessage)}\nPress OK to retry.`);
      // cancel button
      if (errorHandler === 1) {
        throw new ModelError(`HuggingFaceGeneration failed: ${errorMessage}`);
      }
      // retry
      return this._complete(prompt);
    }
  }
}

export class OpenAIGeneration extends TextGenerationModel {
  // model
  protected api_key: string = null;
  protected endpoint: string = null;

  // model
  public temperature: number = 0.5;
  public top_p: number = 1;
  public frequency_penalty: number = 0;
  public presence_penalty: number = 0;

  constructor(settings: JarvisSettings) {
    let type = 'completion';
    let model_id = settings.model;
    type = 'chat';
    if (settings.model === 'openai-custom') {
      model_id = settings.chat_openai_model_id;
      // always override model type for custom models
      if (settings.chat_openai_model_type) {
        type = 'chat';
      } else {
        type = 'completion';
      }
    }
    super(model_id,
      settings.max_tokens,
      type,
      settings.memory_tokens,
      settings.notes_context_tokens,
      settings.chat_suffix,
      settings.chat_prefix,
      settings.chat_timeout);
    // OpenAI's o-series takes no system message. Match the digit too: a bare
    // 'o' prefix also caught custom model IDs like olmo, orca and openhermes,
    // silently dropping the system prompt for anything served under one.
    if (!/^o\d/.test(this.id)) {
      this.base_chat = [{role: 'system', content: settings.chat_system_message}];
    }
    if ((settings.model === 'openai-custom') && (settings.chat_openai_endpoint.length > 0)) {
      this.endpoint = settings.chat_openai_endpoint;
    }

    // model params
    // GPT-6 presets use provider defaults. Explicit sampling controls can fail the request.
    if (settings.model.startsWith('gpt-6')) {
      this.temperature = null;
      this.top_p = null;
    } else if (model_id.startsWith('gpt-5')) {
      this.temperature = 1
      this.top_p = null
    } else {
      this.temperature = settings.temperature;
      this.top_p = settings.top_p;
    }
    this.frequency_penalty = settings.frequency_penalty;
    this.presence_penalty = settings.presence_penalty;

    // rate limiting
    this.requests_per_second = 10;
    this.last_request_time = 0;
  }

  async _load_model() {
    this.api_key = await joplin.settings.value('openai_api_key');
    if (!this.api_key) {
      joplin.views.dialogs.showMessageBox('Please specify a valid OpenAI API key in the settings');
      this.model = null;
      return;
    }
    this.model = this.id;  // anything other than null

    if (COMM_TEST_ON_LOAD) {
      try {
        const vec = await this.complete(test_prompt);
      } catch (e) {
        const errorMessage = e instanceof Error ? e.message : String(e);
        console.error(`OpenAIGeneration failed to load: ${errorMessage}`);
        await joplin.views.dialogs.showMessageBox(
          `Error: OpenAI generation model failed to load. ${truncateErrorForDialog(errorMessage)}`
        );
        this.model = null;
      }
    }
  }

  async _chat(prompt: ChatEntry[], abortSignal?: AbortSignal): Promise<string> {
    return openai.query_chat(prompt, this.api_key, this.id,
      undefined, this.temperature, this.top_p, this.frequency_penalty,
      this.presence_penalty, this.endpoint, abortSignal);
  }

  async _complete(prompt: string, abortSignal?: AbortSignal): Promise<string> {
    if (this.type == 'chat') {
      return this._chat([...this.base_chat, {role: 'user', content: prompt}], abortSignal);
    }
    // An oversized prompt self-heals via query_completion's reduce-and-retry.
    return await openai.query_completion(prompt, this.api_key, this.id,
      COMPLETION_MAX_TOKENS,
      this.temperature, this.top_p, this.frequency_penalty, this.presence_penalty,
      this.endpoint, abortSignal);
  }
}

export class AnthropicGeneration extends OpenAIGeneration {
  constructor(settings: JarvisSettings) {
    super(settings);
    if (this.endpoint == null) {
      this.endpoint = 'https://api.anthropic.com/v1/chat/completions';
    }

    // Anthropic models are always chat models
    this.type = 'chat';

    // Claude returns a 400 for any non-default temperature, top_p or top_k on
    // the current models - Opus 5, Sonnet 5, Opus 4.7 and later - on every
    // request, whether or not thinking is used. No value means "the default";
    // only omitting the field does. Older Claude models are happy with the
    // defaults too, so sending neither is correct for everything reachable
    // here, and needs no per-version list to stay correct.
    this.temperature = null;
    this.top_p = null;

    // Rate limiting for Anthropic API
    this.requests_per_second = 10;
    this.last_request_time = 0;
  }

  async _load_model() {
    this.api_key = await joplin.settings.value('anthropic_api_key');
    if (!this.api_key) {
      joplin.views.dialogs.showMessageBox('Please specify a valid Anthropic API key in the settings');
      this.model = null;
      return;
    }
    this.model = this.id;  // anything other than null
    if (COMM_TEST_ON_LOAD) {
      try {
        const response = await this.complete(test_prompt);
      } catch (e) {
        const errorMessage = e instanceof Error ? e.message : String(e);
        console.error(`AnthropicGeneration failed to load: ${errorMessage}`);
        await joplin.views.dialogs.showMessageBox(
          `Error: Anthropic generation model failed to load. ${truncateErrorForDialog(errorMessage)}`
        );
        this.model = null;
      }
    }
  }
}

export class GeminiGeneration extends TextGenerationModel {
  // model
  private api_key: string = null;
  public temperature: number = 0.5;
  public top_p: number = 1;

  constructor(settings: JarvisSettings) {
    let type = 'chat';
    super(settings.model,
      settings.max_tokens,
      type,
      settings.memory_tokens,
      settings.notes_context_tokens,
      settings.chat_suffix,
      settings.chat_prefix,
      settings.chat_timeout);
    this.base_chat = [{role: 'system', content: settings.chat_system_message}];

    // model params
    this.temperature = settings.temperature / 2;
    this.top_p = settings.top_p;

    // rate limiting
    this.requests_per_second = 10;
    this.last_request_time = 0;
  }

  async _load_model() {
    this.api_key = await joplin.settings.value('google_api_key');
    if (!this.api_key) {
      joplin.views.dialogs.showMessageBox('Please specify a valid Google AI API key in the settings');
      this.model = null;
      return;
    }

    this.model = new GoogleGenAI({apiKey: this.api_key});
    console.log(this.id);

    if (COMM_TEST_ON_LOAD) {
      try {
        const vec = await this._complete(test_prompt);
      } catch (e) {
          const errorMessage = e instanceof Error ? e.message : String(e);
          console.error(`GeminiGeneration failed to load: ${errorMessage}`);
          await joplin.views.dialogs.showMessageBox(
            `Error: Gemini generation model failed to load. ${truncateErrorForDialog(errorMessage)}`
          );
          this.model = null;
      }
    }
  }

  async _chat(prompt: ChatEntry[]): Promise<string> {
    return google.query_chat(
      this.model, this.id, prompt, this.temperature, this.top_p);
  }

  async _complete(prompt: string): Promise<string> {
    return google.query_completion(
      this.model, this.id, prompt, this.temperature, this.top_p);
  }
}

export class JoplinAIGeneration extends TextGenerationModel {
  constructor(settings: JarvisSettings) {
    super('Joplin AI',
      settings.max_tokens,
      'chat',
      settings.memory_tokens,
      settings.notes_context_tokens,
      settings.chat_suffix,
      settings.chat_prefix,
      settings.chat_timeout);
    this.base_chat = [{role: 'system', content: settings.chat_system_message}];

    // Joplin's ChatOptions.temperature is on a 0-1 scale; settings.temperature
    // is already the 0-2 value (raw 0-20 slider divided by 10 at load).
    this.temperature = settings.temperature / 2;

    // rate limiting
    this.requests_per_second = 10;
    this.last_request_time = 0;
  }

  async _load_model() {
    // The provider and API key live in Joplin's own settings, so there is
    // nothing to load or validate here beyond the API being present. Config
    // errors (AI disabled, remote not allowed, missing key) only surface on
    // the first chat() call and are handled in joplinAI.query_chat.
    if (!(await joplinAI.isAvailable())) {
      joplin.views.dialogs.showMessageBox(
        'Joplin AI is not available. It requires Joplin 3.7 or newer (desktop) ' +
        'with AI enabled in Settings → AI. See the Jarvis guide for details.');
      this.model = null;
      return;
    }
    this.model = 'Joplin AI';  // truthy sentinel; the active model is chosen in Joplin
    console.log(this.id);
  }

  async _chat(prompt: ChatEntry[]): Promise<string> {
    return joplinAI.query_chat(prompt, this.temperature);
  }

  async _complete(prompt: string): Promise<string> {
    // Joplin AI is always a chat model, so route completions (annotate, ask,
    // autocomplete, research, query decomposition) through the chat path,
    // mirroring OpenAIGeneration. Without this the base _complete throws
    // 'Not implemented' for every non-chat command.
    return this._chat([...this.base_chat, {role: 'user', content: prompt}]);
  }
}

export class NoOpGeneration extends TextGenerationModel {
  constructor(settings: JarvisSettings) {
    super('None',
      settings.max_tokens || 4096,
      'chat',
      settings.memory_tokens || 2048,
      settings.notes_context_tokens || 2048,
      settings.chat_suffix || '\n\nUser: ',
      settings.chat_prefix || '\n\nJarvis: ',
      settings.chat_timeout || 60);
    this.base_chat = [{role: 'system', content: settings.chat_system_message || ''}];
    this.online = false;
    
    // rate limiting - set to high values since we're not making real requests
    this.requests_per_second = 1000;
    this.last_request_time = 0;
  }

  async _load_model() {
    // Keep model as null to indicate no real model is loaded
    this.model = null;
    console.log('NoOpGeneration: Model disabled');
  }

  async _chat(prompt: ChatEntry[]): Promise<string> {
    return 'Generation disabled. Select a chat model in Jarvis settings to get responses.';
  }

  async _complete(prompt: string): Promise<string> {
    return 'Generation disabled. Select a chat model in Jarvis settings to get responses.';
  }
}

export class NoOpEmbedding extends TextEmbeddingModel {
  constructor() {
    super();
    this.id = 'none';
    this.version = 'none-1.0';
    this.online = false;
    this.model = null;  // null so existing guards (model === null) work
    this.disableModelLoad = true;
    this.disableDbLoad = true;
  }

  // NoOpEmbedding ignores platform context - flags are already set in constructor
  public configurePlatform(_context: EmbeddingPlatformContext): void {
    // Do nothing - NoOpEmbedding always skips model and db loading
  }

  // Override to skip the null check in parent class
  async embed(): Promise<Float32Array> {
    return new Float32Array(1);
  }
}
