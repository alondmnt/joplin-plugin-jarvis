import joplin from 'api';
import { TextEmbeddingModel, TextGenerationModel, type ModelCallOptions } from '../models/models';
import { BlockEmbedding, NoteEmbedding, extract_blocks_links, extract_blocks_text, find_nearest_notes, get_next_blocks, get_prev_blocks, corpusCaches, userDataStore } from '../notes/embeddings';
import { read_user_data_embeddings } from '../notes/userDataReader';
import { update_panel } from '../ux/panel';
import { get_settings, JarvisSettings, ref_notes_prefix, search_notes_cmd, user_notes_cmd, context_cmd, notcontext_cmd } from '../ux/settings';
import { split_by_tokens, escape_regex, preprocess_query, clearObjectReferences, stripJarvisBlocks, neutralize_chat_fences } from '../utils';
import { decompose_query } from '../notes/queryDecomposition';
import { keyword_rerank } from '../notes/hybridSearch';
import { get_excluded_note_ids_by_tags, get_current_corpus_note_ids } from '../notes/noteHelpers';
import { maxsim_search } from '../notes/searchOrchestration';
import { confirm_destination, destinationChanged, read_destination } from '../notes/destinationPrivacy';
import { getLogger } from '../utils/logger';

const log = getLogger();

export type PanelChatMessage = {
  role: 'user' | 'assistant';
  content: string;
};

const changedNoteChatError = 'The selected note changed while Chat with your notes was running. Please try again.';

type EditorSelection = { id: string; approval?: string; confirming?: boolean };
let selection: EditorSelection = { id: '' };

/** A new object invalidates pending turns even after switching away and back. */
export function on_editor_selection(ids: string[]): void {
  if (ids.length !== 1 || ids[0] !== selection.id) selection = { id: ids.length === 1 ? ids[0] : '' };
}

type EditorTarget = { selection: EditorSelection; key?: string };

/** Confirm only explicit writes. A preview cannot grant permission to write. */
export async function begin_editor_chat(preview: boolean): Promise<EditorTarget | null> {
  const ids = await joplin.workspace.selectedNoteIds();
  on_editor_selection(ids);
  if (!selection.id) throw new Error('Select one note before using chat.');
  const current = selection;
  if (preview) return { selection: current };

  // Reserve this selection before reading metadata so overlapping commands cannot both proceed.
  if (current.confirming) return null;
  current.confirming = true;
  try {
    const destination = await read_destination('notes', current.id);
    if (selection !== current) throw new Error(changedNoteChatError);
    if (current.approval !== destination.key) current.approval = undefined;
    if (destination.shared && !current.approval) {
      const allowed = await confirm_destination(destination,
        'Allow Chat with your notes to write responses here until you switch notes?');
      if (!allowed) return null;
      if (selection !== current) throw new Error(changedNoteChatError);
      current.approval = destination.key;
    }
    return { selection: current, key: destination.key };
  } finally {
    current.confirming = false;
  }
}

/** Check selection and live sharing again after the dialog and at each write. */
async function get_editor_note(target: EditorTarget): Promise<any> {
  const note = await joplin.workspace.selectedNote();
  if (!note?.id) {
    clearObjectReferences(note);
    throw new Error('No note selected. Please open a note before using chat.');
  }

  try {
    if (selection !== target.selection || note.id !== selection.id) {
      throw new Error(changedNoteChatError);
    }
    if (target.key) {
      const destination = await read_destination('notes', note.id);
      if (target.key !== destination.key || (destination.shared && target.selection.approval !== target.key)) {
        target.selection.approval = undefined;
        throw new Error(destinationChanged);
      }
    }
    const selectedIds = await joplin.workspace.selectedNoteIds();
    if (selection !== target.selection || selectedIds.length !== 1 || selectedIds[0] !== note.id) {
      throw new Error(changedNoteChatError);
    }
    return note;
  } catch (error) {
    clearObjectReferences(note);
    throw error;
  }
}

/** Format panel chat history as note-style conversation text, using the same
 *  role prefixes (chat_prefix / chat_suffix) that the editor chat embeds in
 *  note bodies. This makes _parse_chat handle panel history identically to
 *  editor conversations. */
export function format_as_note_chat(history: PanelChatMessage[], settings: JarvisSettings): string {
  return history.map((msg, i) => {
    const prefix = msg.role === 'assistant' ? settings.chat_prefix : settings.chat_suffix;
    // Strip the leading `---` from the very first turn — there's nothing
    // above it to divide, and the empty divider line otherwise feeds into
    // _parse_chat's first_role heuristic on a subsequent round-trip.
    const final_prefix = i === 0 ? prefix.replace(/^\s*---\s*\n/, '\n\n') : prefix;
    return `${final_prefix}${msg.content.trim()}`;
  }).join('');
}


export async function chat_with_jarvis(model_gen: TextGenerationModel) {
  const prompt = await get_chat_prompt(model_gen);

  await replace_selection('\n\nGenerating response...');

  await replace_selection(await model_gen.chat(prompt));
}

export async function chat_with_notes(model_embed: TextEmbeddingModel, model_gen: TextGenerationModel, panel: string, preview: boolean=false) {
  if (model_embed.model === null) { return; }

  const target = await begin_editor_chat(preview);
  if (!target) return;
  const initialNote = await get_editor_note(target);
  try {
    const settings = await get_settings();
    const prompt_text = await read_editor_chat(initialNote);
    if (!preview) { await replace_selection('\n\nGenerating notes response...', target); }

    const result = await run_notes_chat_pipeline(
      prompt_text, model_embed, model_gen, settings, undefined, preview, undefined, target);
    if (!result) {
      if (preview) {
        await update_panel(panel, [], settings, null, 'No notes found.');
      } else {
        await replace_selection(settings.chat_prefix + 'No notes found. Perhaps try to rephrase your question, or start a new chat note for fresh context.' + settings.chat_suffix, target);
      }
      return;
    }

    if (!preview) {
      await replace_selection(
        result.completion.replace(model_gen.user_prefix, `\n\n${result.note_links}${model_gen.user_prefix}`),
        target,
      );
    }
    result.nearest[0].embeddings = result.selected_embd
    await update_panel(panel, result.nearest, settings);
  } finally {
    clearObjectReferences(initialNote);
  }
}

export async function chat_with_notes_panel(
  prompt_text: string,
  history: PanelChatMessage[],
  model_embed: TextEmbeddingModel,
  model_gen: TextGenerationModel,
  settings: JarvisSettings,
  opts?: ModelCallOptions,
): Promise<string> {
  const result = await run_notes_chat_pipeline(prompt_text, model_embed, model_gen, settings, history, false, opts);
  if (!result) {
    return 'No notes found. Perhaps try to rephrase your question, or start a new chat note for fresh context.';
  }

  const completion = model_gen.clean_completion(result.completion);

  return `${completion}\n\n${result.note_links}`.trim();
}

/** Panel chat scoped to the currently open note. The conversation is placed
 *  first and unfenced so _parse_chat reads it as real turns (it opens with a
 *  `**User:**` marker, so the note can't be misread as a prior assistant turn),
 *  then the note body is appended as fenced `Current Joplin note` context that
 *  lands on the final user turn. This mirrors the collection-mode shape in
 *  run_notes_chat_pipeline, which local instruction-following models (e.g.
 *  Ollama llama3.2:3b) reliably treat as document context rather than as prior
 *  assistant history. Each reply is tagged with a clickable link to the note.
 *
 *  The note and the conversation are each bounded by their own token budget
 *  (context_tokens vs memory_tokens) so they don't compete for space, and the
 *  `===` fences are assembled after truncation so trimming can never drop a
 *  fence marker. Every dynamic value placed between the `===` fences (the
 *  conversation, note title and note body) is run through neutralize_chat_fences
 *  so a bare `===` in note content can't flip the parser's global fence parity
 *  and re-expose the note to role-parsing. */
export async function chat_with_note_panel(
  history: PanelChatMessage[],
  model_gen: TextGenerationModel,
  settings: JarvisSettings,
  opts?: ModelCallOptions,
): Promise<string> {
  const note = await joplin.workspace.selectedNote();
  if (!note) {
    throw new Error('Open a note to chat about it, or switch mode with Shift+Tab.');
  }
  try {
    const title = note.title || 'Untitled';
    // bound the note by its own context budget (keeping the top when trimming)
    // so it never competes with the conversation for memory_tokens; neutralise
    // bare `===` lines so the note body can't flip the context fence's parity
    const note_chunks = split_by_tokens(
      [neutralize_chat_fences(stripJarvisBlocks(note.body ?? ''))], model_gen, model_gen.context_tokens, 'first',
    );
    const note_body = note_chunks[0].join(' ');
    // split_by_tokens returns every chunk it made, so more than one means the
    // note did not fit. Say so inside the fence: the heading claims to be the
    // note, and a model given the opening third of a document under that
    // heading will answer about the rest with the same confidence.
    const note_cut = note_chunks.length > 1
      ? '\n\n[This note was truncated to fit the context budget. The text above is only its beginning - raise "Notes: Context tokens" in the settings to include more.]'
      : '';
    // conversation first and unfenced: it opens with a `**User:**` marker, so
    // _parse_chat reads it as real turns rather than triggering the first_role
    // heuristic that misattributed the note as an assistant turn. neutralise
    // bare `===` lines too: _parse_chat's fence state is global, so a divider in
    // a conversation message would otherwise flip parity before the note's fence
    const chat_block = split_by_tokens(
      [neutralize_chat_fences(format_as_note_chat(history, settings))], model_gen, model_gen.memory_tokens, 'last',
    )[0].join(' ');
    // assemble the `===` fences after truncation so a trim can't drop a fence;
    // the fenced note lands on the final user turn as explicit document context
    const composed = `${chat_block}
===
End of conversation
===

Current Joplin note
===
Title: ${neutralize_chat_fences(title)}

${note_body}${note_cut}
===

Instructions
===
Use the Current Joplin note above as context. If the user asks you to summarise or answer questions about this note, use that note directly. Do not ask the user for a URL or to paste the note text. If the note is marked as truncated, say so when the answer depends on the part you cannot see.
===`;
    const completion = model_gen.clean_completion(await model_gen.chat(composed, false, opts));
    return `${completion}\n\n[${title}](:/${note.id})`;
  } finally {
    clearObjectReferences(note);
  }
}

type NotesChatPipelineResult = {
  completion: string;
  note_links: string;
  nearest: NoteEmbedding[];
  selected_embd: BlockEmbedding[];
};

async function run_notes_chat_pipeline(
  prompt_text: string,
  model_embed: TextEmbeddingModel,
  model_gen: TextGenerationModel,
  settings: JarvisSettings,
  history?: PanelChatMessage[],
  preview: boolean = false,
  opts?: ModelCallOptions,
  editorTarget?: EditorTarget,
): Promise<NotesChatPipelineResult | null> {
  if (model_embed.model === null) {
    return null;
  }

  const safe_history = (history ?? []).filter((msg) =>
    (msg.role === 'user' || msg.role === 'assistant')
    && typeof msg.content === 'string'
    && msg.content.trim().length > 0
  );
  let prompt_override_for_retrieval = prompt_text;
  if (safe_history.length > 0 && settings.notes_context_history > 0) {
    const context_slice = safe_history.slice(-settings.notes_context_history);
    prompt_override_for_retrieval = format_as_note_chat(context_slice, settings);
  }

  // the editor command reads the prompt from the note itself, so it requires
  // one; the panel path (history provided) ignores the editor note entirely
  // Phase timing for #92: a collection query is retrieval (which includes the
  // decomposition completion) plus the answer call, and it is not obvious from
  // the outside which dominates on a large corpus. Timed unconditionally - two
  // Date.now() calls - and only logged under debug mode.
  const retrieval_start = Date.now();
  const [prompt, nearest, eligibleIds] = await get_chat_prompt_and_notes(
    model_embed, model_gen, settings, prompt_override_for_retrieval,
    history === undefined ? undefined : prompt_text, opts, editorTarget);
  const retrieval_ms = Date.now() - retrieval_start;
  if (!nearest.length || nearest[0].embeddings.length === 0) {
    return null;
  }

  const [note_text, selected_embd] = await extract_blocks_text(nearest[0].embeddings, model_gen, model_gen.context_tokens, prompt.search ?? '', eligibleIds, settings);
  if (note_text === '') {
    return null;
  }

  const note_links = extract_blocks_links(selected_embd);
  let instruct = "Respond to the user prompt that appears at the top. You are given user notes. Use them as if they are your own knowledge, without decorations such as 'according to my notes'. First, determine which notes are relevant to the prompt, without specifying it in the reply. Then, write your reply to the prompt based on these selected notes. In the text of your answer, always cite related notes in the format [number], e.g. [1], [2]. Do not compile a reference list at the end of the reply. Example: 'This is the answer [1], which also relates to [2]'.";
  if (settings.notes_prompt) {
    instruct = settings.notes_prompt;
  }

  const pipeline_prompt = safe_history.length > 0
    ? format_as_note_chat(safe_history, settings)
    : prompt.prompt;

  if (editorTarget) clearObjectReferences(await get_editor_note(editorTarget));
  const answer_start = Date.now();
  const completion = (await model_gen.chat(`
  ${neutralize_chat_fences(pipeline_prompt)}
  ===
  End of user prompt
  ===

  User Notes
  ===
  ${neutralize_chat_fences(note_text)}
  ===

  Instructions
  ===
  ${neutralize_chat_fences(instruct)}
  ===
  `, preview, opts)) || '';
  if (settings.notes_debug_mode) {
    const answer_ms = Date.now() - answer_start;
    log.info(`[Timing] retrieval ${retrieval_ms}ms + answer ${answer_ms}ms = ${retrieval_ms + answer_ms}ms total`);
  }

  // normalise citation format: [note 1], [Note1], etc. → [1]
  const normalised = completion.replace(/\[note\s*(\d+)\]/gi, '[$1]');

  return {
    completion: normalised,
    note_links,
    nearest,
    selected_embd,
  };
}

/** Parsed directives. A defined note set restricts retrieval, even when empty. */
interface NotesChatPrompt {
  prompt: string;
  search?: string;
  notes?: Set<string>;
  context: string;
  not_context: string[];
  last_user_prompt: string;
}

type ParsedData = { [key: string]: string };
const cmd_block_pattern: RegExp = /```jarvis[\s\S]*?```/gm;

/** Read the complete editor conversation up to the cursor, including inline directives. */
async function read_editor_chat(editorNote?: any): Promise<string> {
  // get cursor position
  const cursor = await joplin.commands.execute('editor.execCommand', {
    name: 'getCursor',
    args: ['from'],
  });
  // get all text up to current cursor
  let prompt = await joplin.commands.execute('editor.execCommand', {
    name: 'getRange',
    args: [{line: 0, ch: 0}, cursor],
  });
  if (typeof prompt !== 'string') {
    // rich text editor
    const note = editorNote ?? await joplin.workspace.selectedNote();
    prompt = note?.body ?? '';
    if (!editorNote) clearObjectReferences(note);
  }

  // remove jarvis blocks (summary, links, command blocks)
  return stripJarvisBlocks(prompt);
}

/** Limit the conversation used as model input to the configured editor memory budget. */
function trim_chat_history(prompt: string, model: TextGenerationModel): string {
  return split_by_tokens([prompt], model, model.memory_tokens, 'last')[0].join(' ');
}

/** Get the bounded prompt for ordinary chat and completion. */
export async function get_chat_prompt(model: TextGenerationModel): Promise<string> {
  return trim_chat_history(await read_editor_chat(), model);
}

/** Parse the chat prompt and retrieve the nearest note chunks for it.
 *  The selected note provides incidental context: its title and tags nudge
 *  the query embedding, its id is excluded from results, and its body is
 *  scanned for global jarvis command blocks. When require_note is false
 *  (panel collection chat), a stub note is used instead, so results do not
 *  depend on whichever note happens to be open in the editor. */
async function get_chat_prompt_and_notes(
  model_embed: TextEmbeddingModel,
  model_gen: TextGenerationModel,
  settings: JarvisSettings,
  source_prompt: string,
  panelPrompt?: string,
  opts?: ModelCallOptions,
  editorTarget?: EditorTarget,
):
    Promise<[NotesChatPrompt, NoteEmbedding[], ReadonlySet<string>]> {
  // the panel collection chat ignores the editor's selected note entirely:
  // the stub keeps the query embedding free of the note's title and tags,
  // lets the open note appear in results, and drops its global jarvis
  // commands (markup_language 1 = markdown)
  const require_note = panelPrompt === undefined;
  let note: any = null;
  if (require_note) {
    if (!editorTarget) throw new Error(changedNoteChatError);
    // Re-read the bound destination immediately before any corpus retrieval.
    note = await get_editor_note(editorTarget);
  }
  if (!note) {
    if (require_note) {
      throw new Error('No note selected. Please open a note before using chat.');
    }
    note = { id: '', title: '', body: '', markup_language: 1 };
  }
  try {
    const history = require_note ? trim_chat_history(source_prompt, model_gen) : source_prompt;
    const scopeTurn = require_note ? editor_user_turn(source_prompt, model_gen) : panelPrompt;
    const prompt = get_notes_prompt(history, note, model_gen, scopeTurn);

    // An absent directive permits a corpus search. An empty explicit scope has no candidates.
    const allowedIds = prompt.notes;
    if (prompt.search) {
      let page = 1;
      while (true) {
        const result = await joplin.data.get(['search'], { query: prompt.search, fields: ['id'], page, limit: 100 });
        for (const item of result.items) allowedIds.add(item.id);
        if (!result.has_more) break;
        page++;
      }
    }
    if (allowedIds?.size === 0) return [prompt, [], new Set<string>()];
    const excludedByTag = await get_excluded_note_ids_by_tags();
    if (allowedIds) settings = { ...settings, notes_min_similarity: 0 };

    // get embeddings
    if (prompt.context && prompt.context.length > 0) {
      // replace current note with user-defined context
      note.body = prompt.context;
    } else {
      // use X last user prompt as context
      const chat = model_gen._parse_chat(prompt.prompt)
        .filter((msg) => msg.role === 'user');
      if (chat.length > 0) {
        note.body = chat.slice(-settings.notes_context_history).map((msg) => msg.content).join('\n');
      }
    }
    if (prompt.not_context.length > 0) {
      // remove from context
      for (const nc of prompt.not_context) {
        if (nc) note.body = note.body.split(nc).join('');
      }
    }
    // LLM query decomposition (when enabled, skip if user set explicit context)
    let nearest: NoteEmbedding[] = [];
    let decomposed = false;
    let eligibleNoteIds: ReadonlySet<string>;
    if (settings.notes_decompose_query && !allowedIds && !prompt.context) {
      const source = prompt.last_user_prompt || note.title || '';
      if (source.length > 0) {
        const decompose_start = Date.now();
        const sub_queries = await decompose_query(source, model_gen, opts);
        if (settings.notes_debug_mode) {
          log.info(`[Timing] decomposition ${Date.now() - decompose_start}ms`);
        }
        if (sub_queries && sub_queries.length > 0) {
          if (settings.notes_debug_mode) {
            log.info(`[Hybrid] decomposed into ${sub_queries.length} sub-queries`);
            for (const sq of sub_queries) {
              log.info(`[Hybrid] sq: "${sq.semantic.slice(0, 60)}" | keywords: [${sq.keywords.join(', ')}]`);
            }
          }

          // embed each sub-query and score via MaxSim. These are sequential
          // round trips and they dominate retrieval once the corpus cache is
          // warm, so they carry the abort: embed() rejects on it, which is what
          // lets Stop land during retrieval rather than at the next model call.
          const embed_start = Date.now();
          const query_embeddings: Float32Array[] = [];
          for (const sq of sub_queries) {
            query_embeddings.push(await model_embed.embed(sq.semantic, 'query', opts?.abortSignal));
          }
          if (settings.notes_debug_mode) {
            log.info(`[Timing] sub-query embedding ${Date.now() - embed_start}ms (${sub_queries.length} queries)`);
          }
          const cache = corpusCaches.get(model_embed.id);
          eligibleNoteIds = await get_current_corpus_note_ids(settings, excludedByTag);
          const scored = maxsim_search(query_embeddings, model_embed.embeddings, cache, note.id, settings,
            id => id !== note.id && eligibleNoteIds.has(id));

          if (scored.length > 0) {
            const keywords = sub_queries
              .map(sq => sq.keywords.filter(k => k.length > 0).join(' '))
              .filter(k => k.length > 0)
              .map(k => k.includes(' ') ? `any:1 ${k}` : k);
            const reranked = await keyword_rerank(scored, keywords, settings);
            nearest = [{id: note.id, title: 'Chat context', embeddings: reranked, similarity: null}];
            decomposed = true;
          }
        }
      }
    }

    // One guard rather than an abort parameter on every step below: the
    // fallback re-runs the whole retrieval, so anything upstream that swallowed
    // an abort would otherwise have the user pay for it a second time.
    if (opts?.abortSignal?.aborted) {
      throw new Error('Chat retrieval cancelled');
    }

    if (!decomposed) {
      // existing path: single find_nearest_notes + optional keyword merge
      nearest = await find_nearest_notes(model_embed.embeddings, note.id, note.markup_language, note.title, note.body, model_embed, settings, { return_grouped_notes: false, excludedByTag, allowedIds, eligibleNoteIds });
      if (nearest.length === 0) {
        nearest.push({id: note.id, title: 'Chat context', embeddings: [], similarity: null});
      }

      // keyword merge (when enabled, without decomposition)
      if (!allowedIds) {
        const keyword_source = prompt.last_user_prompt || note.title || '';
        const keyword_query = preprocess_query(keyword_source).slice(0, 200).trim();
        if (keyword_query.length > 0) {
          nearest[0].embeddings = await keyword_rerank(nearest[0].embeddings, [keyword_query], settings);
        }
      }
    }

    if (nearest.length === 0) {
      nearest.push({id: note.id, title: 'Chat context', embeddings: [], similarity: null});
    }

    // post-processing: attach additional blocks to the nearest ones
    // in userData mode, model_embed.embeddings is empty - load blocks
    // for result notes from userData to enable prev/next/nearest attachment
    let attachment_pool = model_embed.embeddings;
    if (attachment_pool.length === 0 && settings.notes_db_in_user_data &&
        (settings.notes_attach_prev > 0 || settings.notes_attach_next > 0)) {
      const result_note_ids = [...new Set(nearest[0].embeddings.map(b => b.id))];
      if (result_note_ids.length > 0) {
        const loaded = await read_user_data_embeddings({
          store: userDataStore, modelId: model_embed.id, noteIds: result_note_ids,
        });
        attachment_pool = loaded.flatMap(r => r.blocks);
      }
    }

    const eligibleIds = new Set(nearest[0].embeddings.map(block => block.id));
    let attached: Set<string> = new Set();
    let blocks: BlockEmbedding[] = [];
    for (const embd of nearest[0].embeddings) {
      // bid is a concatenation of note id and block line number (e.g. 'note_id:1234')
      const bid = `${embd.id}:${embd.line}`;
      if (attached.has(bid)) {
        continue;
      }
      // TODO: rethink whether we should indeed skip the entire iteration

      if (settings.notes_attach_prev > 0) {
        const prev = await get_prev_blocks(embd, attachment_pool, settings.notes_attach_prev);
        // push in reverse order
        for (let i = prev.length - 1; i >= 0; i--) {
          const bid = `${prev[i].id}:${prev[i].line}`;
          if (attached.has(bid)) { continue; }
          attached.add(bid);
          blocks.push(prev[i]);
        }
      }

      // current block
      attached.add(bid);
      blocks.push(embd);

      if (settings.notes_attach_next > 0) {
        const next = await get_next_blocks(embd, attachment_pool, settings.notes_attach_next);
        for (let i = 0; i < next.length; i++) {
          const bid = `${next[i].id}:${next[i].line}`;
          if (attached.has(bid)) { continue; }
          attached.add(bid);
          blocks.push(next[i]);
        }
      }

    }
    nearest[0].embeddings = blocks.filter(block => eligibleIds.has(block.id));
    return [prompt, nearest, eligibleIds];
  } finally {
    clearObjectReferences(note);
  }
}

/** Remove generated note references before interpreting conversation roles and directives. */
function strip_reference_links(text: string): string {
  return text.replace(/^\[\d+\]:.*$/gm, '').replace(new RegExp('^' + ref_notes_prefix + '.*$', 'gm'), '');
}

/** Find the latest labelled editor turn before truncation or provider-specific role merging. */
function editor_user_turn(text: string, model: TextGenerationModel): string {
  const user = escape_regex(model.user_prefix);
  const assistant = escape_regex(model.model_prefix);
  const userStart = user && new RegExp('^' + user);
  const assistantStart = assistant && new RegExp('^' + assistant);
  const lines = text.split('\n');
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trimStart();
    if (userStart && userStart.test(line)) {
      lines[i] = line.replace(userStart, '').trimStart();
      return lines.slice(i).join('\n');
    }
    if (assistantStart && assistantStart.test(line)) return '';
  }
  return text; // A new editor chat starts with an unlabelled user turn.
}

function get_notes_prompt(prompt: string, note: any, model_gen: TextGenerationModel, scopeTurn: string):
    NotesChatPrompt {
  const commands = get_global_commands(note.body);
  note.body = stripJarvisBlocks(note.body);
  prompt = strip_reference_links(prompt);
  const chat = model_gen._parse_chat(prompt);
  const last = chat[chat.length - 1];
  const last_user_prompt = last?.role === 'user' ? last.content : '';

  // (user input) parse lines that start with {search_notes_prefix}, and strip them from the prompt
  let search = commands[search_notes_cmd.slice(0, -1).toLocaleLowerCase()];  // last search string
  const search_regex = new RegExp('^' + search_notes_cmd + '.*$', 'igm');
  prompt = prompt.replace(search_regex, '');
  let matches = scopeTurn.match(search_regex);
  if (matches !== null) {
    search = matches[matches.length - 1].substring(search_notes_cmd.length).trim();
  };

  // (user input) parse lines that start with {user_notes_prefix}, and strip them from the prompt
  const global_ids = commands[user_notes_cmd.slice(0, -1).toLocaleLowerCase()];
  let note_ids: string[] = []
  if (global_ids) {
     note_ids = global_ids.match(/[a-zA-Z0-9]{32}/g);
  }
  const notes_regex = new RegExp('^' + user_notes_cmd + '.*$', 'igm');
  prompt = prompt.replace(notes_regex, '');
  matches = scopeTurn.match(notes_regex);
  if (matches !== null) {
    // get all note IDs (32 alphanumeric characters)
    note_ids = matches[matches.length - 1].match(/[a-zA-Z0-9]{32}/g);
  }
  const hasScope = matches !== null || global_ids !== undefined || search !== undefined;
  const notes = hasScope ? new Set(note_ids) : undefined;

  // (user input) parse lines that start with {context_cmd}, and strip them from the prompt
  let context = commands[context_cmd.slice(0, -1).toLocaleLowerCase()];  // last context string
  const context_regex = new RegExp('^' + context_cmd + '.*$', 'igm');
  prompt = prompt.replace(context_regex, '');
  matches = last_user_prompt.match(context_regex);
  if (matches !== null) {
    context = matches[matches.length - 1].substring(context_cmd.length).trim();
  }

  // (user input) parse lines that start with {notcontext_cmd}, and strip *only the command* prompt
  let not_context: string[] = [];  // all not_context strings (to be excluded later)
  const remove_cmd = new RegExp('^' + notcontext_cmd, 'igm');
  const get_line = new RegExp('^' + notcontext_cmd + '.*$', 'igm');
  matches = prompt.match(get_line);
  if (matches !== null) {
    matches.forEach((match) => {
      not_context.push(match.substring(notcontext_cmd.length).trim());
    });
  }
  prompt = prompt.replace(remove_cmd, '');
  const last_match = last_user_prompt.match(get_line);
  const global_match = commands[notcontext_cmd.slice(0, -1).toLocaleLowerCase()];
  if ((last_match === null) && global_match) {
    // last user prompt does not contain a not_context command
    // add the global not_context command to the prompt
    prompt += '\n' + global_match;
  }

  return {prompt, search, notes, context, not_context, last_user_prompt};
}

function get_global_commands(text: string): ParsedData {
  // define a regex pattern to match the code block
  const cmd_block_match: RegExpMatchArray | null = text.match(cmd_block_pattern);

  // if no code block is found, return an empty object and the original string
  if (!cmd_block_match) return {};

  const cmd_block: string = cmd_block_match[0];

  // remove the opening and closing tags
  const cleaned_cmd_block: string = cmd_block.replace(/```jarvis|\```/g, '');

  // split into lines
  const lines: string[] = cleaned_cmd_block.split('\n');

  // define an object to store the parsed data
  let parsed_data: ParsedData = {};

  // iterate over each line and parse the key/value pairs
  lines.forEach((line: string) => {
    // Skip if line doesn't contain a colon
    if (!line.includes(':')) return;

    let split_line: string[] = line.split(':');
    if (split_line.length > 1) {
      let key: string = split_line[0].trim().toLowerCase();
      let value: string = split_line.slice(1).join(':').trim();
      parsed_data[key] = value;
    }
  });

  return parsed_data;
}

/** Revalidate each editor write, including the fallback and placeholder clean-up. */
export async function replace_selection(text: string, target?: EditorTarget) {
  if (target && !target.key) throw new Error(destinationChanged);
  if (target) {
    clearObjectReferences(await get_editor_note(target));
  }
  try {
    await joplin.commands.execute('editor.execCommand', {
      name: 'jarvis.replaceSelectionAround',
      args: [text],
    });

    const selectedText = await joplin.commands.execute('selectedText');
    if (typeof selectedText === 'string' && selectedText === text) {
      return;  // successfully replaced using the editor-specific command
    }
  } catch (error) {
    // ignore and fall back to the generic command below
  }
  // fall back to the editor-agnostic command
  if (target) {
    clearObjectReferences(await get_editor_note(target));
  }
  await joplin.commands.execute('replaceSelection', text);

  // wait for 0.5 sec for the note to update
  await new Promise((resolve) => setTimeout(resolve, 500));

  // cleanup note from phrases
  const phrases = [
    '\n\nGenerating response...',
    '\n\nGenerating notes response...',
    '\n\nGenerating auto-completion....'
  ];
  if (!phrases.includes(text)) {
    const note = target
      ? await get_editor_note(target)
      : await joplin.workspace.selectedNote();
    try {
      let newBody = note.body
      for (const phrase of phrases) {
        newBody = newBody.replace(phrase, '');
      }

      await joplin.commands.execute('editor.setText', newBody);
      if (target) {
        clearObjectReferences(await get_editor_note(target));
      }
      await joplin.data.put(['notes', note.id], null, { body: newBody });
    } finally {
      clearObjectReferences(note);
    }
  }
}
