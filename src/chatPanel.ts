import joplin from 'api';
import MarkdownIt from 'markdown-it';
import type { TextEmbeddingModel, TextGenerationModel, ModelCallOptions } from './models/models';
import type { JarvisSettings } from './ux/settings';
import { chat_with_note_panel, chat_with_notes_panel, format_as_note_chat, type PanelChatMessage } from './commands/chat';
import { confirm_destination, destinationChanged, read_destination } from './notes/destinationPrivacy';
import { clearObjectReferences } from './utils';

const md = new MarkdownIt({ linkify: true, breaks: true });

const renderInlineImage = md.renderer.rules.image;

// A linked image already has a click target. Keep its label inside that link.
md.core.ruler.after('inline', 'mark_linked_images', state => {
  for (const block of state.tokens) {
    let inLink = false;
    for (const token of block.children ?? []) {
      if (token.type === 'link_open') inLink = true;
      if (token.type === 'link_close') inLink = false;
      if (inLink && token.type === 'image') token.meta = { ...token.meta, inLink };
    }
  }
});

/** Only inline Joplin resources and embedded raster images can load while reading a reply. */
md.renderer.rules.image = (tokens, index, options, env, renderer) => {
  const token = tokens[index];
  const src = token.attrGet('src') ?? '';
  if (/^:\/[a-f0-9]{32}$/i.test(src) || /^data:image\/(?:png|jpeg|gif|webp);/i.test(src)) {
    return renderInlineImage(tokens, index, options, env, renderer);
  }

  const label = md.utils.escapeHtml(renderer.renderInlineAsText(token.children ?? [], options, env) || 'Image');
  if (token.meta?.inLink) return label;
  const href = src.startsWith('//') ? 'https:' + src : src;
  return /^https?:\/\//i.test(href)
    ? `<a href="${md.utils.escapeHtml(href)}">${label}</a>`
    : label;
};

type ChatPanelContext = {
  model_embed: TextEmbeddingModel;
  model_gen: TextGenerationModel;
  settings: JarvisSettings;
};

function sanitize_history(history: unknown): PanelChatMessage[] {
  if (!Array.isArray(history)) {
    return [];
  }

  return history
    .filter((entry) => entry && typeof entry === 'object')
    .map((entry: any) => {
      const role: PanelChatMessage['role'] = entry.role === 'assistant' ? 'assistant' : 'user';
      return {
        role,
        content: typeof entry.content === 'string' ? entry.content : '',
      };
    })
    .filter((entry) => entry.content.trim().length > 0);
}


async function resolve_parent_notebook_id(): Promise<string> {
  const selected_note = await joplin.workspace.selectedNote();
  try {
    if (selected_note?.parent_id) {
      return selected_note.parent_id;
    }
  } finally {
    clearObjectReferences(selected_note);
  }

  const selected_folder = await joplin.workspace.selectedFolder();
  if (selected_folder?.id) {
    return selected_folder.id;
  }

  const folder_page: any = await joplin.data.get(['folders'], { fields: ['id'], limit: 1 });
  if (folder_page?.items?.length > 0 && folder_page.items[0]?.id) {
    return folder_page.items[0].id;
  }

  throw new Error('No target notebook is available to save this chat.');
}

type CachedMessage = { role: 'user' | 'assistant'; content: string; html?: string };

/** Build cache entries from frontend history, rendering markdown for all messages. */
function cache_history(history: {role: string; content: string}[]): CachedMessage[] {
  return history.map(m => ({
    role: m.role as 'user' | 'assistant',
    content: m.content,
    html: md.render(m.content),
  }));
}

/** Drop a failed turn from the cache, mirroring the webview's
 *  rollbackFailedTurn. The cache is written before the model is called, so a
 *  turn that fails would otherwise outlive the frontend's own rollback and
 *  reappear the next time the panel re-mounts and restores from it.
 *
 *  Only call this where the cache write for the failed turn has already
 *  happened. The other error paths that return `error: true` - the
 *  model-not-initialised checks, and the wrapper around the whole handler -
 *  run before that write, so the cache still holds the last completed
 *  exchange and there is nothing to undo. */
function rollback_cached_turn(): void {
  const last = panelCache.history[panelCache.history.length - 1];
  if (last?.role === 'user') {
    panelCache.history.pop();
  }
}

/** Roll a failed turn back and shape its response.
 *
 *  A turn the user stopped is not a failure to report as one, so it gets its
 *  own text and skips the "Chat failed" prefix. `prefix` is off for note mode,
 *  whose errors are already written for the user ("Open a note to chat
 *  about it"). */
function fail_turn(error: unknown, abortSignal?: AbortSignal, prefix: boolean = true) {
  rollback_cached_turn();
  if (abortSignal?.aborted) {
    return { type: 'response', error: true, text: 'Stopped.' };
  }
  const msg = error instanceof Error ? error.message : 'Unknown error';
  return { type: 'response', error: true, text: prefix ? `Chat failed: ${msg}` : msg };
}

function local_timestamp(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ` +
    `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

type ChatMode = 'chat' | 'note' | 'collection';

const panelCache: {
  history: CachedMessage[];
  chatMode: ChatMode;
  draft: string;
  save: { noteId?: string; approval?: string; pending?: boolean };
  createdAt: string;
} = {
  history: [],
  chatMode: 'collection',
  draft: '',
  save: {},
  createdAt: '',
};

/** The request the panel is currently serving, if any.
 *
 *  Joplin does not serialise panel onMessage handlers - each message is
 *  dispatched independently and runs while an earlier handler is still
 *  awaiting - so two chat requests can interleave. Both assign panelCache.history
 *  on entry and push their reply on exit, which leaves the cache reflecting
 *  whichever finished last. One request at a time keeps the cache
 *  single-writer.
 *
 *  The realistic trigger is a panel re-mount rather than a fast second click:
 *  the fresh webview has no idea a request is in flight, so its own
 *  requestInFlight guard is clear.
 *
 *  Holding the controller rather than a flag is what lets cancelChat reach the
 *  running request. Aborting rejects the model wrapper, which unlocks the panel
 *  and leaves panelCache consistent. The OpenAI-compatible providers (Ollama
 *  and Anthropic chat included) pass the signal into their fetch, so the HTTP
 *  request is cancelled too. The Gemini, Hugging Face and Joplin AI paths go
 *  through SDKs that take no signal, and a retrieval scan already running in
 *  find_nearest_notes has no yield point to abort at, so those carry on after
 *  a Stop even though the panel is already free. */
let in_flight: AbortController | null = null;

/** Message types that run a model request, and so contend for panelCache. */
const CHAT_MESSAGES = new Set(['chatWithNotes', 'chat', 'chatWithNote']);

export async function initialize_chat_panel(get_context: () => ChatPanelContext): Promise<string> {
  const panel = await joplin.views.panels.create('jarvis_chat_panel');
  await joplin.views.panels.addScript(panel, 'chatPanel.css');
  await joplin.views.panels.addScript(panel, 'chatPanelWebview.js');
  await joplin.views.panels.setHtml(panel, `
  <div class="jarvis-chat-panel">
<div id="chat-log" class="jarvis-chat-log" aria-live="polite"></div>
    <div class="jarvis-chat-input-wrap">
      <span id="chat-mode" class="jarvis-chat-mode" title="Switch mode (Shift+Tab)">Collection</span>
      <textarea id="chat-input" class="jarvis-chat-input" placeholder="Ask Jarvis about your notes..." rows="2"></textarea>
    </div>
    <div class="jarvis-chat-actions">
      <button id="chat-send" type="button">Send</button>
      <button id="chat-save" type="button">Save</button>
      <button id="chat-new" type="button">New Chat</button>
    </div>
  </div>
  `);

  const handle_panel_message = async (message: any, abortSignal?: AbortSignal) => {
    // the panel reports a timeout in the chat log, so the model must not raise
    // its own retry dialog: an app-modal from a plugin process lands away from
    // where the user is looking, and its retry recursion has no cap
    const model_opts: ModelCallOptions = { abortSignal, interactive: false };
    if (!message || typeof message !== 'object') {
      return { type: 'response', text: 'Invalid panel message.' };
    }

    if (message.type === 'initPanel') {
      return {
        type: 'restore',
        history: panelCache.history,
        chatMode: panelCache.chatMode,
        draft: panelCache.draft || '',
        platform: get_context().settings.notes_device_platform || 'desktop',
      };
    }

    if (message.type === 'newChat') {
      panelCache.history = [];
      panelCache.draft = '';
      panelCache.save = {};
      panelCache.createdAt = '';
      return { type: 'ack' };
    }

    if (message.type === 'modeChange') {
      if (message.chatMode === 'chat' || message.chatMode === 'note' || message.chatMode === 'collection') {
        panelCache.chatMode = message.chatMode;
      }
      return { type: 'ack' };
    }

    if (message.type === 'draftChange') {
      panelCache.draft = typeof message.draft === 'string' ? message.draft : '';
      return { type: 'ack' };
    }

    if (message.type === 'chatWithNotes') {
      const prompt = typeof message.prompt === 'string' ? message.prompt.trim() : '';
      if (!prompt) {
        return { type: 'response', text: 'Please enter a prompt.' };
      }

      const runtime = get_context();
      if (runtime.model_gen?.model === null && typeof runtime.model_gen?.initialize === 'function') {
        await runtime.model_gen.initialize();
      }
      if (runtime.model_embed?.model === null && typeof runtime.model_embed?.initialize === 'function') {
        await runtime.model_embed.initialize();
      }
      if (!runtime.model_gen?.model || !runtime.model_embed?.model) {
        return { type: 'response', error: true, text: 'Jarvis models are not initialized yet. Please try again in a moment.' };
      }

      try {
        const history = sanitize_history(message.history);
        panelCache.history = cache_history(history);
        if (!panelCache.createdAt) panelCache.createdAt = local_timestamp(new Date());
        const text = await chat_with_notes_panel(
          prompt,
          history,
          runtime.model_embed,
          runtime.model_gen,
          runtime.settings,
          model_opts,
        );
        const html = md.render(text);
        panelCache.history.push({ role: 'assistant', content: text, html });
        return { type: 'response', text, html };
      } catch (error) {
        return fail_turn(error, abortSignal);
      }
    }

    if (message.type === 'chat') {
      const prompt = typeof message.prompt === 'string' ? message.prompt.trim() : '';
      if (!prompt) {
        return { type: 'response', text: 'Please enter a prompt.' };
      }

      const runtime = get_context();
      if (runtime.model_gen?.model === null && typeof runtime.model_gen?.initialize === 'function') {
        await runtime.model_gen.initialize();
      }
      if (!runtime.model_gen?.model) {
        return { type: 'response', error: true, text: 'Jarvis model is not initialised yet. Please try again in a moment.' };
      }

      try {
        const history = sanitize_history(message.history);
        panelCache.history = cache_history(history);
        if (!panelCache.createdAt) panelCache.createdAt = local_timestamp(new Date());
        const full_prompt = format_as_note_chat(history, runtime.settings);

        const text = runtime.model_gen.clean_completion(await runtime.model_gen.chat(full_prompt, false, model_opts));
        const html = md.render(text);
        panelCache.history.push({ role: 'assistant', content: text, html });
        return { type: 'response', text, html };
      } catch (error) {
        return fail_turn(error, abortSignal);
      }
    }

    if (message.type === 'chatWithNote') {
      const prompt = typeof message.prompt === 'string' ? message.prompt.trim() : '';
      if (!prompt) {
        return { type: 'response', text: 'Please enter a prompt.' };
      }

      const runtime = get_context();
      if (runtime.model_gen?.model === null && typeof runtime.model_gen?.initialize === 'function') {
        await runtime.model_gen.initialize();
      }
      if (!runtime.model_gen?.model) {
        return { type: 'response', error: true, text: 'Jarvis model is not initialised yet. Please try again in a moment.' };
      }

      try {
        const history = sanitize_history(message.history);
        panelCache.history = cache_history(history);
        if (!panelCache.createdAt) panelCache.createdAt = local_timestamp(new Date());
        const text = await chat_with_note_panel(history, runtime.model_gen, runtime.settings, model_opts);
        const html = md.render(text);
        panelCache.history.push({ role: 'assistant', content: text, html });
        return { type: 'response', text, html };
      } catch (error) {
        return fail_turn(error, abortSignal, false);
      }
    }

    if (message.type === 'savePanelChatToNote') {
      const history = sanitize_history(message.history);
      if (history.length === 0) {
        return { type: 'saved', text: 'Nothing to save yet.' };
      }

      // New chat replaces this object, so a pending save cannot authorise the next conversation.
      const save = panelCache.save;
      if (save.pending) return { type: 'saved', text: 'Save already in progress.' };
      save.pending = true;
      try {
        const title = `Jarvis Chat ${panelCache.createdAt || local_timestamp(new Date())}`;
        const body = format_as_note_chat(history, get_context().settings);
        const route = save.noteId ? 'notes' : 'folders';
        const id = save.noteId || await resolve_parent_notebook_id();
        const destination = await read_destination(route, id);
        if (save !== panelCache.save) throw new Error(destinationChanged);
        if (save.approval !== destination.key) save.approval = undefined;
        if (destination.shared && !save.approval) {
          const allowed = await confirm_destination(destination,
            'Allow this conversation to be saved and updated here?');
          if (!allowed) return { type: 'saved', text: 'Save cancelled.' };
          if (!save.noteId && await resolve_parent_notebook_id() !== id) throw new Error(destinationChanged);
          if ((await read_destination(route, id)).key !== destination.key || save !== panelCache.save) {
            throw new Error(destinationChanged);
          }
        }

        if (save.noteId) {
          await joplin.data.put(['notes', id], null, { body });
          if (destination.shared) save.approval = destination.key;
          return { type: 'saved', text: `Updated note: ${destination.title}` };
        }

        const note = await joplin.data.post(['notes'], null, { title, body, parent_id: id });
        save.noteId = note.id;
        if (destination.shared) {
          // The save succeeded. If we cannot bind its approval, ask again on the next update.
          const created = await read_destination('notes', note.id).catch(() => null);
          if (created?.inheritedKey === destination.key) save.approval = created.key;
        }
        return { type: 'saved', text: `Saved to note: ${note.title}` };
      } catch (error) {
        const msg = error instanceof Error ? error.message : 'Unknown error';
        return { type: 'saved', text: `Save failed: ${msg}` };
      } finally {
        save.pending = false;
      }
    }

    if (message.type === 'openNote') {
      const href = typeof message.href === 'string' ? message.href.trim() : '';
      if (href) {
        // Dismiss plugin panels first (required for web/mobile to allow note opening)
        try {
          await joplin.commands.execute('dismissPluginPanels');
        } catch {
          // Ignore errors (not on mobile/web, or old version)
        }
        await joplin.commands.execute('openItem', href);
      }
      return { type: 'ack' };
    }

    return { type: 'response', text: 'Unsupported panel message type.' };
  };

  // A rejected handler leaves the webview's postMessage promise unsettled, so
  // the panel would stay disabled with nothing left to wait for. Model
  // initialisation and openItem can both throw outside the per-message
  // try/catch blocks, so every failure has to come back as a response.
  await joplin.views.panels.onMessage(panel, async (message: any) => {
    // cancelChat has to be answered while a chat handler is still awaiting, so
    // it is handled before the in-flight guard rather than inside it
    if (message?.type === 'cancelChat') {
      in_flight?.abort();
      return { type: 'ack' };
    }

    const is_chat = CHAT_MESSAGES.has(message?.type);
    let controller: AbortController | null = null;
    if (is_chat) {
      if (in_flight) {
        return { type: 'response', error: true, text: 'Jarvis is still working on the previous request. Press Stop to cancel it.' };
      }
      controller = new AbortController();
      in_flight = controller;
    }
    try {
      return await handle_panel_message(message, controller?.signal);
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Unknown error';
      return { type: 'response', error: true, text: `Jarvis panel error: ${msg}` };
    } finally {
      // clears on every path, including a throw that escaped the per-message
      // handler, so a failed turn can't leave the panel refusing every request
      if (in_flight === controller) { in_flight = null; }
    }
  });

  return panel;
}
