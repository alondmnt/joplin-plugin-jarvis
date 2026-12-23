# [v0.15.2](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.15.2)
*Released on 2026-12-23*

- improved: **Chat with your notes** asks for confirmation before writing to a shared or published note because anyone with access could see information from private notes
  - you can continue the conversation without another prompt until you switch notes or restart Joplin
  - **Preview chat notes context** works without confirmation and leaves the note unchanged
- improved: the **chat panel** asks once per conversation and destination when saving to a shared notebook or updating a shared or published note. Later saves update the same note even if you select another one
  - moving the note or changing its sharing status clears confirmation in both the editor and the chat panel

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.15.0...v0.15.2

---

# [v0.15.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.15.1)
*Released on 2026-12-22 (GitHub only)*

- fixed: **chat with your notes** could write answers based on private notes into a shared note. In the editor, both chat and preview now require a private note in a private notebook. The **chat panel** also checks the note and its parent notebooks before saving or updating a chat
  - Joplin's **Also publish linked notes** can make a note public without marking it as shared. Jarvis can't detect this, so check where you save your chats
- fixed: notes moved to an excluded notebook could still appear in collection chat and search results while their old embeddings remained in the index
- fixed: excluded, deleted or missing notes and conflicts could crowd other results out of **Related Notes**
- fixed: Wikipedia extracts could lose text between `<` and `>` in comparisons. PubMed abstracts and PMC articles could decode the same character reference twice
- fixed: Jarvis could pick up script and style content when converting HTML notes for search and chat
- fixed: Jarvis now uses the server name to decide when to add Azure or Anthropic headers

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.15.0...v0.15.1

---

# [v0.15.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.15.0)
*Released on 2026-12-13*

- improved: upgraded chat models - **OpenAI** (GPT-6 Luna, GPT-6.1 Terra, GPT-6.2 Sol and GPT-6.3 Astra), **Claude** (Haiku, Sonnet and Opus 5.5, Fable 5.2), **Gemini 4** (Hydrogen, Neon and Carbon)
  - the default chat model is now **gpt-6-luna**. If your saved model has left the list, the picker still shows it as `(previously selected)`
- fixed: if you added `jarvis-exclude` or `exclude.from.jarvis` after a note was indexed, its excerpts could still appear in **Related Notes** and **chat with your notes**. Jarvis now checks the current tags before each search
  - indexing could also miss an exclusion tag if its name had different capitalisation, it was beyond the first page of tags, or the tag lookup failed
  - the **Jarvis Database Catalog** now picks up its exclusion tag even if the tag already exists with different capitalisation
- fixed: `Notes:` and `Search:` could fall back to the whole collection when nothing matched. Chat and preview now use only matching indexed notes, and an empty preview clears the previous results
  - in the editor, these directives apply to the current user turn, even when its first lines fall outside the chat memory window
- fixed: punctuation in `Not Context:` text and `Search:` keywords could be read as a regular expression. Both now match literally (a trailing `*` still matches a prefix in an unquoted search term)
- improved: remote images in the **chat panel** open on click. Linked images keep their original destination, and saving the chat preserves the image Markdown
- fixed: note text containing HTML could be rendered as markup in Jarvis panels and dialogs
- improved: research splits oversized PubMed batches so one large record doesn't cost you the other papers. If a PMC full-text response is too large, Jarvis keeps the abstract
- improved: renamed **Chat: Jarvis prefix** and **Chat: User prefix** to **Chat: Assistant role label** and **Chat: User role label** to clarify how Jarvis recognises turns in a chat note
- improved: updated the Markdown, HTML and XML parsers and pinned the release dependencies

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.14.2...v0.15.0

---

# [v0.14.2](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.14.2)
*Released on 2026-09-05T07:39:25Z*

- fixed: make Stop cut the sub-query embeddings during retrieval
- fixed: stop swallowing a cancelled retrieval and paying for it twice
- fixed: cancel in-flight model requests on Stop instead of abandoning the wait
- fixed: make a timeout cancel the request instead of abandoning it

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.14.1...v0.14.2

---

# [v0.14.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.14.1)
*Released on 2026-09-03T14:44:57Z*

- added: let the chat panel stop a running request
- added: log collection chat phase timings under debug mode
- fixed: stop the chat panel timing out before the query finishes ([report](https://discourse.joplinapp.org/t/28316/203))
- fixed: report a panel model timeout in the chat log, not a modal
- fixed: refuse a second panel chat while one is running
- fixed: drop a failed panel turn from the backend cache
- fixed: treat a chat timeout of 0 as disabled, not instant failure
- fixed: always return a panel response so the chat can't hang

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.14.0...v0.14.1

---

# [v0.14.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.14.0)
*Released on 2026-08-27T03:42:10Z*

- improved: upgraded models - **gpt-5.6** (luna, terra, sol), **Claude 5** (Opus, Sonnet), **Gemini 3** (3.7 Flash, 3.5 Flash-Lite)
  - the default chat model is now **gpt-5.6-luna**, replacing gpt-5-mini at a slightly lower price
- improved: **Chat: Max tokens** is now **Research: Max context tokens**, a single ceiling on how much context Jarvis sends. It replaces a built-in table of per-model limits that needed updating with every model release, and that held each model's output limit rather than its context window, so research and annotation used a fraction of what the models accept. It has moved to the **Research** section because that is what it bounds, together with annotation - chat is bounded by **Chat: Memory tokens** and **Notes: Context tokens**
  - if you run a local or custom model, check this setting: Jarvis cannot detect a model's context window, and the new default (200192) is sized for cloud models
- improved: **Notes: Max tokens** is now **Notes: Max block size (tokens)**, and its description says what it costs to change: the block size identifies an index, so a new value re-embeds every note
- improved: sampling settings are left to the model where it rejects them. Claude 5 refuses any non-default temperature or top_p, so Jarvis no longer sends either to Anthropic models
- improved: errors from Google endpoints now show the message instead of raw JSON
- fixed: **Gemini through a custom OpenAI-compatible endpoint** failed with HTTP 400 on every chat. Jarvis sent `frequency_penalty`, which Google's compatibility layer rejects outright ([report](https://discourse.joplinapp.org/t/unable-to-connect-jarvis-to-google-api/50757), [guide](https://github.com/alondmnt/joplin-plugin-jarvis/blob/master/GUIDE.md#chat-with-google-gemini))
- fixed: note title annotation could overwrite your title using an empty note, when the instruction prompt was longer than the context budget
- fixed: chat panel **Note mode** now tells the model when a long note was truncated, instead of passing off the first part as the whole note. **Notes: Context tokens** now goes up to 131072
- fixed: custom models whose ID starts with "o" (olmo, orca, openhermes) silently lost the system message

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.13.4...v0.14.0

---

# [v0.13.4](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.13.4)
*Released on 2026-07-16T13:59:09Z*

- added: **Joplin AI** as a chat provider
  - chats through the model configured in Joplin's own **Settings → AI** so no API key is needed in Jarvis. Desktop-only, and requires Joplin 3.7+ with the AI beta enabled. See the [guide](https://github.com/alondmnt/joplin-plugin-jarvis/blob/master/GUIDE.md#chat-with-joplin-ai).
- fixed: sidebar **Note mode** now passes the open note as explicit context, so local chat models (e.g. Ollama) summarise and answer about it instead of replying that no note was provided
- fixed: a note (or instruction prompt) containing a bare `===` line no longer breaks how the model reads the note as context
- fixed: completion-type custom models no longer fail on long prompts (the response token budget could go negative and be rejected by the API)
- fixed: note title/summary annotation could hang when the prompt exceeded the model's context

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.13.3...v0.13.4

---

# [v0.13.3](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.13.3)
*Released on 2026-06-04T15:13:21Z*

- fixed: panel collection chat no longer depends on the editor's selected note (its title and tags skewed the search query, and it failed with "No note selected" when no note was open)

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.13.2...v0.13.3

---

# [v0.13.2](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.13.2)
*Released on 2026-05-27T00:56:29Z*

- added: **Note mode** in the chat panel which scopes the chat to the currently open note, threaded with the panel's history (equivalent to **Chat with Jarvis** from the end of the note, only from the panel)
    - the mode toggle becomes a 3-state rotation (click or Shift+Tab): **Collection → Note → Chat**
    - each reply is tagged with a clickable link back to the source note; the note tracked updates per turn as you switch notes
    - sending in Note mode with no note open is blocked with an actionable message
- renamed: **Notes** mode → **Collection** mode (RAG over your whole note collection), to distinguish it from the new Note mode

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.13.1...v0.13.2

---

# [v0.13.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.13.1)
*Released on 2026-05-15T01:59:41Z*

- fixed: chat panel rejected by strict templates (e.g. Gemma) — duplicate consecutive user messages after a failed turn
- fixed: empty assistant turn injected by the chat parser when the input begins with a `---` separator (the default chat prefix)
- fixed: failed chat panel sends leaving the user bubble + history out of sync; DOM and history now roll back together and the typed prompt is restored to the input
- fixed: chat panel error responses polluting conversation history sent to the model
- improved: leading `---` divider dropped from saved chats (nothing to divide above the first turn)

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.13.0...v0.13.1

---

# [v0.13.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.13.0)
*Released on 2026-05-04T14:06:57Z*

<img width="286" height="382" alt="jarvis-chat-panel" src="https://github.com/user-attachments/assets/d17fe679-9e51-4f4f-ac29-6ecda1c072e0" />

- graduated: **note properties database** out of experimental (still opt-in)
- added: **chat panel for notes** (#69, by @developerzohaib786)
    - see screenshot
    - added: chat / notes mode toggle in the chat panel (Shift+Tab)
- added: **hybrid retrieval** (semantic + keyword) for chat with your notes (default: on)
- added: **LLM query decomposition** for chat with your notes (default: on)
- added: multi-chunk search for the related notes panel (default: on)
    - returns multiple blocks per note ranked by MaxSim, with keyword reranking on the search box
- added: **inter-plugin API** (#72)
    - other plugins can call `jarvis.api.status` and `jarvis.api.search` to query Jarvis programmatically
    - see `docs/API.md` for the reference
- added: settings: `Chat: Panel visible`, `Notes: Panel visible`, `Notes: Keyword search weight`, `Notes: Keyword search RRF k`, `Notes: LLM query decomposition`, `Notes: Multi-chunk search`
- removed: setting `Notes: Number of nearest blocks to add`
- improved: **reference-style note citations**
- improved: upgraded models list (gpt-5.5, claude-opus-4-7, claude-sonnet-4-6, gemini-embedding-2)
- improved: migrated to the new Google GenAI SDK (closes #64)
- improved: OpenAI-compatible endpoints accept `api-key` auth for Azure-style gateways (#66, by @developerzohaib786)
- improved: removed model communication test on startup (closes #65)
- improved: chat context grouping by note and sorted by original order
- improved: error surfacing
- improved: notes context preview dialog aligned with chat panel style
- fixed: Anthropic models on mobile (opt in to browser access for the WebView)
- fixed: block attachment (prev/next/nearest) inactive in note properties database mode (#71)
- fixed: folder-excluded notes triggered a sync ping-pong in note properties database mode
- fixed: model dropdown labels reordered for readability on small screens
- perf: bulk-fetch settings via `joplin.settings.values()`

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.12.0...v0.13.0

---

# [v0.12.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.12.0)
*Released on 2025-12-15T06:17:36Z*

- added: **mobile support** (#62)
  - all code migrated, and most commands accessible on mobile / web
  - new database based on note properties ([setup guide](https://github.com/alondmnt/joplin-plugin-jarvis/blob/master/MOBILE.md))
    - syncs between devices and backed up with notes
    - more memory efficient with in-memory cache and Q8 quantization
  - device profile setting with platform-aware tuning
- added: model management dialog
  - manage your embedding models: view stats, delete, or switch models
- added: setting: 'None' embedding model option
  - disable embedding features (similar to the existing 'None' chat model option)
- added: setting: toolbar button visibility
  - most commands are now accessible from the toolbar
  - configure which Jarvis toolbar buttons to display (chat, notes, find, edit, autocomplete, annotate)
- added: release notes dialog
- improved: upgraded models list
  - gpt-5.2
  - claude-4.5
- improved: memory management
- improved: decrease package size and plugin loading speed
- improved: truncate long error messages from APIs
- improved: truncate long lines in text blocks during chunking
- improved: strip Jarvis-generated blocks from context in annotations, chat, auto-complete, and embeddings
- improved: skip related notes search for excluded notes
- improved: preserve embeddings for notes in excluded folders
- improved: progress display with stage messages during database updates

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.11.0...v0.12.0

---

# [v0.11.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.11.0)
*Released on 2025-10-09T08:51:56Z*

- added: OCR text indexing (FR #57)
    - you can now chat with your note attachments too
- added: doc/query conditioning (embeddings v3) (FR #52)
    - this is expected to improve semantic search
    - you will be prompted to rebuild your Jarvis database
- added: keep response text selected for accept/reject/regenerate
- added: research: pubmed database paper search
- added: setting: autocomplete prompt
- added: setting: notes embeddings timeout
- improved: upgraded models list
    - gpt-5
    - claude 4.1
    - gemini 2.5
- improved: html note processing
- improved: embeddings error handling: report note ID / title, retry / skip note
- improved: openai error message handling
- improved: research: paper ranking with new settings
- improved: research: prompts and output
- improved: decrease default temperature setting
- fixed: claude-opus support
- fixed: claude max_tokens setting
- chore: move most logs to debug log

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.10.6...v0.11.0

---

# [v0.10.6-alpha](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.10.6)
*Released on 2025-09-19T13:04:11Z*

- improved: embedding error handling
- added: setting: notes_embed_timeout
- package update: google/generative-ai
- chore: move most logs to debug log

---

# [v0.10.5](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.10.5)
*Released on 2025-08-27T13:05:02Z*

- added: 'None' model to disable generation features (#56)
- improved: error handling for JSON responses in OpenAI model queries (#54)

---

# [v0.10.4](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.10.4)
*Released on 2025-07-02T02:33:07Z*

- improved: RTE support for chat / autocomplete (#50)
    - some issues remain with output formatting

---

# [v0.10.3](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.10.3)
*Released on 2025-06-21T01:06:20Z*

- fixed: regression: the default chat model setting displayed OpenAI-custom endpoint but was gpt-4o-mini behind the scenes (#47 #48)

---

# [v0.10.2](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.10.2)
*Released on 2025-05-24T10:10:18Z*

- new: setting: `Annotate: Keep existing tags`

---

# [v0.10.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.10.1)
*Released on 2025-05-24T09:50:34Z*

- fixed: Gemini prompts always begin with user role (system message)
- improved: updated OpenAI models: gpt-4.1-nano, gpt-4.1-mini, gpt-4.1, o4-mini, o3
- improved: updated Claude models: claude-sonnet-4-0, claude-opus-4-0
- improved: updated Gemini models: gemini-2.5-flash, gemini-2.5-pro
- improved: error handling in Gemini
- improved: Ollama embeddings
    - support API key (#45)
    - support native, openai and legacy APIs
- improved: scroll cursor to line
- new: setting: `Notes: Scroll delay (ms)`

---

# [v0.10.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.10.0)
*Released on 2025-03-14T14:10:31Z*

- models
    - new: Claude 3.5 and 3.7, and support for custom models (OpenAI-compatible endpoints) (FR #34)
    - new: Gemini 2.0 models (flash, flash-lite, pro)
    - new: GPT-4.5, o1, and support for other custom o-models (OpenAI-compatible endpoints)
    - deprecated legacy models: GPT-3.5 (still available as a custom model), Gemini 1
    - improved: removed constraint on `max_tokens`, `memory_tokens`, `notes_context_tokens`
        - previously, `max_tokens`, `memory_tokens` and `notes_context_tokens` were tied together due to how models used to calculate their tokens
        - many models today separate context, or input prompt, from the length of the generated output / response
        - so it is now up to the user to ensure that the settings match the model's limits
    - improved: model descriptions, separating input tokens from output tokens
- new: cancel button for database updates
- new: setting: `Notes: Abort on error` (FR #39)
- improved: model error handling
- improved: reset default API key to empty strings (FR #33)
- improved: USE model follows rate limit settings
- improved: UI style

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.9.1...v0.10.0

---

# [v0.9.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.9.1)
*Released on 2024-11-02T10:40:26Z*

- improved: ignore html notes
    - Jarvis currently processes properly into blocks / chunks only Markdown notes

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.9.0...v0.9.1

---

# [v0.9.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.9.0)
*Released on 2024-08-14T03:31:24Z*

- models
    - new: default model `gpt-4o-mini`
    - deprecated: `gpt-4-turbo`
    - new: support for [Ollama embeddings API](https://github.com/alondmnt/joplin-plugin-jarvis/blob/master/GUIDE.md#offline-embedding-model-with-olalma)
- chat with notes / related notes
    - new: settings to customise what extra information goes into each block / chunk (default: all selected)
        - title
        - full headings path
        - last heading
        - note tags
    - improve: chat with notes prompt and model compatibility
- annotations
    - new: setting `Annotate: Preferred language`

---

# [v0.8.5](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.8.5)
*Released on 2024-06-04T01:58:52Z*

- new: separate settings sections for chat, related notes, annotations and research
- fix: set default values for API keys
    - this is a workaround that ensures that keys are saved securely to your keychain (where available)
- changed default settings
    - context tokens: increased to 2048
    - annotation: tags method changed to existing tags

---

# [v0.8.4](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.8.4)
*Released on 2024-05-15T12:06:44Z*

- fix: work with Joplin <v3

---

# [v0.8.3](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.8.3)
*Released on 2024-05-15T00:08:30Z*

- **note that the min Joplin app version for this release is v3.0**
- improve: exclude notes in trash from db
- improve: OpenAI model updates
    - added `gpt-4o` (latest model)
    - deprecated legacy `gpt-3.5-turbo-16k`
        - `gpt-3.5-turbo` points to a newer version of this model
    - deprecated legacy `gpt-4`
    - all legacy models are still accessible via the `openai-custom` model setting
    - improved model descriptions with tokens / price category

---

# [v0.8.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.8.0)
*Released on 2024-05-04T03:48:55Z*

## new features
- revamped `Edit with Jarvis` command (@jakubjezek001) **(screenshot below)**
- `Auto-complete with Jarvis` command to autocomplete any text at the current cursor position
- scroll to line of a found note chunk from the panel
- chat context preview dialog **(screenshot below)**
- token counter command
- display note similarity score in panel

## new models
- OpenAI
    - replace `text-davinci` (deprecated) models with `gpt-3.5-turbo-instruct` (@jakubjezek001)
    - 3rd generation embedding / notes models `text-embedding-3-small` and `text-embedding-3-large`
    - chat model `gpt-4-turbo`: an efficient, strong model with a context window of 128K tokens
- Google AI
    - deprecated PaLM
    - chat models `gemini-1-pro` and `gemini-1.5-pro` (a strong model with a context window of 1M tokens!)
    - embedding / notes models `embedding-001` and `text-embedding-004`

## new settings
- `Notes: Context tokens`: the number of context tokens to extract from notes in "Chat with your notes" (previously used `Chat: Memory tokens`)
- `Notes: Context history`: the number of user prompts to base notes context on for "Chat with your notes"
- `Notes: Custom prompt`: the prompt (or additional instructions) to use for generating "Chat with your notes" responses
- `Notes: Parallel jobs`: the number of parallel jobs to use for calculating text embeddings

## chat improvements
- chat display format **(screenshot below)**
- chat with notes default prompt
- chat parsing

## general improvements
- CodeMirror 6 / beta editor support
- load USE from cache instead of re-downloading every time
- faster model test on startup / model switch
- various fixes

## ux
- new standard dialog style

Screenshot 1: New edit dialog
<img width="50%" alt="image" src="https://github.com/alondmnt/joplin-plugin-jarvis/assets/17462125/9cebde5d-4f1d-478b-b4ae-7250696835fd">

Screenshot 2: New chat context preview
<img width="70%" alt="image" src="https://github.com/alondmnt/joplin-plugin-jarvis/assets/17462125/0afd22d8-8292-4755-9b60-0a22abfc32e8">

Screenshot 3: New chat display format
<img width="50%" alt="image" src="https://github.com/alondmnt/joplin-plugin-jarvis/assets/17462125/3d2a5dc9-2692-4bbf-adcf-e127cc3c76a4">

---

# [v0.8.0-alpha.2](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.8.0-alpha.2)
*Released on 2024-04-20T14:31:41Z*

pre-release with a number of features planned for v0.8.0. bold: added in this release.

- new features
    - revamped note edit command interface (@jakubjezek001)
    - scroll to line of a found note chunk from the panel
    - chat context preview dialog
    - **token counter command**
    - display note similarity score in panel
- new settings
    - `Notes: Context tokens`: the number of context tokens to extract from notes in "Chat with your notes" (previously used `Chat: Memory tokens`)
    - **`Notes: Context history`: the number of user prompts to base notes context on for "Chat with your notes"**
    - **`Notes: Custom prompt`: the prompt (or additional instructions) to use for generating "Chat with your notes" responses**
    - **`Notes: Parallel jobs`: the number of parallel jobs to use for calculating text embeddings**
- chat improvements
    - **chat display format**
    - chat with notes default prompt
    - chat parsing
- general improvements
    - CodeMirror 6 / beta editor support
    - load USE from cache instead of re-downloading every time
    - faster model test
- new models
    - replace `text-davinci` models with `gpt-3.5-turbo-instruct` (@jakubjezek001)
- ux
    - new standard dialog style

---

# [v0.8.0-alpha.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.8.0-alpha.1)
*Released on 2024-04-18T01:11:25Z*

pre-release with a number of features planned for v0.8.0.

- new features
    - revamped note edit command interface (@jakubjezek001)
    - scroll to line of a found note chunk from the panel
    - chat context preview dialog
    - display note similarity score in panel
- new settings
    - `Notes: Context tokens`: the number of context tokens to extract from notes in "Chat with your notes" (previously used `Chat: Memory tokens`)
- chat improvements
    - default chat context based on the last user prompt
    - chat with notes prompt
    - chat parsing
- general improvements
    - CodeMirror 6 / beta editor support
    - load USE from cache instead of re-downloading every time
    - faster model test
- new models
    - replace `text-davinci` models with `gpt-3.5-turbo-instruct` (@jakubjezek001)
- ux
    - new standard dialog style

---

# [v0.7.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.7.0)
*Released on 2023-08-31T19:09:10Z*

Jarvis can now work **completely offline!** (Continue reading)
This release adds two new model interfaces.

## Google PaLM

- If you have [access](https://makersuite.google.com/app/apikey) to it (it's free), you can use it for chat and for related notes.

## Custom OpenAI-like APIs

- This allows Jarvis to use custom endpoints and models that have an OpenAI-compatible interface.
- Example: [tested] [OpenRouter](https://openrouter.ai) (for ebc000) [setup guide](https://github.com/alondmnt/joplin-plugin-jarvis/blob/master/GUIDE.md#openrouter)
- Example: [not tested] [Azure OpenAI](https://oai.azure.com/) (previously [requested](https://github.com/alondmnt/joplin-plugin-jarvis/issues/9)) 
- Example: [tested] Locally served [GPT4All](https://gpt4all.io) (for laurent, and everyone else who showed interest) [setup guide](https://github.com/alondmnt/joplin-plugin-jarvis/blob/master/GUIDE.md#offline-chat-model-with-gpt4all)
    - This is an open source, offline model (you may in fact choose from several available models), that you can install and run on a laptop. It can be used for chat, and potentially also for related notes (embeddings didn't work for me, probably due to a gpt4all issue, but related notes already support the USE offline model).
    - This solution for an offline model is not ideal, as it may be technically challenging for a user to run their own server, but at the moment this workaround looks like the only viable solution, and doesn't involve a lot of steps.
- Example: [not tested] [LocalAI](https://github.com/go-skynet/LocalAI)
    - This is another self-hosted server that supports many models, in case you run into issues with GPT4All.

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.6.0...v0.7.0

---

# [v0.6.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.6.0)
*Released on 2023-08-09T20:57:50Z*

- Annotations
    - This release introduces the toolbar button / command `Annotate note with Jarvis`. It can automatically annotate a note based on its content in 4 ways: By setting the title of the note; by adding a summary section; by adding links to related notes; and by adding tags. (`gpt-4` is recommended for tags.) Each of these 4 features can be turned on or off in the settings in order to customize the behavior of the command. In addition, each sub-command can be run separately. For more information see [this guide](https://github.com/alondmnt/joplin-plugin-jarvis/blob/master/GUIDE.md#annotate-note-with-jarvis).
- System message
    - You may edit it in the settings to inform Jarvis who he is, what is his purpose, and provide more information about yourself and your interests, in order to customize Jarvis' responses.

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.5.3...v0.6.0

---

# [v0.5.3](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.5.3)
*Released on 2023-07-20T19:10:09Z*

- new: custom OpenAI model IDs (closes #12)
    - select `Chat: Model` "(online) OpenAI: custom"
    - in the Advanced Settings section, set `Chat: OpenAI custom model ID`, for example: `gpt-4-0314`

---

# [v0.5.2](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.5.2)
*Released on 2023-07-19T19:04:59Z*

- new: search box in the related notes panel
    - use free text to semantically search for related notes
    - in the example below, the notes are sorted by their relevance to the query in the box
        - within each note, its sections are sorted by their relevance
    - you may hide it in the settings ("Notes: Show search box")

<img width="200" alt="image" src="https://github.com/alondmnt/joplin-plugin-jarvis/assets/17462125/8c9f1bcf-425b-4f55-838a-578a902628cb">

- new: global commands for chat with notes
    - any command that appears in a "jarvis" code block will set its default behavior for the current chat / note
    - you may override this default by using the command again within a specific prompt in the chat
    - for example:

                ```jarvis
                Context: This is the default context for each prompt in the chat.
                Search: This is the default search query.
                Not context: This is the default text that will be excluded from semantic search, and appended to every prompt.
                ```

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.5.1...v0.5.2

---

# [v0.5.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.5.1)
*Released on 2023-07-09T16:49:38Z*

- changed default Hugging Face embedding model to `paraphrase-multilingual-mpnet-base-v2`

---

# [v0.5.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.5.0)
*Released on 2023-07-09T15:16:37Z*

This release includes many improvements under the hood, such as better chat processing, error handling, note chunking, and token counting (for example, no need to set max tokens in the settings in most cases). Most importantly, this version introduces new models for document embedding (related notes) and text generation (ask, research, chat). Adding other models in the future will be easier.

Personally, for the time being, I'm probably going to stay with the offline USE for related notes and the online `gpt-3.5-turbo-16k` for chat. The latter model that was introduced recently by OpenAI provides a large context window (high `Max tokens`) that is great for text summarization (including literature reviews / research), and for chatting with your notes (by increasing `Memory tokens` you can get a lot more context into the conversation).

- **New chat / ask / research models**
    - Anything on Hugging Face (deafult: `LaMini-Flan-T5-783M`)
        - The great news are that HF has a *free* inference API (no need to set an API key)
        - But do note, that the free version only supports the smaller (less sophisticated) models, yet they're still worth a try. The default model should work fast and reasonably well, all considered, but it's not the state of the art. If you're willing to pay for compute, you can get access to all hosted models
    - OpenAI
        - Extended-context `gpt-3.5-turbo-16k`
        - Everyone should also have access now to the long-awaited `gpt-4`
        - Deprecated a few old models of GPT-3

- **New semantic search / related notes models (embeddings)**
    - OpenAI (`text-embedding-ada-002`)
        - As far as I know, this model can [process code blocks](https://github.com/openai/openai-cookbook/blob/main/examples/Code_search.ipynb). In order to enable code processing, check the setting "Notes: Include code blocks in DB"
        - This model is multi-lingual. I could not find official documentation for this, but it is likely to work OK with many European languages. It doesn't seem to support Asian languages that well
    - Anything on Hugging Face (default: `paraphrase-xlm-r-multilingual-v1`)
        - I had good experience with HF embeddings
        - The default model is multi-lingual (trained on 50+ languages), and works well for a diverse set of languages
    - Some comments
        - These online models may be faster than the default (offline) model if you're using an old machine
        - You can try out a few models and switch between them. Jarvis will index your notes in a separate database for each and load the relevant results
        - You may need to adjust the setting `Minimal note similarity` when switching to a new model, in order to get the most relevant results displayed in the Related Notes panel
        - I couldn't get an additional offline model to work properly (and specifically [transformers.js](https://huggingface.co/docs/transformers.js/index)), perhaps next time (PRs are welcome)

- **Chat with notes features**
    - Added a new [user guide](https://github.com/alondmnt/joplin-plugin-jarvis/blob/master/GUIDE.md)
    - The note database version has changed, and you will be asked to upgrade the DB
    - Only commands that appear in the last user prompt apply
    - New commands: `Context:` and `Not Context:`
    - Improved `Search:` command so that selected blocks must contain the search keywords
    - Here is a recap of all available chat commands:

|        Command |                                                                                                         Description | Content included<br>in Jarvis prompt | Content included<br>in context search |
|----------------|---------------------------------------------------------------------------------------------------------------------|----------------------------------|-----------------------------------|
|      ` Notes:` |                                   The following list of note IDs (or internal<br>links) will be the source for chat context |                               No |                               Yes |
|      `Search:` |   The following Joplin search query will<br>be used to search for related notes<br>(in addition to semantic search), and<br>search keywords must appear in the<br>selected context |                               No |                               Yes |
|     `Context:` |   The following text will be the one<br>used to semantically search for related<br>notes instead of the entire note |                               No |                               Yes |
| `Not Context:` | The following text will be excluded<br>from semantic search (e.g., it can be used<br>to define Jarvis' role), but the rest of the<br> conversation will still be used |                              Yes |                                No |

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.4.4...v0.5.0

---

# [v0.4.4](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.4.4)
*Released on 2023-05-22T19:14:55Z*

This release adds a number of experimental features that help you shape the context that Jarvis gets from your notes. Most of these are disabled by default until we gather more feedback, so look them up in the settings.

- **preview command** (`Tools-->Jarvis-->Preview chat notes context`) (following @davadev 's feature request)
    - see the exact context that will be sent to the model previewed in the related notes panel
    - all of the new features below will be reflected in the preview, so you can experiment with these settings and see how they affect the resulting chat context
- **prompt commands**
    - `Notes:` this command, when it appears in the chat prompt (in a new line), specifies the note IDs for the context (following @davadev 's feature request)
    - `Search:` this command, when it appears in the chat prompt (in a new line), uses Joplin search to retrieve relevant notes
    - you may combine both commands in your prompts (see example)
    - hard constraint: this mechanism replaces the usual search for related notes based on chat content and gives you (almost) complete control over the context that is selected. that is, only notes that come up in search, or listed in notes will be considered

```markdown
User: Hi Jarvis, please summarize information on finger spins in the following notes.
Notes: [abcd](:/9b3e075fea954195b79d4238132dbe3b), 456f02ffc4984ef7bc9c117f1589f3dd
Search: yoyo competition tag:2018
```

- **note similarity and chat context can take links into account** (following @davadev 's feature request)
    - soft constraint: the content of the chat/note is still taken into account, but any links that appear in the note will be used to refine the search for related notes. that is, there is no guarantee that the linked notes will be selected to be included in the chat context
    - set the weight given to links in the settings (start with values in the range 20-50)
- **extension of the blocks (note chunks) sent to GPT**
    - attaching the previous X blocks in the note to each selected block
    - attaching the next X blocks in the note
    - attaching the X most similar notes to the block in the DB
    - check the advanced settings to set these, and increase the "Memory tokens" setting to squeeze more blocks into the prompt
- **minimal block length**
    - set to 100 chars by default (can be adjusted in the settings)
    - shorter blocks will be excluded
- **welcome message before initializing the note DB** (following @SteveShank 's issue)
    - with explanations and an option to postpone the process

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.4.3...v0.4.4

---

# [v0.4.3](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.4.3)
*Released on 2023-05-13T17:47:38Z*

- new: setting to include / exclude code blocks
- improved: max tokens warnings

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.4.2...v0.4.3

---

# [v0.4.2](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.4.2)
*Released on 2023-05-12T06:29:17Z*

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.4.1...v0.4.2

---

# [v0.4.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.4.1)
*Released on 2023-05-10T22:28:05Z*

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.4.0...v0.4.1

---

# [v0.4.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.4.0)
*Released on 2023-05-10T22:27:26Z*

- **Related notes**
    - Find notes based on semantic similarity to the currently open note, or to selected text. This is done locally, without sending the content of your notes to a remote server. Notes are displayed in a dedicated panel. To run semantic search based on selected text, click on the `Find related notes` (toolbar button or context menu option).
    - Coincidentally, this turned out to be semantically similar to a [longstanding plugin](https://github.com/marcgreen/semantic-joplin/tree/master/similar-notes), but adds some technical improvements.
    - I will add support for multilingual online models in the next release, but I wanted this to be an offline feature first, as some users may feel uncomfortable sending their entire Joplin database to a third party. I believe that in most cases this will also run faster.
    - The current offline model (Google's Universal Sentence Encoder) performs well, but its main drawback is that it only supports English (sorry, I'm not a native either).

- **Chat with your notes**
    - To add additional context to your conversation based on your notes, select the command `Chat with your notes` (from the Tools/Jarvis menu). Relevant short excerpts from your notes will be sent to OpenAI in addition to the usual conversation prompt / context. To exclude certain notes from this feature, add the tag `#exclude.from.jarvis` to the notes you wish to exclude. The regular chat is still available, and will not send out any of your notes. You may switch between regular chat and note-based chat on the same note.

- Improved token length estimation.

- Typo fix by @Wladefant.

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.3.2...v0.4.0

---

# [v0.3.2](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.3.2)
*Released on 2023-03-30T19:21:41Z*

- new: added `gpt-4` / `gpt-4-32k` as optional models (closes #5)
    - note that currently this will work only if you have [early access](https://openai.com/waitlist/gpt-4-api) to these APIs, until the models become publicly available. also note the considerably [higher pricing](https://openai.com/pricing) for these models (compared to `gpt-3.5-turbo`).
- new: handling different max_tokens limits per model
- new: chat indication that a response is being generated (closes #4) 
- fix: better token length estimation (closes #3) 
- changed: AGPLv3 license

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.3.1...v0.3.2

---

# [v0.3.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.3.1)
*Released on 2023-03-17T18:53:02Z*

- improved: wikipedia summary
- changed: default temperature to 10
- fix: handle empty search results
- fix: prompt typos

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.3.0...v0.3.1

---

# [v0.3.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.3.0)
*Released on 2023-03-12T23:03:14Z*

Jarvis is now connected to the web! (if you choose to)

- **added: new model set as default**
    - the `gpt-3.5-turbo` model is the one behind ChatGPT. its responses are a lot cheaper and are much faster (at least they used to be in the first few days). check the settings to see that you have it selected. this is great timing, because for the next new feature Jarvis needs to make many queries. personally, the switch was not as smooth as I anticipated, and it took me a couple of days to adjust my prompts in order to get good responses from the model. in the end, though, I'm mostly happy with the new results.

![jarvis-research](https://user-images.githubusercontent.com/17462125/224579200-c207266c-f3b6-453c-b31d-befefb0d03df.gif)

- **added: new command "Research with Jarvis"**
    - "Research with Jarvis" generates automatic academic literature reviews. just write what you're interested in as free text, and optionally adjust the search parameters (high `max_tokens` is recommended). wait 2-3 minutes for all the output to appear in the note (depending on internet traffic). Jarvis will update the content as it finds new information on the web (using Semantic Scholar, Crossref, Elsevier, Springer & Wikipedia databases). in the end you will get a report with the following sections: title, prompt, research. questions, queries, references, review and follow-up questions. this is not Bing AI or the cool [Elicit](https://elicit.org) project, but even a small DIY tool can do quite a lot with the help of a large language model. I'll write more about how it's done in the future.
    - sources of information: Jarvis currently supports 2 search engines (and Wikipedia), and uses various paper/abstract repositories. as a general rule, you're likely to get better results when operating from a university campus or IP address, because institutions usually have access to more papers. the 2 search engines have complementary features, and I recommend trying both.
        - **Semantic Scholar:** (default) search is usually faster, more flexible (likely to find something related to any prompt), and it requires no API key. however, it has a tendency to prefer obscure, uncited papers.
        - **Scopus:** search is slower, and stricter, but tends to find higher impact papers. it requires registering for a [free API key](https://dev.elsevier.com/apikey/manage)
    - Jarvis is a Joplin assistant first and foremost, but this feature was also ported to a [VSCode extension](https://marketplace.visualstudio.com/items?itemName=alondmnt.jarvis-notes).

- **contributions:** thanks to @ryanfreckleton for fixing a prompt typo (#2).

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.2.0...v0.3.0

---

# [v0.2.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.2.0)
*Released on 2023-02-14T17:10:20Z*

## chat with Jarvis

- new command: Chat with Jarvis (Cmd+Shift+C). this is the homemade equivalent of ChatGPT within a Joplin note. each time you run the command Jarvis will append its response to the note at the current cursor position (given the previous content that both of you created). or it will try to extend its own response if you didn't add anything. therefore, this essentially serves as a general-purpose autocomplete command. repeat the command a few times to replace the response with a new one.

![YuzuCheeseCake](https://user-images.githubusercontent.com/17462125/218807777-d0138356-3d01-4f7e-9afa-9c29694d0d1a.gif)

## prompt templates

- new: predefined and customizable prompt templates (check the settings). quickly select a combination of an instruction, a format for the response, a character that Jarvis will play, and perhaps add a nudge towards thinking more analytically than usual. this utilizes some of the techniques from this [recommended tutorial](https://learnprompting.org), and draws inspiration from @sw-yx's very cool [reverse prompting project](https://github.com/sw-yx/ai-notes/blob/main/Resources/Notion%20AI%20Prompts.md). the new prompts are a work in progress. help me improve them, and add new useful templates to the database.
- new: select whether to show or hide the input prompt in the response.

![prompt_templates](https://user-images.githubusercontent.com/17462125/218807928-e8494bf3-1476-47f0-adcf-576a92bf7fa5.jpg)

## stability

- improved: lost queries display error messages with info from OpenAI.
- new: auto-retry sending the query to OpenAI (adjusted if needed) when pressing the OK button in the error dialog.

## look and feel

- improved: dark theme support.
- new: dedicated Jarvis sub-menu under Tools.

**Full Changelog**: https://github.com/alondmnt/joplin-plugin-jarvis/compare/v0.1.3...v0.2.0

---

# [v0.1.3](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.1.3)
*Released on 2022-12-07T20:08:21Z*

- improved: dialog style

---

# [v0.1.2](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.1.2)
*Released on 2022-11-29T07:18:54Z*

- improve: added `text-davinci-003` as the default model

---

# [v0.1.1](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.1.1)
*Released on 2022-11-22T19:23:39Z*

- fixed: increased the default creativity level of the model (temperature=9).

---

# [v0.1.0](https://github.com/alondmnt/joplin-plugin-jarvis/releases/tag/v0.1.0)
*Released on 2022-11-20T20:17:08Z*

First release.

---
