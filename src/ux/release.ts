export const RELEASE_NOTES = {
  version: 'v0.15.1',
  notes: `v0.15.1:
- fixed: in the editor, chat with your notes and preview now require a private note in a private notebook. The chat panel also blocks saves to shared notes and notebooks
- fixed: excluded or deleted notes could crowd other results out of Related Notes

v0.15.0:
- improved: updated chat models, including GPT-6.3 Astra, Claude 5.5 and Gemini 4 (new default: gpt-6-luna)
- fixed: adding an exclusion tag after indexing could leave the note in Related Notes and chat with your notes
- fixed: collection chat could use unrelated notes when a search found no matches
- improved: remote images in the chat panel open on click
`,
};
