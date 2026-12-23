export const RELEASE_NOTES = {
  version: 'v0.15.2',
  notes: `v0.15.2:
- improved: Chat with your notes asks for confirmation in shared and published notes, since responses may include information from private notes. Confirmation lasts until you switch notes or restart Joplin. Preview needs no confirmation
- improved: the chat panel asks once per conversation and destination before saving to a shared notebook or updating a shared or published note
- fixed: excluded or deleted notes could crowd other results out of Related Notes

v0.15.0:
- improved: updated chat models, including GPT-6.3 Astra, Claude 5.5 and Gemini 4 (new default: gpt-6-luna)
- fixed: adding an exclusion tag after indexing could leave the note in Related Notes and chat with your notes
- fixed: collection chat could use unrelated notes when a search found no matches
- improved: remote images in the chat panel open on click
`,
};
