import joplin from 'api';
import { clearObjectReferences } from '../utils';

const sharingFields = ['id', 'parent_id', 'is_shared', 'share_id'];
const sharedDestinationError = 'Chat with your notes is unavailable in shared notes or notebooks. Select a private notebook to prevent private content from being disclosed.';
const unverifiableDestinationError = 'Unable to verify the chat destination is private.';

async function private_parent(route: 'notes' | 'folders', id: string): Promise<string> {
  const item = await joplin.data.get([route, id], { fields: sharingFields });
  try {
    if (item?.id !== id) throw new Error(unverifiableDestinationError);
    if (item.is_shared || item.share_id) throw new Error(sharedDestinationError);
    if (![0, false].includes(item.is_shared) || item.share_id !== '' ||
        typeof item.parent_id !== 'string') {
      throw new Error(unverifiableDestinationError);
    }
    return item.parent_id;
  } finally {
    clearObjectReferences(item);
  }
}

/** Check every ancestor; notes and subfolders can have stale sharing flags until sync. */
export async function assert_private_notebook(folderId: string): Promise<void> {
  if (!folderId) throw new Error(unverifiableDestinationError);
  const visited = new Set<string>();
  while (folderId) {
    if (visited.has(folderId)) throw new Error(unverifiableDestinationError);
    visited.add(folderId);
    folderId = await private_parent('folders', folderId);
  }
}

/** Re-read the exact note's live sharing state and its notebook hierarchy. */
export async function assert_private_note(noteId: string): Promise<void> {
  if (!noteId) throw new Error(unverifiableDestinationError);
  await assert_private_notebook(await private_parent('notes', noteId));
}
