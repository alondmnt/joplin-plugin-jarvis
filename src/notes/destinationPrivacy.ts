import joplin from 'api';
import { clearObjectReferences } from '../utils';

const sharingFields = ['id', 'parent_id', 'is_shared', 'share_id', 'title'];
const unverifiable = 'Unable to verify the chat destination’s sharing status.';
export const destinationChanged = 'The chat destination or its sharing status changed. Please try again.';

/** Bind approval to the destination and every ancestor, independently of title edits. */
export async function read_destination(route: 'notes' | 'folders', id: string) {
  const path: { route: string; id: string; isShared: boolean; shareId: string }[] = [];
  const visited = new Set<string>();
  let title = '';
  let shared = false;
  let published = false;
  if (!id) throw new Error(unverifiable);
  do {
    if (visited.has(id)) throw new Error(unverifiable);
    visited.add(id);
    const item = await joplin.data.get([route, id], { fields: sharingFields });
    try {
      if (item?.id !== id || ![0, 1, false, true].includes(item.is_shared) ||
          typeof item.share_id !== 'string' || typeof item.parent_id !== 'string' ||
          (route === 'notes' && !item.parent_id)) throw new Error(unverifiable);
      if (!path.length) title = item.title || id;
      if (route === 'notes' && item.is_shared) published = true;
      if (item.is_shared || item.share_id) shared = true;
      path.push({ route, id, isShared: Boolean(item.is_shared), shareId: item.share_id });
      id = item.parent_id;
      route = 'folders';
    } finally {
      clearObjectReferences(item);
    }
  } while (id);
  // Sync copies share IDs down the hierarchy. Fill only missing IDs, from the
  // outermost notebook inwards, so a different explicit share stays distinct.
  for (let i = path.length - 2; i >= 0; i--) {
    path[i].shareId ||= path[i + 1].shareId;
  }

  // Only carry notebook approval over to a new note with the same audience.
  const [destination, ...folders] = path;
  const inherits = destination.route === 'notes' && !published && destination.shareId === folders[0].shareId;
  const inheritedKey = inherits ? JSON.stringify(folders) : undefined;
  return { key: JSON.stringify(path), title, shared, published, inheritedKey };
}

/** Explain who can see the content and how long the confirmation lasts. */
export async function confirm_destination(destination: Awaited<ReturnType<typeof read_destination>>, action: string) {
  const visibility = destination.published ? 'public. Anyone with the link' : 'shared. Other people with access';
  return await joplin.views.dialogs.showMessageBox(
    `“${destination.title}” is ${visibility} may see information from private notes.\n\n${action}`
  ) === 0;
}
