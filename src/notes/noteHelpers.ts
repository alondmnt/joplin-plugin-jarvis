/**
 * Note-level utilities for retrieving note metadata and content.
 */
import joplin from 'api';
import { clearApiResponse, clearObjectReferences } from '../utils';
import { UserDataEmbStore } from './userDataStore';
import { getLogger } from '../utils/logger';
import type { JarvisSettings } from '../ux/settings';

const log = getLogger();
const exclusionTags = ['jarvis-exclude', 'exclude.from.jarvis'];
const eligibilityFields = ['id', 'parent_id', 'deleted_time', 'is_conflict'];
const ocrMergedFlag = Symbol('ocrTextMerged');

/**
 * Get tags for a note. Returns empty array on error.
 */
export async function get_note_tags(noteId: string): Promise<string[]> {
  let tagsResponse: any = null;
  try {
    tagsResponse = await joplin.data.get(['notes', noteId, 'tags'], { fields: ['title'] });
    const tags = tagsResponse.items.map((t: any) => t.title);
    clearApiResponse(tagsResponse);
    return tags;
  } catch (error) {
    clearApiResponse(tagsResponse);
    return [];
  }
}

/** Resolve exact tag IDs using Joplin's case-insensitive tag names. */
export async function find_tag_ids(title: string): Promise<string[]> {
  const result = await joplin.data.get(['search'], { type: 'tag', query: title, fields: ['id', 'title'] });
  return result.items.filter(tag => tag.title.toLowerCase() === title.toLowerCase()).map(tag => tag.id);
}

/** Read one complete exclusion snapshot. A failed page rejects the entire lookup. */
export async function get_excluded_note_ids_by_tags(): Promise<Set<string>> {
  const excludedIds = new Set<string>();
  for (const title of exclusionTags) {
    for (const tagId of await find_tag_ids(title)) {
      let page = 1;
      while (true) {
        const notes = await joplin.data.get(['tags', tagId, 'notes'], { fields: ['id'], page, limit: 100 });
        for (const note of notes.items) excludedIds.add(note.id);
        if (!notes.has_more) break;
        page++;
      }
    }
  }
  return excludedIds;
}

/** Restrict scoring to the request scope using its exclusion snapshot. */
export function get_note_filter(excluded: ReadonlySet<string>, allowedIds?: ReadonlySet<string>): (id: string) => boolean {
  return id => !excluded.has(id) && (!allowedIds || allowedIds.has(id));
}

/** A partial or mismatched metadata response is not proof of eligibility. */
export function is_currently_eligible_note(note: any, id: string, settings: JarvisSettings): boolean {
  return typeof id === 'string' && id.length > 0 && note?.id === id &&
    typeof note.parent_id === 'string' && note.parent_id.length > 0 &&
    typeof note.deleted_time === 'number' && Number.isFinite(note.deleted_time) && note.deleted_time >= 0 &&
    [0, 1, false, true].includes(note.is_conflict) &&
    !should_exclude_note(note, undefined, settings, { checkDeleted: true, checkTags: false }).excluded;
}

/**
 * Read a request-local eligibility snapshot before ranking. Small explicit
 * scopes use point lookups rather than scanning unrelated notes. Larger scopes
 * and unscoped searches use paginated metadata only (never note bodies).
 */
export async function get_current_corpus_note_ids(
  settings: JarvisSettings,
  excludedByTag: ReadonlySet<string>,
  allowedIds?: ReadonlySet<string>,
): Promise<Set<string>> {
  const inScope = get_note_filter(excludedByTag, allowedIds);
  const ids = new Set<string>();
  // Avoid an entire corpus scan for a handful of explicitly selected notes.
  // Bound point reads; large scopes benefit from the same paginated path as
  // unscoped retrieval.
  if (allowedIds && allowedIds.size <= 10) {
    for (const id of allowedIds) {
      if (!inScope(id)) continue;
      let note: any;
      try {
        note = await joplin.data.get(['notes', id], { fields: eligibilityFields });
        if (is_currently_eligible_note(note, id, settings)) ids.add(id);
      } catch (error) {
        log.debug(`Failed to validate current metadata for note ${id}`, error);
      } finally {
        clearObjectReferences(note);
      }
    }
    return ids;
  }

  for (let page = 1; ; page++) {
    const response = await joplin.data.get(['notes'], {
      fields: eligibilityFields,
      page, limit: 100, order_by: 'id', order_dir: 'ASC',
    });
    try {
      for (const note of response.items) {
        if (inScope(note.id) && is_currently_eligible_note(note, note.id, settings)) {
          ids.add(note.id);
        }
      }
      if (!response.has_more) return ids;
    } finally {
      clearApiResponse(response);
    }
  }
}

/**
 * Append OCR text from note resources to note body.
 * Processes all resources attached to the note and appends their OCR text.
 * Idempotent - marks note as processed to prevent duplicate processing.
 */
export async function append_ocr_text_to_body(note: any): Promise<void> {
  if (!note || typeof note !== 'object' || note[ocrMergedFlag]) {
    return;
  }

  const body = typeof note.body === 'string' ? note.body : '';
  const noteId = typeof note.id === 'string' ? note.id : undefined;
  let ocrText = '';

  if (noteId) {
    const resources: {id: string; title: string; text: string}[] = [];
    try {
      let page = 0;
      let resourcesPage: any;
      do {
        page += 1;
        resourcesPage = await joplin.data.get(
          ['notes', noteId, 'resources'],
          { fields: ['id', 'title', 'ocr_text'], page }
        );
        const items = resourcesPage?.items ?? [];
        for (const resource of items) {
          const text = typeof resource?.ocr_text === 'string' ? resource.ocr_text.trim() : '';
          if (text) {
            resources.push({ id: resource.id, title: resource.title, text });
          }
        }
        const hasMore = resourcesPage?.has_more;
        // Clear API response before next iteration
        clearApiResponse(resourcesPage);
        if (!hasMore) break;
      } while (true);
    } catch (error) {
      log.debug(`Failed to retrieve OCR text for note ${noteId}:`, error);
    }
    // Sort by resource ID for deterministic hash across devices/sweeps
    resources.sort((a, b) => a.id.localeCompare(b.id));
    ocrText = resources.map(r => `\n\n## resource: ${r.title}\n\n${r.text}`).join('\n\n');
  }

  if (ocrText) {
    const separator = body ? (body.endsWith('\n') ? '\n' : '\n\n') : '';
    note.body = body + separator + ocrText;
  }

  note[ocrMergedFlag] = true;
}

/**
 * Check if a note should be excluded based on filtering criteria.
 * Handles undefined/null values gracefully.
 *
 * @param note - Note object with optional fields
 * @param noteTags - Array of tag titles for this note (can be undefined/null, treated as empty array)
 * @param settings - Jarvis settings containing excluded folders (can be undefined/partial)
 * @param options - Filtering options
 * @param options.checkDeleted - Whether to filter deleted notes (default: false)
 * @param options.checkTags - Whether to check exclusion tags (default: true)
 * @returns Object with { excluded: boolean, reason?: string }
 */
export type ExclusionReason = 'conflict' | 'folder' | 'tag' | 'deleted';

export function should_exclude_note(
  note: { id?: string; parent_id?: string; is_conflict?: boolean; deleted_time?: number },
  noteTags?: string[] | null,
  settings?: JarvisSettings | null,
  options: { checkDeleted?: boolean; checkTags?: boolean; excludedByTag?: ReadonlySet<string> } = {}
): { excluded: boolean; reason?: ExclusionReason } {
  const { checkDeleted = false, checkTags = true, excludedByTag } = options;

  // Normalize inputs to handle undefined/null gracefully
  const tags = noteTags || [];
  const excludedFolders = settings?.notes_exclude_folders;

  // Check conflict notes (always checked)
  if (note.is_conflict) {
    return { excluded: true, reason: 'conflict' };
  }

  // Check excluded folders (always checked, if parent_id and excluded folders are available)
  if (note.parent_id && excludedFolders?.has(note.parent_id)) {
    return { excluded: true, reason: 'folder' };
  }

  // Check exclusion tags (optional, controlled by checkTags flag)
  if (checkTags) {
    // Check reverse-lookup first (if provided)
    if (excludedByTag && excludedByTag.has(note.id)) {
      return { excluded: true, reason: 'tag' };
    }

    // Fall back to checking tags array (for compatibility with other flows)
    if (tags.some(title => exclusionTags.includes(title.toLowerCase()))) {
      return { excluded: true, reason: 'tag' };
    }
  }

  // Check deleted (optional, controlled by checkDeleted flag)
  if (checkDeleted && note.deleted_time && note.deleted_time > 0) {
    return { excluded: true, reason: 'deleted' };
  }

  return { excluded: false };
}
