const test = require('node:test');
const assert = require('node:assert/strict');

global.joplin = { data: {}, views: { dialogs: { create: () => 'preview' } } };
const { get_note_filter } = require('src/notes/noteHelpers');
const { SimpleCorpusCache } = require('src/notes/embeddingCache');
const { maxsim_search } = require('src/notes/searchOrchestration');

test('a later tag membership page protects previously indexed notes in both search paths', async () => {
  let tagged = false;
  let fail = false;
  joplin.data.get = async (route, options) => {
    if (route[0] === 'search') {
      assert.equal(options.type, 'tag');
      return { items: options.query === 'jarvis-exclude' ? [{ id: 'tag', title: options.query }] : [] };
    }
    assert.deepEqual(route, ['tags', 'tag', 'notes']);
    if (options.page === 1) return { items: [], has_more: true };
    if (fail) throw new Error('interrupted membership lookup');
    return { items: tagged ? [{ id: 'private' }] : [] };
  };
  assert.equal((await get_note_filter())('private'), true);
  tagged = true;
  fail = true;
  await assert.rejects(get_note_filter(), /interrupted/);
  fail = false;
  const eligible = await get_note_filter();
  const query = new Float32Array([1, 0]);
  const blocks = ['private', 'public'].map(id => ({ id, length: 20, embedding: query }));
  const settings = { notes_min_similarity: 0, notes_min_length: 1, notes_max_hits: 1 };
  assert.deepEqual(maxsim_search([query], blocks, undefined, '', settings, eligible).map(b => b.id), ['public']);

  const cache = new SimpleCorpusCache();
  // Seed a warm index that predates the tag change.
  cache.dim = 2;
  cache.q8Buffer = new Int8Array([127, 0, 120, 7]);
  cache.blocks = [{ noteId: 'private', qOffset: 0 }, { noteId: 'public', qOffset: 2 }];
  assert.deepEqual(cache.search({ values: new Int8Array([127, 0]) }, 1, 0, eligible).map(b => b.id), ['public']);
});

test('indexing stops on a failed exclusion lookup and skips the tagged body on retry', async () => {
  const { update_embeddings } = require('src/notes/embeddingUpdate');
  const sent = [];
  const model = { embeddings: [], embed: async text => { sent.push(text); return new Float32Array([1]); } };
  const batch = [{ id: 'private', body: 'private text' }];
  const run = () => update_embeddings(batch, model, {}, new AbortController(), false);
  joplin.data.get = async () => { throw new Error('tag lookup unavailable'); };
  await assert.rejects(run(), /unavailable/);
  joplin.data.get = async ([route], options) => ({
    items: route === 'search' ? [{ title: options.query, id: 'tag' }] : [{ id: 'private' }],
  });
  const result = await run();
  assert.equal(result.processedCount, 0);
  assert.deepEqual(sent, []);
});
