const test = require('node:test');
const assert = require('node:assert/strict');

global.joplin = { data: { userDataGet: async () => undefined }, views: { dialogs: { create: () => 'preview' } } };
const { get_note_filter, get_excluded_note_ids_by_tags, get_current_corpus_note_ids, should_exclude_note } = require('src/notes/noteHelpers');
const { SimpleCorpusCache } = require('src/notes/embeddingCache');
const { maxsim_search } = require('src/notes/searchOrchestration');

const noteMetadata = (id, parent_id = 'ordinary') => ({ id, parent_id, deleted_time: 0, is_conflict: 0 });
const privateFolder = id => ({ id, parent_id: '', is_shared: 0, share_id: '' });


test('a later tag membership page protects previously indexed notes in both search paths', async () => {
  assert.equal(should_exclude_note({}, ['Exclude.From.Jarvis']).reason, 'tag');
  let tagged = false;
  let fail = false;
  joplin.data.get = async (route, options) => {
    if (route[0] === 'search') {
      assert.equal(options.type, 'tag');
      return { items: options.query === 'jarvis-exclude' ? [{ id: 'tag', title: 'Jarvis-Exclude' }] : [] };
    }
    assert.deepEqual(route, ['tags', 'tag', 'notes']);
    if (options.page === 1) return { items: [], has_more: true };
    if (fail) throw new Error('interrupted membership lookup');
    return { items: tagged ? [{ id: 'private' }] : [] };
  };
  assert.equal(get_note_filter(await get_excluded_note_ids_by_tags())('private'), true);
  tagged = true;
  fail = true;
  await assert.rejects(get_excluded_note_ids_by_tags(), /interrupted/);
  fail = false;
  const eligible = get_note_filter(await get_excluded_note_ids_by_tags());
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

test('current metadata composes folder, lifecycle, tag, and explicit note scopes', async t => {
  const original = joplin.data.get;
  t.after(() => { joplin.data.get = original; });
  const metadata = {
    public: noteMetadata('public'),
    folder: noteMetadata('folder', 'excluded'),
    deleted: { ...noteMetadata('deleted'), deleted_time: 1 },
    conflict: { ...noteMetadata('conflict'), is_conflict: true },
    partial: { id: 'partial', parent_id: 'ordinary' },
    mismatch: noteMetadata('other'),
  };
  const fetched = [];
  joplin.data.get = async ([route, id], options) => {
    assert.equal(route, 'notes');
    assert.deepEqual(options.fields, ['id', 'parent_id', 'deleted_time', 'is_conflict']);
    fetched.push(id);
    if (id === 'missing') throw new Error('Note not found');
    return metadata[id];
  };

  const allowed = new Set(['public', 'folder', 'deleted', 'conflict', 'tagged', 'missing', 'partial', 'mismatch']);
  const eligible = await get_current_corpus_note_ids(
    { notes_exclude_folders: new Set(['excluded']) },
    new Set(['tagged']),
    allowed,
  );

  assert.deepEqual([...eligible], ['public']);
  assert.deepEqual(fetched.sort(), ['public', 'folder', 'deleted', 'conflict', 'missing', 'partial', 'mismatch'].sort());
});

test('catalog attaches an existing mixed-case exclusion tag by ID', async t => {
  const { ensure_catalog_note } = require('src/notes/catalog');
  const attached = [];
  const original = joplin.data;
  t.after(() => { joplin.data = original; });
  joplin.data = { ...original, get: async ([route, , field], options) => {
    if (field === 'tags') return { items: [{ title: 'Jarvis-Database' }] };
    if (route === 'search' && options.type === 'tag') return { items: [{ id: 'tag-id', title: 'Jarvis-Exclude' }] };
    if (route === 'search') return { items: [{ id: 'catalog', title: 'Jarvis Database Catalog' }] };
    return { id: 'catalog' };
  }, post: async (path, _, data) => { attached.push([path, data]); } };
  assert.equal(await ensure_catalog_note(), 'catalog');
  assert.deepEqual(attached, [[['tags', 'tag-id', 'notes'], { id: 'catalog' }]]);
});

test('automatic related-note selection reads one exclusion snapshot per operation', async () => {
  const { find_notes } = require('src/commands/notes');
  const tagQueries = [];
  joplin.views.panels = { visible: () => true, setHtml() {} };
  joplin.workspace = { selectedNote: async () => ({ id: 'active', title: 'Trial', body: 'marker' }) };
  joplin.commands = { execute: async () => '' };
  joplin.settings = { values: async () => ({ notes_exclude_folders: '', chat_prefix: '', chat_suffix: '',
    notes_multi_chunk_search: true, notes_min_similarity: 0, notes_min_length: 1, notes_max_hits: 2 }) };
  joplin.data.get = async ([route, id, field], options) => {
    if (route === 'search' && options.type === 'tag') tagQueries.push(options.query);
    if (route === 'notes' && !id) return { items: [noteMetadata('active'), noteMetadata('other')], has_more: false };
    if (route === 'notes' && id && !field) return { ...noteMetadata(id), title: 'Trial' };
    return { items: [] };
  };
  const vector = new Float32Array([1, 0]);
  const block = id => ({ id, title: 'Trial', length: 20, line: 0, embedding: vector });
  const model = { model: true, embeddings: [block('active'), block('other')], max_block_size: 100,
    count_tokens: () => 1, embed: async () => vector };
  for (const multiChunk of [true, false]) {
    if (!multiChunk) model.embeddings = [block('other')]; // Force the single-vector fallback.
    tagQueries.length = 0;
    await find_notes(model, 'notes');
    assert.deepEqual(tagQueries, ['jarvis-exclude', 'exclude.from.jarvis']);
  }
});

test('indexing stops on a failed exclusion lookup and skips the tagged body on retry', async () => {
  const { update_embeddings } = require('src/notes/embeddingUpdate');
  const sent = [];
  const model = { embeddings: [], max_block_size: 100, count_tokens: () => 1,
    embed: async text => { sent.push(text); return new Float32Array([1]); } };
  const run = () => update_embeddings([
    { id: 'private', body: 'private text', title: 'Private' },
    { id: 'public', body: 'ordinary text', title: 'Ordinary' },
  ], model, {}, new AbortController(), false);
  joplin.data.get = async () => { throw new Error('tag lookup unavailable'); };
  await assert.rejects(run(), /unavailable/);
  assert.deepEqual(sent, []);
  joplin.data.get = async ([route], options) => {
    if (route === 'search') return { items: [{ title: options.query, id: 'tag' }] };
    return { items: route === 'tags' ? [{ id: 'private' }] : [] };
  };
  const result = await run();
  assert.deepEqual(result.failedNotes, []);
  assert.equal(result.processedCount, 1);
  assert.equal(sent.length, 1);
  assert.match(sent[0], /ordinary text/);
  assert.deepEqual(model.embeddings.map(block => block.id), ['public']);
});

test('collection chat scopes its actual provider request and restores the normal threshold on the next turn', async t => {
  const { chat_with_notes_panel } = require('src/commands/chat');
  const ids = ['a', 'b', 'c'].map(c => c.repeat(32));
  const bodies = ['selected excerpt', 'unrelated excerpt', 'excluded excerpt'];
  const sent = [];
  let corpusPages = 0, pointReads = [];
  const blocks = ids.map((id, i) => ({
    id, title: id, line: 0, level: 0, body_idx: 0, length: bodies[i].length,
    embedding: new Float32Array(i === 0 ? [0.1, 0.99] : [1, 0]),
  }));
  joplin.data.get = async ([route, id, field], options) => {
    if (route === 'search' && options.type === 'tag') return { items: [{ id: 'tag', title: options.query }] };
    if (route === 'search' && options.type === 'note') return { items: [] };
    if (route === 'tags') return { items: [{ id: ids[2] }] };
    if (route === 'search') return options.page === 1 ? { items: [], has_more: true } : { items: [{ id: ids[0] }] };
    if (field) return { items: [] };
    if (route === 'notes' && !id) {
      corpusPages++;
      return { items: ids.map(id => noteMetadata(id)), has_more: false };
    }
    if (options.fields.includes('is_conflict') && !options.fields.includes('body')) pointReads.push(id);
    if (!ids.includes(id)) throw new Error('Note not found');
    return { ...noteMetadata(id), title: id, body: bodies[ids.indexOf(id)], markup_language: 1 };
  };
  const model = { model: true, embeddings: blocks, max_block_size: 100, count_tokens: () => 1,
    embed: async () => new Float32Array([1, 0]) };
  const gen = { _parse_chat: text => [{ role: 'user', content: text }], count_tokens: () => 1,
    context_tokens: 1000, chat: async text => { sent.push(text); return 'answer'; }, clean_completion: text => text };
  const settings = { notes_context_history: 1, notes_min_similarity: 0.8, notes_min_length: 1,
    notes_keyword_weight: 0, notes_max_hits: 1, chat_suffix: '', chat_prefix: '' };
  const run = prompt => chat_with_notes_panel(prompt, [{ role: 'user', content: prompt }], model, gen, settings);
  const { corpusCaches, userDataStore } = require('src/notes/embeddings');
  const { build_shards } = require('src/notes/shards');
  const { quantize_per_row } = require('src/notes/q8');
  model.id = 'fixture';
  t.after(() => corpusCaches.delete(model.id));
  t.mock.method(userDataStore, 'getMeta', async id => ids.includes(id)
    ? { models: { fixture: { epoch: 1, dim: 2 } } } : null);
  t.mock.method(userDataStore, 'getShard', async id => {
    const block = blocks.find(b => b.id === id);
    return build_shards({ epoch: 1, quantized: quantize_per_row([block.embedding]), meta: [
      { title: block.title, lineNumber: 0, headingLevel: 0, bodyStart: 0, bodyLength: block.length },
    ] })[0];
  });
  for (const inUserData of [false, true]) {
    settings.notes_db_in_user_data = inUserData;
    model.embeddings = inUserData ? [] : blocks;
    assert.equal(corpusCaches.has(model.id), false);
    sent.length = corpusPages = 0;
    pointReads = [];
    await run('Notes: invalid');
    assert.equal(sent.length, 0);
    assert.equal(corpusPages, 0);
    await run('question\nSearch: notebook:example');
    assert.match(sent[0], /selected excerpt/);
    assert.doesNotMatch(sent[0], /unrelated excerpt|excluded excerpt/);
    assert.equal(settings.notes_min_similarity, 0.8);
    assert.equal(corpusPages, inUserData ? 1 : 0);
    assert.deepEqual(pointReads, inUserData ? [] : [ids[0]]);
    if (inUserData) assert.equal(corpusCaches.get(model.id).isFullyBuilt(), true);
    corpusPages = 0;
    pointReads = [];
    await run('question');
    assert.match(sent[1], /unrelated excerpt/);
    assert.doesNotMatch(sent[1], /selected excerpt|excluded excerpt/);
    assert.equal(corpusPages, 1);
    assert.deepEqual(pointReads, []);
    corpusPages = 0;
    await run(`question\nNotes: ${ids[0]}`);
    assert.match(sent[2], /selected excerpt/);
    assert.equal(corpusPages, 0);
    assert.deepEqual(pointReads, [ids[0]]);
  }
  // A decomposed query on a cold userData cache falls back to flat retrieval.
  // The complete snapshot must be reused both for the build and ranking.
  corpusCaches.delete(model.id);
  corpusPages = 0;
  pointReads = [];
  sent.length = 0;
  let decompositions = 0;
  gen.complete = async () => { decompositions++; return 'SEARCH: question | KEYWORDS: NONE'; };
  settings.notes_decompose_query = true;
  await run('question');
  assert.equal(decompositions, 1);
  assert.equal(corpusPages, 1);
  assert.deepEqual(pointReads, []);
  assert.match(sent[0], /unrelated excerpt/);
});

test('collection chat rejects stale legacy blocks from an excluded folder before reading note bodies', async t => {
  const { chat_with_notes_panel } = require('src/commands/chat');
  const privateId = 'p'.repeat(32);
  const publicId = 'u'.repeat(32);
  const bodies = { [privateId]: 'excluded folder secret', [publicId]: 'ordinary public context' };
  const bodyReads = [];
  let moved = false;
  const sent = [];
  const original = joplin.data.get;
  t.after(() => { joplin.data.get = original; });
  joplin.data.get = async ([route, id, field], options) => {
    if (route === 'search' && options.type === 'tag') return { items: [] };
    if (route === 'notes' && field) return { items: [] };
    if (route === 'notes' && !id) return { items: [noteMetadata(privateId, 'excluded-folder'), noteMetadata(publicId, 'ordinary-folder')], has_more: false };
    if (route === 'notes' && !options.fields.includes('body') && options.fields.includes('parent_id')) {
      return noteMetadata(id, id === privateId ? 'excluded-folder' : 'ordinary-folder');
    }
    if (route === 'notes' && options.fields.includes('body')) {
      bodyReads.push(id);
      return { ...noteMetadata(id, moved ? 'excluded-folder' : 'ordinary-folder'), title: id, body: bodies[id], markup_language: 1 };
    }
    throw new Error(`Unexpected route: ${route}`);
  };

  const vector = new Float32Array([1, 0]);
  const block = id => ({
    id, title: id, line: 0, level: 0, body_idx: 0, length: bodies[id].length, embedding: vector,
  });
  const model = { id: 'legacy', model: true, embeddings: [block(privateId), block(publicId)],
    max_block_size: 100, count_tokens: () => 1, embed: async () => vector };
  const gen = { _parse_chat: text => [{ role: 'user', content: text }], count_tokens: () => 1,
    context_tokens: 1000, chat: async text => { sent.push(text); return 'answer'; }, clean_completion: text => text };
  const settings = { notes_context_history: 1, notes_min_similarity: 0, notes_min_length: 1,
    notes_keyword_weight: 0, notes_max_hits: 2, notes_db_in_user_data: false,
    notes_exclude_folders: new Set(['excluded-folder']), notes_attach_prev: 0, notes_attach_next: 0,
    chat_suffix: '', chat_prefix: '' };

  let decompositions = 0;
  gen.complete = async () => { decompositions++; return 'SEARCH: question | KEYWORDS: NONE'; };
  for (const decompose of [false, true]) {
    settings.notes_decompose_query = decompose;
    moved = false;
    sent.length = 0;
    bodyReads.length = 0;
    const run = () => chat_with_notes_panel('question', [{ role: 'user', content: 'question' }], model, gen, settings);
    await run();
    assert.deepEqual(bodyReads, [publicId]);
    assert.equal(sent.length, 1);
    assert.match(sent[0], /ordinary public context/);
    assert.doesNotMatch(sent[0], /excluded folder secret/);

    moved = true;
    sent.length = 0;
    bodyReads.length = 0;
    assert.match(await run(), /No notes found/);
    assert.deepEqual(bodyReads, [publicId]);
    assert.equal(sent.length, 0);
  }
  assert.equal(decompositions, 2);
});

test('stale excluded blocks cannot exhaust legacy or warm-cache candidate budgets', async t => {
  const { chat_with_notes_panel } = require('src/commands/chat');
  const { corpusCaches } = require('src/notes/embeddings');
  const good = 'g'.repeat(32), bad = 'b'.repeat(32), modelId = 'crowded-cache';
  const body = 'ordinary public context', query = new Float32Array([1, 0]);
  const count = 1280;
  const bodyReads = [], requests = [];
  t.after(() => corpusCaches.delete(modelId));
  joplin.data.get = async ([route, id, field], options) => {
    if (route === 'search' || field) return { items: [] };
    assert.equal(route, 'notes');
    if (!id) {
      assert.ok(options.fields.includes('is_conflict'));
      return options.page === 1
        ? { items: [noteMetadata(bad, 'excluded')], has_more: true }
        : { items: [noteMetadata(good)], has_more: false };
    }
    if (options.fields.includes('body')) bodyReads.push(id);
    return { ...noteMetadata(id, id === bad ? 'excluded' : 'ordinary'),
      title: id, body: id === bad ? 'excluded private text' : body, markup_language: 1 };
  };
  const legacy = Array.from({ length: count + 1 }, (_, i) => ({
    id: i < count ? bad : good, title: i < count ? bad : good, line: i,
    body_idx: 0, length: body.length, level: 0,
    embedding: i < count ? query : new Float32Array([0.8, 0.6]),
  }));
  const cache = new SimpleCorpusCache();
  cache.dim = 2;
  cache._builtViaEnsureBuilt = true;
  cache.q8Buffer = Int8Array.from([...Array(count).fill([127, 0]).flat(), 100, 50]);
  cache.blocks = legacy.map((block, i) => ({
    noteId: block.id, qOffset: 2 * i, title: block.title, lineNumber: i,
    bodyStart: 0, bodyLength: body.length, headingLevel: 0,
  }));
  const model = { id: modelId, model: true, embeddings: legacy, max_block_size: 100,
    count_tokens: () => 1, embed: async () => query };
  let decompositionCalls = 0;
  const gen = { _parse_chat: text => [{ role: 'user', content: text }], count_tokens: () => 1,
    context_tokens: 1000, chat: async text => { requests.push(text); return 'answer'; },
    clean_completion: text => text,
    complete: async () => { decompositionCalls++; return 'SEARCH: question | KEYWORDS: NONE'; } };
  const settings = { notes_context_history: 1, notes_min_similarity: 0.1, notes_min_length: 1,
    notes_keyword_weight: 0, notes_max_hits: 1, notes_device_profile_effective: 'mobile',
    notes_exclude_folders: new Set(['excluded']), notes_attach_prev: 0, notes_attach_next: 0,
    chat_prefix: '', chat_suffix: '' };
  for (const inUserData of [false, true]) {
    settings.notes_db_in_user_data = inUserData;
    model.embeddings = inUserData ? [] : legacy;
    if (inUserData) corpusCaches.set(modelId, cache);
    for (const decompose of [false, true]) {
      settings.notes_decompose_query = decompose;
      requests.length = bodyReads.length = 0;
      assert.match(await chat_with_notes_panel('question', [{ role: 'user', content: 'question' }],
        model, gen, settings), /answer/);
      assert.equal(requests.length, 1);
      assert.match(requests[0], /ordinary public context/);
      assert.doesNotMatch(requests[0], /excluded private text/);
      assert.deepEqual(bodyReads, [good]);
    }
  }
  assert.equal(decompositionCalls, 2);
});

test('grouped flat and MaxSim searches rank only currently eligible legacy and cached blocks', async t => {
  const { search_by_note } = require('src/notes/searchOrchestration');
  const { find_nearest_notes, corpusCaches } = require('src/notes/embeddings');
  const modelId = 'grouped-stale-cache', current = 'active', good = 'eligible';
  const query = new Float32Array([1, 0]), weaker = new Float32Array([0.8, 0.6]);
  const stale = ['folder-one', 'folder-two', 'folder-three', 'folder-four', 'deleted', 'conflict', 'missing'];
  const metadata = [
    noteMetadata(current), noteMetadata(good),
    ...stale.slice(0, 4).map(id => noteMetadata(id, 'excluded')),
    { ...noteMetadata('deleted'), deleted_time: 1 },
    { ...noteMetadata('conflict'), is_conflict: 1 },
  ];
  const block = (id, line, embedding) => ({
    id, line, embedding, title: id, length: 20, body_idx: 0, level: 0,
  });
  const candidates = Array.from({ length: 1280 }, (_, i) => block(stale[i % stale.length], i, query));
  // Also crowd the cache with the query note's own blocks.
  candidates.push(...Array.from({ length: 8 }, (_, i) => block(current, i, query)));
  candidates.push(block(good, 0, weaker));
  const cache = new SimpleCorpusCache();
  cache.dim = 2;
  cache._builtViaEnsureBuilt = true;
  cache.q8Buffer = Int8Array.from(candidates.flatMap(b => b.id === good ? [102, 76] : [127, 0]));
  cache.blocks = candidates.map((b, i) => ({
    noteId: b.id, qOffset: 2 * i, title: b.title, lineNumber: b.line,
    bodyStart: 0, bodyLength: b.length, headingLevel: 0,
  }));
  const settings = { notes_multi_chunk_search: true, notes_min_similarity: 0.1,
    notes_min_length: 1, notes_max_hits: 1, notes_agg_similarity: 'max',
    notes_device_profile_effective: 'mobile', notes_keyword_weight: 0,
    notes_exclude_folders: new Set(['excluded']) };
  const active = block(current, 0, query);
  const model = { id: modelId, model: true, max_block_size: 100, count_tokens: () => 1, embed: async () => query };
  const original = joplin.data.get;
  t.after(() => { corpusCaches.delete(modelId); joplin.data.get = original; });
  let pages = 0;
  const titleReads = [];
  joplin.data.get = async ([route, id, field], options) => {
    if (route === 'search' || field) return { items: [] };
    assert.equal(route, 'notes');
    if (!id) {
      pages++;
      assert.deepEqual(options.fields, ['id', 'parent_id', 'deleted_time', 'is_conflict']);
      return { items: metadata.map(n => ({ ...n })), has_more: false };
    }
    titleReads.push(id);
    const note = metadata.find(n => n.id === id);
    if (!note) throw new Error('not found');
    return { ...note, title: id };
  };
  for (const inUserData of [false, true]) {
    settings.notes_db_in_user_data = inUserData;
    model.embeddings = inUserData ? [active] : [active, ...candidates];
    if (inUserData) corpusCaches.set(modelId, cache);
    for (const multiChunk of [true, false]) {
      pages = titleReads.length = 0;
      const result = multiChunk
        ? await search_by_note(current, '', model, settings)
        : await find_nearest_notes(model.embeddings, current, 1, '', 'question', model, settings);
      assert.deepEqual(result.map(n => n.id), [good], `userData=${inUserData}, MaxSim=${multiChunk}`);
      assert.equal(pages, 1);
      assert.deepEqual(titleReads, [good]);
    }
  }
});

test('grouped results refill only missing title slots in ranked order', async t => {
  const { group_by_notes } = require('src/notes/embeddings');
  const ids = ['moved', 'first', 'missing', 'second', 'unused'];
  const blocks = ids.map((id, index) => ({ id, similarity: 1 - index * 0.1 }));
  const reads = [];
  const original = joplin.data.get;
  t.after(() => { joplin.data.get = original; });
  joplin.data.get = async ([route, id]) => {
    assert.equal(route, 'notes');
    reads.push(id);
    if (id === 'missing') throw new Error('deleted after ranking');
    return { ...noteMetadata(id, id === 'moved' ? 'excluded' : 'ordinary'), title: id };
  };
  const result = await group_by_notes(blocks, { notes_max_hits: 2, notes_agg_similarity: 'max',
    notes_exclude_folders: new Set(['excluded']) });
  assert.deepEqual(result.map(n => n.id), ['first', 'second']);
  assert.deepEqual(reads, ids.slice(0, 4));
});

test('large candidate pools need only paginated metadata and bodies within the token budget', async t => {
  const { chat_with_notes_panel } = require('src/commands/chat');
  const { corpusCaches } = require('src/notes/embeddings');
  const ids = Array.from({ length: 205 }, (_, i) => i.toString(16).padStart(32, '0'));
  const body = 'ordinary context', vector = new Float32Array([1, 0]);
  const modelId = 'api-budget';
  const legacy = ids.map(id => ({ id, title: id, line: 0, level: 0, body_idx: 0,
    length: body.length, embedding: vector }));
  const cache = new SimpleCorpusCache();
  cache.dim = 2;
  cache._builtViaEnsureBuilt = true;
  cache.q8Buffer = Int8Array.from(ids.flatMap(() => [127, 0]));
  cache.blocks = legacy.map((b, i) => ({ noteId: b.id, title: b.title, lineNumber: 0,
    qOffset: i * 2, bodyStart: 0, bodyLength: body.length, headingLevel: 0 }));
  t.after(() => corpusCaches.delete(modelId));
  const calls = { pages: 0, points: 0, bodies: 0 };
  joplin.data.get = async ([route, id, field], options) => {
    if (route === 'search' || field) return { items: [] };
    assert.equal(route, 'notes');
    if (!id) {
      calls.pages++;
      return { items: ids.slice((options.page - 1) * 100, options.page * 100).map(id => noteMetadata(id)),
        has_more: options.page * 100 < ids.length };
    }
    if (options.fields.includes('body')) calls.bodies++;
    else calls.points++;
    return { ...noteMetadata(id), body, title: id, markup_language: 1 };
  };
  const model = { id: modelId, model: true, embeddings: legacy, max_block_size: 100,
    count_tokens: () => 1, embed: async () => vector };
  const gen = { _parse_chat: text => [{ role: 'user', content: text }], count_tokens: () => 1,
    context_tokens: 21, chat: async text => { assert.match(text, /ordinary context/); return 'answer'; },
    clean_completion: text => text, complete: async () => 'SEARCH: question | KEYWORDS: NONE' };
  const settings = { notes_context_history: 1, notes_min_similarity: 0, notes_min_length: 1,
    notes_keyword_weight: 0, notes_max_hits: 10, chat_prefix: '', chat_suffix: '' };
  for (const warm of [false, true]) {
    settings.notes_db_in_user_data = warm;
    model.embeddings = warm ? [] : legacy;
    if (warm) corpusCaches.set(modelId, cache);
    for (const decompose of [false, true]) {
      settings.notes_decompose_query = decompose;
      calls.pages = calls.points = calls.bodies = 0;
      assert.match(await chat_with_notes_panel('question', [{ role: 'user', content: 'question' }],
        model, gen, settings), /answer/);
      // 205 notes in three pages; no candidate point lookups. One extra
      // body may be read to determine it would exceed the token budget.
      assert.deepEqual(calls, { pages: 3, points: 0, bodies: 2 });
    }
  }
});

test('search revalidates titles and API bodies against current metadata without extra point reads', async () => {
  const { register_api_commands } = require('src/commands/api');
  const id = 'a'.repeat(32), body = 'ordinary context', vector = new Float32Array([1, 0]);
  let mode = 'private', search, titleReads = 0, bodyReads = 0;
  joplin.commands = { register: async cmd => { if (cmd.name === 'jarvis.api.search') search = cmd.execute; } };
  joplin.data.get = async ([route, noteId, field], options) => {
    if (route === 'search' || field) return { items: [] };
    if (!noteId) return { items: [noteMetadata(id)], has_more: false };
    assert.equal(noteId, id);
    if (options.fields.includes('body')) {
      bodyReads++;
      return { ...noteMetadata(id, mode === 'body-moved' ? 'excluded' : 'ordinary'), body, markup_language: 1 };
    }
    assert.ok(options.fields.includes('title'));
    titleReads++;
    if (mode === 'title-failure') throw new Error('metadata unavailable');
    return { ...noteMetadata(id, mode === 'title-moved' ? 'excluded' : 'ordinary'), title: 'Title' };
  };
  const model = { id: 'api', model: true, max_block_size: 100, count_tokens: () => 1, embed: async () => vector,
    embeddings: [{ id, title: 'Title', level: 0, line: 0, body_idx: 0, length: body.length, embedding: vector }] };
  await register_api_commands({ model_embed: model, settings: { notes_min_similarity: 0, notes_min_length: 1,
    notes_keyword_weight: 0, notes_max_hits: 1, notes_exclude_folders: new Set(['excluded']) } });
  for (mode of ['title-failure', 'title-moved', 'body-moved', 'private']) {
    titleReads = bodyReads = 0;
    const result = await search({ query: 'question' });
    assert.equal(result.ok, true);
    assert.equal(titleReads, 1);
    assert.equal(bodyReads, ['title-failure', 'title-moved'].includes(mode) ? 0 : 1);
    assert.equal(result.results.length, mode === 'private' ? 1 : 0);
    if (mode === 'private') assert.equal(result.results[0].blocks[0].text, body);
  }
});

test('corpus eligibility fails closed on incomplete lifecycle fields or interrupted paging', async () => {
  const { get_current_corpus_note_ids, is_currently_eligible_note } = require('src/notes/noteHelpers');
  for (const field of ['parent_id', 'deleted_time', 'is_conflict']) {
    const note = noteMetadata('example');
    delete note[field];
    assert.equal(is_currently_eligible_note(note, 'example', {}), false, field);
  }
  let fail = false;
  joplin.data.get = async ([route], options) => {
    assert.equal(route, 'notes');
    if (options.page === 1) return { items: [noteMetadata('ok'), { id: 'partial', parent_id: 'ordinary' }], has_more: true };
    if (fail) throw new Error('page unavailable');
    return { items: [noteMetadata('later')], has_more: false };
  };
  assert.deepEqual([...await get_current_corpus_note_ids({}, new Set())], ['ok', 'later']);
  fail = true;
  await assert.rejects(get_current_corpus_note_ids({}, new Set()), /page unavailable/);
});

test('editor preview scopes a long turn before trimming model input', async () => {
  const { chat_with_notes } = require('src/commands/chat');
  const { TextGenerationModel } = require('src/models/models');
  const a = 'a'.repeat(32), b = 'b'.repeat(32);
  const bodies = { [a]: 'amber source', [b]: 'cobalt source' };
  const vector = new Float32Array([1, 0]);
  const model = { model: true, max_block_size: 100, count_tokens: () => 1, embed: async () => vector,
    embeddings: Object.entries(bodies).map(([id, body]) => ({ id, title: id, line: 0, body_idx: 0,
      length: body.length, embedding: vector })) };
  let text, sent, panelHtml;
  const gen = { _parse_chat: TextGenerationModel.prototype._parse_chat, base_chat: [],
    user_prefix: 'User:', model_prefix: 'Assistant:', memory_tokens: 128, context_tokens: 1000,
    count_tokens: value => value.length, chat: async value => { sent = value; return ''; } };
  joplin.commands = { execute: async (_, command) => command.name === 'getRange' ? text : { line: 2, ch: 80 } };
  joplin.workspace = { selectedNoteIds: async () => ['editor'], selectedNote: async () => ({ id: 'editor', title: 'Chat', body: text }) };
  joplin.views.panels = { setHtml: (_, html) => { panelHtml = html; } };
  joplin.settings = { values: async () => ({ notes_exclude_folders: '', chat_prefix: '', chat_suffix: '',
    notes_context_history: 1, notes_keyword_weight: 0, notes_min_similarity: 0, notes_min_length: 1 }) };
  joplin.data.get = async ([route, id, field], options) => {
    if (route === 'search') return { items: options.type === 'tag' ? [] : [{ id: a }] };
    if (field) return { items: [] };
    if (route === 'folders') return privateFolder(id);
    if (!id) return { items: [noteMetadata(a), noteMetadata(b)], has_more: false };
    return { ...noteMetadata(id), title: id, body: bodies[id], is_shared: 0, share_id: '' };
  };
  for (const directive of [`Notes: ${a}`, 'Search: notebook:Trial']) {
    text = `User: Notes: ${b}\nAssistant: Previous answer\nHeading\n===\n${'old text '.repeat(36)}\nUser: ${directive}\nEARLY-MARKER ${'ordinary words '.repeat(40)}final question`;
    sent = undefined;
    await chat_with_notes(model, gen, 'panel', true);
    assert.match(sent, /amber source/);
    assert.match(sent, /final question/);
    assert.doesNotMatch(sent, /cobalt source|EARLY-MARKER/);
  }
  text = `User: Notes: ${a}\nUser: ${'ordinary words '.repeat(40)}final question`;
  await chat_with_notes(model, gen, 'panel', true);
  assert.match(sent, /amber source/);
  assert.match(sent, /cobalt source/);
  assert.ok(panelHtml.includes(a));
  text = 'User: Notes: invalid';
  sent = undefined;
  await chat_with_notes(model, gen, 'panel', true);
  assert.match(panelHtml, /No notes found/);
  assert.ok(!panelHtml.includes(a));
  assert.equal(sent, undefined);
});

test('cancelling editor collection chat for either shared-state marker stops it before parsing retrieval directives', async () => {
  const { chat_with_notes } = require('src/commands/chat');
  const id = 's'.repeat(32);
  const prompts = [];
  let editorCalls = 0, providerCalls = 0, shareState;
  joplin.workspace = { selectedNoteIds: async () => [id] };
  joplin.views.dialogs.showMessageBox = async text => { prompts.push(text); return 1; };
  joplin.commands = { execute: async () => { editorCalls++; } };
  joplin.data.get = async ([route, key]) => route === 'folders' ? privateFolder(key) :
    { id, title: 'Shared chat', parent_id: 'parent', ...shareState };
  for (shareState of [{ is_shared: 1, share_id: '' }, { is_shared: 0, share_id: 'collaboration' }]) {
    await chat_with_notes({ model: true }, { chat: async () => { providerCalls++; } }, 'panel');
  }
  assert.equal(prompts.length, 2);
  assert.match(prompts[0], /Shared chat.*public/);
  assert.match(prompts[1], /Shared chat.*shared/);
  shareState = {};
  await assert.rejects(chat_with_notes({ model: true }, {}, 'panel'), /Unable to verify/);
  assert.equal(editorCalls, 0);
  assert.equal(providerCalls, 0);
});

test('only one editor command proceeds while confirmation is pending, without blocking preview', async () => {
  const { begin_editor_chat } = require('src/commands/chat');
  let id = 'published';
  joplin.workspace = { selectedNoteIds: async () => [id] };
  joplin.data.get = async ([route, key]) => route === 'folders' ? privateFolder(key) :
    { ...privateFolder(key), is_shared: 1, parent_id: 'parent' };
  const opened = Promise.withResolvers();
  const answer = Promise.withResolvers();
  let prompts = 0;
  joplin.views.dialogs.showMessageBox = () => {
    prompts++;
    opened.resolve();
    return answer.promise;
  };

  const first = begin_editor_chat(false);
  const duplicate = begin_editor_chat(false);
  await opened.promise;
  assert.ok(await begin_editor_chat(true));
  answer.resolve(0);
  assert.ok(await first);
  assert.equal(await duplicate, null);
  assert.equal(prompts, 1);
  assert.ok(await begin_editor_chat(false));
  assert.equal(prompts, 1);

  id = 'another';
  joplin.views.dialogs.showMessageBox = async () => { throw new Error('dialog failed'); };
  await assert.rejects(begin_editor_chat(false), /dialog failed/);
  joplin.views.dialogs.showMessageBox = async () => 0;
  assert.ok(await begin_editor_chat(false));
});

test('editor collection chat rechecks sharing before write-back and preserves private-note replies', async () => {
  const { chat_with_notes } = require('src/commands/chat');
  const editorId = 'e'.repeat(32), sourceId = 'p'.repeat(32);
  const sourceBody = 'private source text';
  const vector = new Float32Array([1, 0]);
  const writes = [];
  const requests = [];
  let shared = false, sharedAncestor = false, inheritedId = '';
  let shareAncestorDuringAnswer = false;
  let shareDuringAnswer = true;
  let switchDuringAnswer = false;
  let selectedId = editorId;
  joplin.workspace = { selectedNoteIds: async () => [selectedId], selectedNote: async () => ({
    id: selectedId, title: 'Private chat', body: 'User: summarize my notes', markup_language: 1,
  }) };
  joplin.commands = { execute: async (name, command) => {
    if (name === 'editor.execCommand' && command.name === 'getCursor') return { line: 0, ch: 24 };
    if (name === 'editor.execCommand' && command.name === 'getRange') return 'User: summarize my notes';
    if (name === 'editor.execCommand' && command.name === 'jarvis.replaceSelectionAround') {
      writes.push(command.args[0]);
      return;
    }
    if (name === 'selectedText') return writes.at(-1);
    throw new Error(`Unexpected editor command: ${name}`);
  } };
  joplin.settings = { values: async () => ({
    notes_exclude_folders: '', notes_context_history: 1, notes_keyword_weight: 0,
    notes_min_similarity: 0, notes_min_length: 1, notes_max_hits: 1,
    chat_prefix: '', chat_suffix: '', notes_panel_user_style: '',
  }) };
  joplin.views.panels = { setHtml: async () => {} };
  joplin.data.get = async ([route, id, field], options) => {
    if (route === 'notes' && id === editorId && options?.fields?.includes('is_shared')) {
      return { ...noteMetadata(id, 'child'), is_shared: shared ? 1 : 0, share_id: shared ? 'collaboration' : inheritedId };
    }
    if (route === 'search' && options.type === 'tag') return { items: [] };
    if (field) return { items: [] };
    if (route === 'folders') {
      if (id === 'child') return { ...privateFolder(id), parent_id: 'ancestor' };
      return { ...privateFolder(id), share_id: sharedAncestor ? 'collaboration' : '' };
    }
    if (route === 'notes' && !id) return { items: [noteMetadata(sourceId)], has_more: false };
    if (route === 'notes' && id === sourceId) {
      return { ...noteMetadata(id), title: 'Private source', body: sourceBody, markup_language: 1 };
    }
    throw new Error(`Unexpected data read: ${route}/${id ?? ''}`);
  };
  const model = {
    model: true, embeddings: [{ id: sourceId, title: 'Private source', line: 0, level: 0,
      body_idx: 0, length: sourceBody.length, embedding: vector }],
    max_block_size: 100, count_tokens: () => 1, embed: async () => vector,
  };
  const gen = {
    _parse_chat: text => [{ role: 'user', content: text }], count_tokens: () => 1,
    user_prefix: 'User:', model_prefix: 'Assistant:', memory_tokens: 1000, context_tokens: 1000,
    chat: async text => {
      requests.push(text);
      if (shareDuringAnswer) shared = true;
      if (shareAncestorDuringAnswer) sharedAncestor = true;
      if (switchDuringAnswer) selectedId = 'other';
      return 'private answer\nUser:';
    },
  };

  sharedAncestor = true;
  joplin.views.dialogs.showMessageBox = async () => 1;
  await chat_with_notes(model, gen, 'panel');
  assert.equal(requests.length, 0);
  assert.deepEqual(writes, []);
  sharedAncestor = false;
  await assert.rejects(chat_with_notes(model, gen, 'panel'), /sharing status changed/);
  assert.equal(requests.length, 1);
  assert.match(requests[0], /private source text/);
  assert.deepEqual(writes, ['\n\nGenerating notes response...']);

  shared = false;
  shareDuringAnswer = false;
  shareAncestorDuringAnswer = true;
  writes.length = 0;
  await assert.rejects(chat_with_notes(model, gen, 'panel'), /sharing status changed/);
  assert.deepEqual(writes, ['\n\nGenerating notes response...']);
  sharedAncestor = false;
  shareAncestorDuringAnswer = false;
  writes.length = 0;
  switchDuringAnswer = true;
  await assert.rejects(chat_with_notes(model, gen, 'panel'), /selected note changed/);
  assert.deepEqual(writes, ['\n\nGenerating notes response...']);
  selectedId = editorId;
  switchDuringAnswer = false;
  writes.length = 0;
  await chat_with_notes(model, gen, 'panel');
  assert.equal(writes[0], '\n\nGenerating notes response...');
  assert.match(writes[1], /private answer/);
  assert.match(writes[1], new RegExp(sourceId));

  const { on_editor_selection } = require('src/commands/chat');
  sharedAncestor = true;
  let prompts = 0;
  joplin.views.dialogs.showMessageBox = async () => { prompts++; return 0; };
  writes.length = 0;
  await chat_with_notes(model, gen, 'panel', true);
  assert.equal(prompts, 0);
  assert.deepEqual(writes, []);
  // Sync fills the note's inherited share ID while the model is answering.
  gen.chat = async () => {
    inheritedId = 'collaboration';
    return 'answer after sync';
  };
  await chat_with_notes(model, gen, 'panel');
  assert.match(writes[1], /answer after sync/);
  on_editor_selection([editorId]);
  await chat_with_notes(model, gen, 'panel');
  assert.equal(prompts, 1);
  assert.equal(writes.length, 4);
  on_editor_selection(['other']);
  on_editor_selection([editorId]);
  await chat_with_notes(model, gen, 'panel');
  assert.equal(prompts, 2);
  shared = true;
  await chat_with_notes(model, gen, 'panel');
  assert.equal(prompts, 3);
  const before = writes.length;
  gen.chat = async () => {
    on_editor_selection(['other']);
    on_editor_selection([editorId]);
    return 'stale answer';
  };
  await assert.rejects(chat_with_notes(model, gen, 'panel'), /selected note changed/);
  assert.equal(writes.length, before + 1);
});

test('editor replacement does not fall back into a different note or clean up a newly shared note', async t => {
  const { replace_selection, begin_editor_chat } = require('src/commands/chat');
  const id = 'private';
  let selectedId = id, shared = false, shareOnSetText = false;
  const writes = [];
  joplin.workspace = {
    selectedNote: async () => ({ id: selectedId, body: 'existing body' }),
    selectedNoteIds: async () => [selectedId],
  };
  joplin.data.get = async ([route, id]) => route === 'folders' ? privateFolder(id) : ({ id: selectedId, parent_id: 'ordinary', is_shared: shared ? 1 : 0, share_id: '' });
  joplin.data.put = async () => { writes.push('data.put'); };
  joplin.commands = { execute: async name => {
    if (name === 'editor.execCommand') {
      if (!shareOnSetText) selectedId = 'other';
      throw new Error('Editor-specific command unavailable');
    }
    writes.push(name);
    if (name === 'editor.setText') shared = true;
  } };
  const target = await begin_editor_chat(false);
  await assert.rejects(replace_selection('private answer', target), /selected note changed/);
  assert.deepEqual(writes, []);

  selectedId = id;
  shareOnSetText = true;
  await assert.rejects(replace_selection('private answer', target), /sharing status changed/);
  assert.deepEqual(writes, ['replaceSelection', 'editor.setText']);
});

test('destination privacy detects a shared ancestor and rejects missing metadata and cyclic folder ancestry', async () => {
  const { read_destination } = require('src/notes/destinationPrivacy');
  let mode = 'shared';
  joplin.data.get = async ([route, id]) => {
    if (route === 'notes') return { ...privateFolder(id), parent_id: 'child' };
    if (id === 'child') return { ...privateFolder(id), parent_id: 'parent' };
    if (mode === 'shared') return { ...privateFolder(id), share_id: 'share' };
    if (mode === 'partial') return { id, parent_id: '', is_shared: 0 };
    if (mode === 'cycle') return { ...privateFolder(id), parent_id: 'child' };
    if (mode === 'failure') throw new Error('metadata unavailable');
    return privateFolder(id);
  };
  assert.equal((await read_destination('notes', 'note')).shared, true);
  for (mode of ['partial', 'cycle']) {
    await assert.rejects(read_destination('folders', 'child'), /Unable to verify/);
  }
  mode = 'failure';
  await assert.rejects(read_destination('notes', 'note'), /metadata unavailable/);
  mode = 'private';
  assert.equal((await read_destination('notes', 'note')).shared, false);
});

test('sync preserves inherited approval but a different share or publication changes it', async () => {
  const { read_destination } = require('src/notes/destinationPrivacy');
  const root = { ...privateFolder('root'), share_id: 'team' };
  const child = { ...privateFolder('child'), parent_id: 'root' };
  const note = { ...privateFolder('note'), parent_id: 'child' };
  joplin.data.get = async ([, id]) => ({ ...({ root, child, note })[id] });
  const read = () => read_destination('notes', 'note');
  const original = await read();
  child.share_id = 'team';
  note.share_id = 'team';
  assert.equal((await read()).key, original.key);
  assert.equal((await read()).inheritedKey, (await read_destination('folders', 'child')).key);

  child.share_id = 'another team';
  const moved = await read();
  assert.notEqual(moved.key, original.key);
  assert.equal(moved.inheritedKey, undefined);
  child.share_id = 'team';
  note.is_shared = 1;
  const published = await read();
  assert.notEqual(published.key, original.key);
  assert.equal(published.inheritedKey, undefined);
});

test('panel confirmation follows the conversation and saved destination across selection changes', async () => {
  const { initialize_chat_panel } = require('src/chatPanel');
  let message, selectedFolder = 'shared-child', savedFolder, ancestorShared = true, savedNoteShared = false;
  let savedShareId = '';
  const posted = [], updated = [];
  joplin.views.panels = { create: () => 'chat', addScript() {}, setHtml() {}, onMessage: (_, fn) => { message = fn; } };
  joplin.workspace = { selectedNote: async () => ({ parent_id: selectedFolder }) };
  joplin.data.get = async ([route, id]) => {
    if (route === 'notes') return { ...privateFolder(id), parent_id: savedFolder,
      is_shared: savedNoteShared ? 1 : 0, share_id: savedShareId };
    if (id === 'shared-child') return { ...privateFolder(id), parent_id: 'ancestor' };
    if (id === 'ancestor') return { ...privateFolder(id), share_id: ancestorShared ? 'collaboration' : '' };
    return privateFolder(id);
  };
  joplin.data.post = async (path, _, note) => { posted.push(note); savedFolder = note.parent_id; return { id: 'saved', ...note }; };
  joplin.data.put = async (path, _, note) => updated.push([path, note]);
  await initialize_chat_panel(() => ({ settings: { chat_prefix: '', chat_suffix: '' } }));
  await message({ type: 'newChat' });
  const history = [{ role: 'assistant', content: 'private context' }];
  const save = () => message({ type: 'savePanelChatToNote', history });
  const prompts = [];
  let choice = 1;
  joplin.views.dialogs.showMessageBox = async text => { prompts.push(text); return choice; };
  assert.match((await save()).text, /cancelled/);
  assert.equal(posted.length, 0);
  choice = 0;
  assert.match((await save()).text, /Saved to note/);
  assert.equal(posted[0].parent_id, 'shared-child');
  assert.equal(prompts.length, 2);
  // The first sync after creation copies the notebook share ID to the saved note.
  savedShareId = 'collaboration';
  selectedFolder = 'ordinary';
  await message({ type: 'initPanel' });
  assert.match((await save()).text, /Updated note/);
  assert.equal(prompts.length, 2);
  assert.deepEqual(updated[0][0], ['notes', 'saved']);
  assert.match(updated[0][1].body, /private context/);

  savedNoteShared = true;
  choice = 1;
  assert.match((await save()).text, /cancelled/);
  assert.match(prompts.at(-1), /public/);
  assert.equal(updated.length, 1);
  choice = 0;
  await save();
  await save();
  assert.equal(prompts.length, 4);
  savedFolder = 'ordinary';
  savedShareId = '';
  await save();
  assert.equal(prompts.length, 5);
  savedNoteShared = false;
  await save();
  assert.equal(prompts.length, 5);

  selectedFolder = 'shared-child';
  await message({ type: 'newChat' });
  await save();
  assert.equal(prompts.length, 6);
  assert.equal(posted.length, 2);
  await message({ type: 'newChat' });
  joplin.views.dialogs.showMessageBox = async () => { ancestorShared = false; return 0; };
  assert.match((await save()).text, /sharing status changed/);
  assert.equal(posted.length, 2);
  await save();
  assert.equal(posted.length, 3);

  await message({ type: 'newChat' });
  ancestorShared = true;
  joplin.views.dialogs.showMessageBox = async () => { selectedFolder = 'other'; return 0; };
  assert.match((await save()).text, /Save failed/);
  assert.equal(posted.length, 3);
  selectedFolder = 'shared-child';
  joplin.views.dialogs.showMessageBox = async () => {
    await message({ type: 'newChat' });
    return 0;
  };
  assert.match((await save()).text, /Save failed/);
  assert.equal(posted.length, 3);
});

test('dialog values and Related Notes render note content as literal text', async () => {
  const { createDocument } = require('@mixmark-io/domino');
  const { get_completion_params } = require('src/commands/ask');
  const { update_panel } = require('src/ux/panel');
  const { parse_dropdown_json } = require('src/ux/settings');
  const sample = 'A & B "</textarea>" <strong>draft</strong>';
  let html;
  joplin.commands = { execute: async () => sample };
  joplin.views.dialogs = { setHtml: async (_, value) => { html = value; }, addScript() {}, setButtons() {},
    setFitToContent() {}, open: async () => ({ id: 'cancel' }) };
  const options = parse_dropdown_json({ [sample]: sample }, sample);
  await get_completion_params('ask', { instruction: options });
  const dialog = createDocument(html);
  assert.equal(dialog.querySelector('textarea').value, sample);
  assert.equal(dialog.querySelector('option').value, sample);
  assert.equal(dialog.querySelector('option').textContent, sample);
  joplin.views.panels = { setHtml: async (_, value) => { html = value; } };
  await update_panel('notes', [{ id: 'note', title: sample, embeddings: [] }], { notes_panel_user_style: '' });
  assert.equal(createDocument(html).querySelector('summary a').textContent, sample);
});

test('new and restored chat show remote images as links and save original Markdown', async () => {
  const { initialize_chat_panel } = require('src/chatPanel');
  const { createDocument } = require('@mixmark-io/domino');
  let message;
  let saved;
  joplin.views.panels = { create: () => 'chat', addScript() {}, setHtml() {}, onMessage: (_, fn) => { message = fn; } };
  joplin.workspace = { selectedNote: async () => ({ parent_id: 'folder' }) };
  joplin.data.get = async ([route, id]) => {
    assert.equal(route, 'folders');
    return privateFolder(id);
  };
  joplin.data.post = async (_, __, note) => { saved = note; return { id: 'saved', ...note }; };
  const local = ':/' + 'a'.repeat(32);
  const markdown = `![figure](//example.org/chart) ![attachment](${local}) [*![linked figure](https://example.org/thumbnail)*](https://example.org/article)`;
  await initialize_chat_panel(() => ({ settings: { chat_prefix: '', chat_suffix: '' },
    model_gen: { model: true, chat: async () => markdown, clean_completion: value => value } }));
  await message({ type: 'newChat' });
  const history = [{ role: 'user', content: 'show figure' }];
  const reply = await message({ type: 'chat', history, prompt: 'show figure' });
  const restored = await message({ type: 'initPanel' });
  for (const html of [reply.html, restored.history.at(-1).html]) {
    const doc = createDocument(html);
    assert.equal(doc.querySelectorAll('img').length, 1);
    assert.equal(doc.querySelector('img').getAttribute('src'), local);
    const links = Array.from(doc.querySelectorAll('a'), link => [link.getAttribute('href'), link.textContent]);
    assert.deepEqual(links, [['https://example.org/chart', 'figure'], ['https://example.org/article', 'linked figure']]);
  }
  await message({ type: 'savePanelChatToNote', history: [...history, { role: 'assistant', content: markdown }] });
  assert.ok(saved.body.includes(markdown));
});

test('excerpt matching preserves literal punctuation, whole words, phrases and prefixes', () => {
  const { compile_search_keywords: match } = require('src/utils');
  assert.ok(match('title:project "clinical study" treat* C++ [v2]')('Clinical study of treatments in C++ [v2].'));
  assert.ok(match('tag:private')('any excerpt'));
  assert.ok(match('A.B')('literal a.b'));
  assert.equal(match('A.B')('a-b'), false);
  assert.equal(match('cat')('catalogue'), false);
  assert.equal(match('"two words"')('two other words'), false);
  assert.ok(match('a---b')('a---b'));
});

test('PubMed abstracts and PMC article text survive parser updates', async t => {
  const { runPubmedQuery, getPubmedFullText } = require('src/research/pubmed');
  const abstract = '<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article>' +
    '<ArticleTitle>Study</ArticleTitle><Abstract><AbstractText>Measure A &amp; B. &#945; &#x3B2; &amp;lt;</AbstractText></Abstract>' +
    '</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>';
  const article = '<pmc-articleset><article><body><sec><title>Results</title><p>Résumé of A &amp; B. &#945; &#x3B2; &amp;lt;</p></sec></body></article></pmc-articleset>';
  t.mock.method(global, 'fetch', async input => {
    const url = new URL(input);
    if (url.pathname.endsWith('esearch.fcgi')) return Response.json({ esearchresult: { idlist: ['1'] } });
    if (url.hostname === 'icite.od.nih.gov') return Response.json({ data: [] });
    return new Response(url.searchParams.get('db') === 'pmc' ? article : abstract);
  });
  const [paper] = await runPubmedQuery('study', 1, {});
  assert.match(paper.text, /Measure A & B\. α β &lt;/);
  const full = await getPubmedFullText({ ...paper, pmcid: 'PMC1' }, {});
  assert.equal(full.full_text_retrieved, true);
  assert.match(full.text, /Résumé of A & B\. α β &lt;/);
});

test('HTML notes preserve readable text without a browser DOM', async () => {
  const { htmlToText } = require('src/utils');
  assert.match(await htmlToText('<html><body><article><p>Plain note text.</p></article></body></html>'), /Plain note text/);
});

test('oversized PubMed batches retain neighbouring papers in order and stop at a single PMID', async t => {
  const { runPubmedQuery } = require('src/research/pubmed');
  const requests = [];
  t.mock.method(global, 'fetch', async input => {
    const url = new URL(input);
    if (url.pathname.endsWith('esearch.fcgi')) return Response.json({ esearchresult: { idlist: ['1', '2', '3'] } });
    if (url.hostname === 'icite.od.nih.gov') return Response.json({ data: [] });
    const ids = url.searchParams.get('id');
    requests.push(ids);
    if (ids.includes('2')) return new Response('oversized', { headers: { 'content-length': String(4 * 1024 * 1024 + 1) } });
    return new Response(`<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>${ids}</PMID><Article><ArticleTitle>Study ${ids}</ArticleTitle><Abstract><AbstractText>Trial record</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>`);
  });
  const papers = await runPubmedQuery('trial', 3, {});
  assert.deepEqual(requests, ['1,2,3', '1,2', '1', '2', '3']);
  assert.deepEqual(papers.map(paper => paper.pmid), ['1', '3']);
});

test('oversized chunked PMC responses cancel once and retain the abstract', async t => {
  const { getPubmedFullText } = require('src/research/pubmed');
  let cancelled = false;
  let calls = 0;
  const chunk = new Uint8Array(1024 * 1024);
  t.mock.method(global, 'fetch', async () => {
    calls++;
    return new Response(new ReadableStream({
      pull(controller) { controller.enqueue(chunk); },
      cancel() { cancelled = true; },
    }));
  });
  const paper = await getPubmedFullText({ pmcid: 'PMC1', text: 'Original abstract' }, {});
  assert.equal(paper.text, 'Original abstract');
  assert.equal(paper.full_text_retrieved, false);
  assert.equal(calls, 1);
  assert.equal(cancelled, true);
});
