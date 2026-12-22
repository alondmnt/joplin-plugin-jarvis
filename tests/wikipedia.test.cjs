const test = require('node:test');
const assert = require('node:assert/strict');

test('Wikipedia introductions and full articles preserve plain text comparisons', async t => {
  global.joplin = {};
  const { search_wikipedia } = require('src/research/wikipedia');
  const requests = [];
  t.mock.method(global, 'fetch', async input => {
    const params = new URL(input).searchParams;
    if (params.has('list')) return Response.json({ query: { search: [{ pageid: 1, timestamp: '2025', title: 'Study' }] } });
    requests.push([params.has('explaintext'), params.has('exintro')]);
    return Response.json({ query: { pages: { 1: { extract: ' x < y and z > w ' } } } });
  });
  const replies = ['study', '[0]', 'summary', 'NOT RELEVANT'];
  const model = { complete: async () => replies.shift(), count_tokens: () => 10, max_tokens: 1000 };
  const page = await search_wikipedia(model, 'study', { questions: 'study' }, {});
  assert.deepEqual(requests, [[true, true], [true, false]]);
  assert.equal(page.excerpt, 'x < y and z > w');
  assert.equal(page.text, page.excerpt);
});
