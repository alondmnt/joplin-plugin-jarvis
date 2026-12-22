const test = require('node:test');
const assert = require('node:assert/strict');

test('provider headers follow the hostname independently of path and query', async t => {
  global.joplin = {};
  const { query_embedding } = require('src/models/openai');
  const request = t.mock.method(global, 'fetch', async () => Response.json({ data: [{ embedding: [1] }] }));
  for (const [url, azure, anthropic] of [
    ['https://demo.openai.Azure.com/v1', true, false],
    ['https://API.Anthropic.com:443/v1', false, true],
    ['https://example.org/azure.com?provider=api.anthropic.com', false, false],
    ['https://otherazure.com/v1', false, false],
  ]) {
    await query_embedding('text', 'model', 'test', false, url);
    const { headers } = request.mock.calls.at(-1).arguments[1];
    assert.equal(headers['api-key'], azure ? 'test' : undefined);
    assert.equal(headers['anthropic-dangerous-direct-browser-access'], anthropic ? 'true' : undefined);
    assert.equal(headers.Authorization, 'Bearer test');
  }
});
