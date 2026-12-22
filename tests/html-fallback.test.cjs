const test = require('node:test');
const assert = require('node:assert/strict');

test('HTML conversion without a browser DOM drops script and style nodes and keeps formatting', async () => {
  global.joplin = {};
  const { htmlToText } = require('src/utils');
  const markdown = await htmlToText('<p>Keep <strong>this</strong>.</p><script>ignored()</script><style>ignored {}</style>');
  assert.equal(markdown, 'Keep **this**.');
});
