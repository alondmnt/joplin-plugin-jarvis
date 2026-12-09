const test = require('node:test');
const assert = require('node:assert/strict');
const { JSDOM } = require('jsdom');

test('HTML notes use DOMPurify in a browser DOM before Markdown conversion', async t => {
  const { window } = new JSDOM('');
  // DOMPurify binds to the window on import, as it does in the plugin webview.
  global.window = window;
  global.DOMParser = window.DOMParser;
  global.joplin = {};
  t.after(() => {
    delete global.joplin;
    delete global.DOMParser;
    delete global.window;
    window.close();
  });
  const purifier = require('dompurify');
  assert.equal(purifier.isSupported, true);
  const sanitise = t.mock.method(purifier, 'sanitize');
  const { htmlToText } = require('src/utils');
  const markdown = await htmlToText('<article><p>A <strong>bold</strong> and <del>retired</del> label.</p></article>');

  assert.equal(sanitise.mock.callCount(), 1);
  assert.match(markdown, /A \*\*bold\*\* and retired label\./);
});
