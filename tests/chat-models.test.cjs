const test = require('node:test');
const assert = require('node:assert/strict');

global.joplin = {
  settings: { value: async () => 'test-key' },
  views: { dialogs: { create: () => 'preview', showMessageBox: async () => 1 } },
};
const { load_generation_model } = require('src/models/models');

test('GPT-6 presets omit sampling controls while custom endpoints keep them', async t => {
  const requests = [];
  t.mock.method(global, 'fetch', async (url, options) => {
    requests.push({ url, body: JSON.parse(options.body) });
    return Response.json({ choices: [{ message: { content: 'ok' } }] });
  });
  const settings = {
    model: 'gpt-6.2-sol', chat_system_message: 'Be concise.', temperature: 0.3, top_p: 0.8,
  };
  const custom = {
    ...settings, model: 'openai-custom', chat_openai_model_id: settings.model,
    chat_openai_model_type: true, chat_openai_endpoint: 'http://localhost:11434/v1/chat/completions',
  };
  for (const selection of [settings, custom]) {
    const model = await load_generation_model(selection);
    assert.equal(await model._complete('Hello'), 'ok');
  }
  const [preset, local] = requests;
  assert.equal(preset.url, 'https://api.openai.com/v1/chat/completions');
  assert.equal(preset.body.model, settings.model);
  assert.equal(preset.body.messages[0].content, settings.chat_system_message);
  assert.equal('temperature' in preset.body, false);
  assert.equal('top_p' in preset.body, false);
  assert.equal(local.url, custom.chat_openai_endpoint);
  assert.equal(local.body.temperature, settings.temperature);
  assert.equal(local.body.top_p, settings.top_p);
});
