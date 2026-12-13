const test = require('node:test');
const assert = require('node:assert/strict');

global.joplin = {
  settings: { value: async () => 'test-key' },
  views: { dialogs: { create: () => 'preview', showMessageBox: async () => 1 } },
};
const { load_generation_model } = require('src/models/models');
const { register_settings } = require('src/ux/settings');

test('the picker shows the saved legacy model only in the profile using it', async t => {
  let savedModel = 'gpt-5.6-sol';
  let metadata;
  const settings = {
    registerSection: async () => {},
    registerSettings: async items => { metadata = items.model; },
    value: async () => savedModel ?? metadata.value,
  };
  const originalSettings = global.joplin.settings;
  global.joplin.settings = settings;
  t.after(() => { global.joplin.settings = originalSettings; });
  await register_settings();
  assert.equal(metadata.options[savedModel], 'gpt-5.6-sol (previously selected)');
  savedModel = undefined;
  await register_settings();
  assert.equal(metadata.value, 'gpt-6-luna');
  assert.ok(metadata.options[metadata.value]);
  assert.equal(metadata.options['gpt-5.6-sol'], undefined);
});

test('GPT-6 presets omit sampling controls while custom endpoints keep them', async t => {
  const requests = [];
  t.mock.method(global, 'fetch', async (url, options) => {
    requests.push({ url, body: JSON.parse(options.body) });
    return Response.json({ choices: [{ message: { content: 'ok' } }] });
  });
  const settings = {
    model: 'gpt-6.3-astra', chat_system_message: 'Be concise.', temperature: 0.3, top_p: 0.8,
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

test('Gemini chat and completion use the sampling controls supported by the selected model', async t => {
  const requests = [];
  t.mock.method(global, 'fetch', async (url, options) => {
    requests.push({ url: String(url), config: JSON.parse(options.body).generationConfig ?? {} });
    return Response.json({ candidates: [{ content: { role: 'model', parts: [{ text: 'ok' }] } }] });
  });
  for (const id of ['gemini-4-carbon', 'gemini-3.5-flash-lite']) {
    const model = await load_generation_model({ model: id, temperature: 0.6, top_p: 0.8 });
    assert.equal(await model._chat([{ role: 'user', content: 'Hello' }]), 'ok');
    assert.equal(await model._complete('Hello'), 'ok');
    assert.equal(requests.length, 2);
    for (const { url, config } of requests.splice(0)) {
      assert.ok(url.includes(`/models/${id}:generateContent`));
      if (id === 'gemini-4-carbon') {
        assert.equal('temperature' in config, false);
        assert.equal('topP' in config, false);
      } else {
        assert.equal(config.temperature, 0.3);
        assert.equal(config.topP, 0.8);
      }
    }
  }
});
