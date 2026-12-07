'use strict';

const assert = require('node:assert/strict');
const {composeSignPhrase} = require('../static/sign-demo.js');
const {clips} = require('../static/sign-demo.json');

const labels = result => result.items.map(({label}) => label);
assert.deepEqual(labels(composeSignPhrase('HOLA, yo quiero comer.', clips)),
  ['Hola', 'Yo', 'Querer', 'Comer']);
assert.deepEqual(labels(composeSignPhrase('Te quiero!', clips)), ['Te quiero']);
assert.deepEqual(composeSignPhrase('Yo soy Ana', clips).missing, ['soy', 'ana']);
assert.deepEqual(composeSignPhrase('A', clips), {items: [], missing: ['a']});
assert.deepEqual(labels(composeSignPhrase('Si\u0301', clips)), ['Sí']);
assert.deepEqual(composeSignPhrase('si', clips).missing, ['si']);
assert.deepEqual(composeSignPhrase('!?', clips), {items: [], missing: []});

const alternatives = {'una dos': {}, una: {}, 'dos tres': {}};
assert.deepEqual(labels(composeSignPhrase('Una dos tres', alternatives)), ['una', 'dos tres']);
assert.deepEqual(composeSignPhrase('Una. Dos tres', {'una dos tres': {}}).missing,
  ['una', 'dos', 'tres']);

for (const [label, clip] of Object.entries(clips)) {
  assert(clip.frames.length > 0, label);
  for (const frame of clip.frames) {
    assert.equal(frame.length, 2, label);
    assert(frame.some(Boolean), label);
    for (const hand of frame.filter(Boolean)) {
      assert.equal(hand.length, 21, label);
      assert(hand.every(point => point.length === 2 && point.every(Number.isFinite)), label);
    }
  }
  if (clip.body) assert.equal(clip.body.length, clip.frames.length, label);
}
console.log('OK: composición, palabras sin seña, límites entre oraciones y catálogo.');
