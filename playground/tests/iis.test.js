const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { test } = require('node:test');

const context = {};
vm.runInNewContext(fs.readFileSync(__dirname + '/../site/iis.js', 'utf8'), context);
const { iisLines } = context;

test('LP selections ignore comments and match complete names and bound directions', () => {
  const text = 'Minimize\n c: x\nSubject To\n \\ c: x <= 1\n c2: x <= 2\n c: x >= 3\nBounds\n 1 <= x <= 2\n y>=4\n 5 >= y\nEnd';
  const lines = iisLines(text, 'lp');
  const { start, end, line } = lines.get('constraint:c');
  assert.equal(text.slice(start, end), ' c: x >= 3');
  assert.equal(line, 6);
  assert.equal(lines.get('lower_bound:x').line, 8);
  assert.equal(lines.get('upper_bound:x').line, 8);
  assert.equal(lines.get('lower_bound:y').line, 9);
  assert.equal(lines.get('upper_bound:y').line, 10);
});

test('ambiguous rows and implicit bounds cannot navigate to a wrong line', () => {
  const lines = iisLines('Subject To\n a: x >= 1\n a: x <= 0\nEnd', 'lp');
  assert.equal(lines.get('constraint:a'), null);
  assert.equal(lines.get('lower_bound:x'), undefined);
});

test('MPS references point to declarations, not coefficients or RHS entries', () => {
  const text = 'NAME          M\nROWS\n L  cap\nCOLUMNS\n    x         cap       1\nRHS\n    rhs       cap       2\nBOUNDS\n LO bnd       x         3\n UP bnd       x         4\nENDATA';
  for (const format of ['mps', 'fixed_mps']) {
    const lines = iisLines(text, format);
    assert.equal(lines.get('constraint:cap').line, 3);
    assert.equal(lines.get('lower_bound:x').line, 9);
    assert.equal(lines.get('upper_bound:x').line, 10);
  }
});
