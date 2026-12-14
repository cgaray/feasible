// Index explicit declarations once per IIS. Generated names and implicit bounds
// have no source line. If several lines match, leave the member as plain text.
function iisLines(text, format) {
  const lines = new Map();
  let section = '';
  let offset = 0;
  function record(kind, name, range) {
    const key = kind + ':' + name;
    lines.set(key, lines.has(key) ? null : range);
  }
  for (const [i, raw] of text.split('\n').entries()) {
    const start = offset;
    offset += raw.length + 1;
    const range = { start, end: offset - 1, line: i + 1 };
    if (format !== 'lp') {
      if (!raw.trim() || raw.startsWith('*')) continue;
      const [code, name, variable] = raw.trim().split(/\s+/);
      if (/^(ROWS|COLUMNS|RHS|RANGES|BOUNDS|ENDATA)$/i.test(code) && !/^\s/.test(raw)) {
        section = code.toUpperCase();
      } else if (section === 'ROWS' && /^[LEG]$/i.test(code)) {
        record('constraint', name, range);
      } else if (section === 'BOUNDS' && variable) {
        if (/^(LO|LI|FX|BV|SC|SI)$/i.test(code)) record('lower_bound', variable, range);
        if (/^(UP|UI|FX|BV|SC|SI)$/i.test(code)) record('upper_bound', variable, range);
      }
      continue;
    }
    const line = raw.split('\\', 1)[0].trim();
    if (/^(subject\s+to|such\s+that|s\.?t\.?)$/i.test(line)) section = 'ROWS';
    else if (/^bounds?$/i.test(line)) section = 'BOUNDS';
    else if (/^(bin(ary|aries)?|gen(eral)?s?|integers?|semi\S*|sos|end)$/i.test(line)) section = '';
    else if (section === 'ROWS') {
      const label = line.match(/^([^\s:]+)\s*:/);
      if (label) record('constraint', label[1], range);
    } else if (section === 'BOUNDS') {
      const parts = line.split(/\s*(<=|>=|=)\s*/);
      for (let j = 1; j < parts.length; j += 2) {
        const op = parts[j];
        const left = parts[j - 1], right = parts[j + 1];
        if (op !== '>=') {
          record('upper_bound', left, range);
          record('lower_bound', right, range);
        }
        if (op !== '<=') {
          record('lower_bound', left, range);
          record('upper_bound', right, range);
        }
      }
    }
  }
  return lines;
}
