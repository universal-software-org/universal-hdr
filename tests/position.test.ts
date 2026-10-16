import { describe, expect, it } from 'vitest';
import { parseObjectPosition, parsePositionToken, positionOffset } from '../src/content/position';

const C = { pct: 0.5 };

describe('parsePositionToken', () => {
  it.each([
    ['left', { pct: 0 }],
    ['top', { pct: 0 }],
    ['right', { pct: 1 }],
    ['bottom', { pct: 1 }],
    ['center', C],
  ])('keyword %s', (tok, want) => expect(parsePositionToken(tok)).toEqual(want));

  it.each([
    ['0%', { pct: 0 }],
    ['50%', { pct: 0.5 }],
    ['100%', { pct: 1 }],
    ['25.5%', { pct: 0.255 }],
    ['-10%', { pct: -0.1 }],
    ['150%', { pct: 1.5 }],
  ])('percentage %s', (tok, want) => expect(parsePositionToken(tok)).toEqual(want));

  it.each([
    ['0px', { px: 0 }],
    ['10px', { px: 10 }],
    ['-12.5px', { px: -12.5 }],
  ])('pixel length %s', (tok, want) => expect(parsePositionToken(tok)).toEqual(want));

  it.each(['abc%', '%', 'NaNpx', 'px', '10em', '3rem', '1vw', 'calc(1px)', '', '  ', 'LEFT'])(
    'invalid/unsupported %j falls back to center',
    (tok) => expect(parsePositionToken(tok)).toEqual(C),
  );

  it.each([undefined, null, 5, {}, []])('non-string %j falls back to center', (tok) => {
    expect(parsePositionToken(tok)).toEqual(C);
  });
});

describe('parseObjectPosition', () => {
  it('computed default "50% 50%"', () => expect(parseObjectPosition('50% 50%')).toEqual([C, C]));
  it('two tokens', () => expect(parseObjectPosition('left bottom')).toEqual([{ pct: 0 }, { pct: 1 }]));
  it('mixed px and %', () => expect(parseObjectPosition('10px 25%')).toEqual([{ px: 10 }, { pct: 0.25 }]));
  it('single token is used for both axes', () => {
    expect(parseObjectPosition('right')).toEqual([{ pct: 1 }, { pct: 1 }]);
    expect(parseObjectPosition('20px')).toEqual([{ px: 20 }, { px: 20 }]);
  });
  it('trims and splits on any whitespace', () => {
    expect(parseObjectPosition('  10px \t 30%\n')).toEqual([{ px: 10 }, { pct: 0.3 }]);
  });
  it.each([undefined, null, ''])('empty %j -> center', (s) => expect(parseObjectPosition(s)).toEqual([C, C]));
  it('anything containing calc -> center', () => {
    expect(parseObjectPosition('calc(50% + 10px) 0%')).toEqual([C, C]);
    expect(parseObjectPosition('0% calc(1px)')).toEqual([C, C]);
  });
  it('extra tokens are ignored (only first two used)', () => {
    expect(parseObjectPosition('1px 2px 3px')).toEqual([{ px: 1 }, { px: 2 }]);
  });
  it('whitespace-only string yields center for the first token', () => {
    // "  ".trim().split(/\s+/) -> [''] ; both axes use token ''
    expect(parseObjectPosition('   ')).toEqual([C, C]);
  });
  it('unknown tokens -> center per axis', () => {
    expect(parseObjectPosition('foo 10px')).toEqual([C, { px: 10 }]);
  });
});

describe('positionOffset', () => {
  it('percentage scales the free space', () => {
    expect(positionOffset({ pct: 0 }, 100, 2)).toBe(0);
    expect(positionOffset({ pct: 0.5 }, 100, 2)).toBe(50);
    expect(positionOffset({ pct: 1 }, 100, 2)).toBe(100);
  });
  it('percentage with negative free space (cover overflow) is negative', () => {
    expect(positionOffset({ pct: 0.5 }, -200, 1)).toBe(-100);
    expect(positionOffset({ pct: 1 }, -200, 1)).toBe(-200);
  });
  it('px is scaled by the css->canvas pixel ratio and ignores free space', () => {
    expect(positionOffset({ px: 10 }, 999, 2)).toBe(20);
    expect(positionOffset({ px: -4 }, 0, 1.5)).toBe(-6);
    expect(positionOffset({ px: 0 }, 50, 3)).toBe(0);
  });
  it('zero free space', () => {
    expect(positionOffset({ pct: 0.7 }, 0, 1)).toBe(0);
  });
  it('end-to-end: "right bottom" on a 1000x500 canvas with a 800x300 video', () => {
    const [px, py] = parseObjectPosition('right bottom');
    expect(positionOffset(px, 1000 - 800, 1)).toBe(200);
    expect(positionOffset(py, 500 - 300, 1)).toBe(200);
  });
});
