import { describe, expect, it } from 'vitest';
import { errMessage } from '../src/shared/errors';

describe('errMessage', () => {
  it('prefers the message, else stringifies the value', () => {
    expect(errMessage(new Error('boom'))).toBe('boom');
    expect(errMessage({ message: 'x' })).toBe('x');
    expect(errMessage('plain')).toBe('plain');
    expect(errMessage(null)).toBe('null');
    expect(errMessage({ message: '' })).toBe('[object Object]');
  });
});
