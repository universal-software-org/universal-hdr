// Just enough of a WGSL reader for the layout tests: the bound globals, which of them each entry point uses (through the functions it
// calls), and what it returns. It relies on the shaders' style (no block comments, one declaration per `;`).

export interface Binding {
  binding: number;
  name: string;
  /** `uniform`, `storage, read`, ... for buffers; '' for textures and samplers. */
  space: string;
  type: string;
}

export function parseWgsl(source: string) {
  const code = source.replace(/\/\/.*$/gm, '');

  const bindings: Binding[] = [
    ...code.matchAll(/@group\(0\)\s*@binding\((\d+)\)\s*var(?:<([^>]+)>)?\s+(\w+)\s*:\s*([^;]+);/g),
  ].map((m) => ({ binding: Number(m[1]), space: m[2] ?? '', name: m[3]!, type: m[4]!.trim() }));

  const functions = new Map<string, { head: string; body: string }>();
  for (const m of code.matchAll(/\bfn\s+(\w+)/g)) {
    const open = code.indexOf('{', m.index);
    let depth = 0;
    let end = open;
    do {
      if (code[end] === '{') depth++;
      else if (code[end] === '}') depth--;
      end++;
    } while (depth > 0 && end < code.length);
    functions.set(m[1]!, { head: code.slice(m.index, open), body: code.slice(open, end) });
  }

  /** The bound globals `entry` reaches. */
  const uses = (entry: string): Binding[] => {
    const seen = new Set<string>();
    const words = new Set<string>();
    const visit = (name: string): void => {
      const fn = functions.get(name);
      if (!fn || seen.has(name)) return;
      seen.add(name);
      for (const [word] of fn.body.matchAll(/\b[A-Za-z_]\w*\b/g)) {
        words.add(word);
        visit(word);
      }
    };
    if (!functions.has(entry)) throw new Error(`no function ${entry}`);
    visit(entry);
    return bindings.filter((b) => words.has(b.name));
  };

  const structBody = (name: string): string => {
    const m = new RegExp(`\\bstruct\\s+${name}\\s*\\{([^}]*)\\}`).exec(code);
    if (!m) throw new Error(`no struct ${name}`);
    return m[1]!;
  };

  /** How many color attachments `entry` writes. */
  const outputs = (entry: string): number => {
    const result = functions.get(entry)!.head.split('->')[1]?.trim() ?? '';
    if (result.startsWith('@location')) return 1;
    return result ? [...structBody(result).matchAll(/@location/g)].length : 0;
  };

  /** Whether the texture `name` is ever sampled with filtering (it then needs sampleType 'float'). */
  const sampled = (name: string): boolean => new RegExp(`textureSample\\w*\\(\\s*${name}\\b`).test(code);

  return { code, bindings, uses, outputs, structBody, sampled };
}
