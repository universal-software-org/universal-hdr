/** True when the page's localStorage has `key` set: the opt-in switch for the diagnostic probes. */
export function localFlag(key: string): boolean {
  try {
    return localStorage.getItem(key) !== null;
  } catch {
    return false;
  }
}
