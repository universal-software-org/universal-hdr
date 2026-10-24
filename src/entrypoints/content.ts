// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Every frame of every page, once it is idle. The code lives in src/content/.
import { defineContentScript } from 'wxt/utils/define-content-script';
import { startContent } from '../content/index';

export default defineContentScript({
  matches: ['<all_urls>'],
  runAt: 'document_idle',
  allFrames: true,
  main: () => startContent(),
});
