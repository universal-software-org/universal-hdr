// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Classic MV3 service worker (background.scripts on Firefox). The code lives in src/background/.
import { defineBackground } from 'wxt/utils/define-background';
import { startBackground } from '../background/index';

export default defineBackground(() => startBackground());
