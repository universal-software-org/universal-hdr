// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
import { render } from 'preact';
import { App } from '../../popup/app';
import '../../popup/ui.css';

// Firefox for Android does not always report a coarse pointer: ui.css gives this class the touch sizes too.
if (/Android/i.test(navigator.userAgent)) document.documentElement.classList.add('android');

render(<App />, document.getElementById('app')!);
