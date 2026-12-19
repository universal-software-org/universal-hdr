# Chrome Web Store listing (copy/paste)

**Name:** Universal HDR + VSR
**Category:** Photos & Video (alt: Productivity)
**Summary (<=132 chars):** SDR-to-HDR inverse tone mapping and AI/FSR super resolution for any HTML5 video, powered by WebGPU.

## Description

Universal HDR + VSR makes ordinary SDR video look brighter and more vivid on HDR displays, and sharper when it is scaled up.

- SDR-to-HDR inverse tone mapping with presets, plus an option that eases highlights on flat white or cream pages and slides
- Super resolution: FSR1-style upscaling, or an on-device neural upscaler with an Auto quality mode that adapts to the upscale factor and to battery power
- Works on any HTML5 video, in any frame, on any site
- Everything runs locally on your GPU. No accounts, no tracking, no network requests.

Requirements: a browser with WebGPU and an HDR-enabled display. Tested on Windows and macOS; Linux and ChromeOS are unverified. On an SDR display the effect is limited.

Screenshots use frames from Big Buck Bunny and Sintel, (c) Blender Foundation, CC-BY 3.0 (https://creativecommons.org/licenses/by/3.0/).

## Single purpose

Enhance HTML5 video playback with SDR-to-HDR tone mapping and super resolution.

## Permission justifications

- **Host permission `<all_urls>` / content script (all frames):** Videos can be on any site and inside embedded frames; the content script finds `<video>` elements and renders the enhanced output over them. Video frames are processed on the GPU only; nothing from the page is stored or sent anywhere.
- **storage:** Saves the user's settings locally.
- **scripting:** After install or update, re-injects the content script into tabs that are already open, so they work without a reload. The popup reads the page's processing status (is a video processed, GPU errors) via `chrome.scripting.executeScript`.
- **system.display (optional):** Reads monitor properties to pick an HDR profile. Requested only when the user enables it.
- **nativeMessaging (optional):** Requested only when the user presses Connect in the popup, to talk to the optional companion app installed on the same computer. The app reports whether the PC is plugged in and each monitor's peak brightness and SDR white level. Nothing is sent to the app or over the network.
- **Remote code:** No. All code, shaders and model weights are bundled.

## Data usage disclosures

Collects no user data of any category. Certify: not sold, not used for unrelated purposes, not used for creditworthiness.
Privacy policy URL: https://github.com/universal-software-org/universal-hdr/blob/main/PRIVACY.md

## Assets

In `store/screenshots/`: `1-hero.png`, `2-hdr.png`, `3-super-resolution.png`, `4-settings.png`, `5-privacy.png` (1280x800) and
`promo-small-440x280.png` (the small promo tile).
