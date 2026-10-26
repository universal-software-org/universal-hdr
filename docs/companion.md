# Companion app

> **Not ready yet.** The companion app is not released. Until it is, only the sideload build (`npm run package:sideload`) declares the
> optional `nativeMessaging` permission and shows the Companion app controls; the store and Firefox builds do neither.

The optional companion app talks to the extension over native messaging and tells it what a browser cannot: whether the PC is plugged in, and each monitor's real peak brightness and SDR white level. It works with Chromium browsers (Chrome, Brave, Edge). It is never required: without it the Power setting uses the browser's own battery information and Peak brightness uses the sliders.

## Protocol

The extension asks for the optional `nativeMessaging` permission from the popup's Connect button and opens the host `com.universalhdr.companion`. Messages are JSON, each preceded by its length as a 4-byte little-endian integer. The host sends one on connect and whenever something changes:

```json
{
  "v": 1,
  "ac": true,
  "displays": [
    { "id": "1", "name": "LG ULTRAGEAR", "primary": true, "hdr": true, "peakNits": 1000, "sdrWhiteNits": 203 }
  ]
}
```

- `ac`: true when plugged in. A PC that reports no battery (a desktop), or where Windows cannot tell, is reported as plugged in.
- `displays`: one entry per monitor. `peakNits` is the panel's fixed peak luminance (from its EDID when it has one, since Windows' live value moves with a laptop's brightness) and `sdrWhiteNits` the OS's SDR white level. `hdr` is whether the OS is currently showing HDR on it.
- Messages with another `v` are ignored. A host that disconnects before sending anything shows as "not installed" in the popup, and the extension retries with a growing delay (1 s up to 5 minutes; the delay starts over only after the link has stayed up for 30 s).

## Extension IDs

The app only answers extension IDs it was registered for. The sideload build (`npm run package:sideload`, which carries a fixed key) has a fixed ID, and that is the one allowed by default; for now it is also the only build that can connect. Once other builds declare the permission again, a plain `npm run build` loaded unpacked gets an ID derived from its folder, and a store build gets the store's ID: allow those with `uhdr-native --register <extension-id>` or the extra-ID field next to the Register button in the app. When the app refuses a connection, the popup's Companion app line shows the extension's own ID and this command.

## Display peak: Auto

With **Display peak preset** set to Auto, the matched monitor's `peakNits` and `sdrWhiteNits` replace the Peak and SDR white sliders (kept inside their ranges).

- A `sdrWhiteNits` at Windows' minimum of 80 is not trusted, because some laptops never move it off 80: the ITU reference white for the peak (about 155 nits at 702) is used instead.
- The monitor is matched by name, then by being primary, then by being the only one. Two identically named monitors are told apart by the primary flag; of two identical non-primary ones the first is used.
- If the app has never connected or the monitor is not in HDR mode, the slider values are used.

## What the Status panel shows

The Status panel's Power lines show the power state the page actually uses and which detector decided it (your setting, the companion app, the browser), because the popup's own Battery API can differ from the page's (it is missing on `http://` pages). With nothing detected it says so and that the state is treated as on battery.

## What is stored

The displays from the app's last report, with every field above (the monitor's Windows device ID and name, `primary`, `hdr`, peak and SDR white), are kept in `chrome.storage.local` under `uhdr-companion-displays`, so Auto starts from them and a page or popup does not first show the stored values; a live report replaces them. Power is never remembered. Disconnect deletes the displays.
