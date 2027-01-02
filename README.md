<p align="center"><img src="assets/regaliant-logo.png" alt="Regaliant" width="560"></p>

<p align="center">
  <a href="https://discord.gg/rSr5JhxxtZ"><img src="https://img.shields.io/badge/Discord-Join%20the%20server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join the Discord" height="48"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/SulphurS16/Regaliant/releases/latest"><img src="https://img.shields.io/badge/Download-Latest%20release-2EA043?style=for-the-badge&logo=github&logoColor=white" alt="Download the latest release" height="48"></a>
  &nbsp;&nbsp;
  <a href="https://www.patreon.com/SulphurS16"><img src="https://img.shields.io/badge/Support-Patreon-FF424D?style=for-the-badge&logo=patreon&logoColor=white" alt="Support me on Patreon" height="48"></a>
</p>

<p align="center"><b><a href="https://discord.gg/rSr5JhxxtZ">Join the Discord</a></b> for news, help and more ports. <b><a href="https://github.com/SulphurS16/Regaliant/releases/latest">Download the latest release</a></b> to play. Get the <b><a href="https://github.com/SulphurS16/Reshelve-Launcher">Reshelve Launcher</a></b> to have all my ports in one launcher.</p>

Regaliant is an unofficial native PC port of Demon's Souls (PS5) for Windows. The game's own code runs directly on your processor, and a renderer made for PC graphics cards draws it with Vulkan. There is no emulator in it.

**You need your own copy of the game.** The port contains no game files, no game code and no keys, and it decrypts nothing. It takes every release of the game with update 1.007, with its files decrypted. See the [install guide](docs/install.md).

Not affiliated with, endorsed or sponsored by Sony Interactive Entertainment, Bluepoint Games, FromSoftware or any other rights holder. Demon's Souls is a trademark of Sony Interactive Entertainment.

## Features

- As many frames as your PC can make, or any limit you like. The game keeps its normal speed at every frame rate.
- Extra frames in between the game's own for smoother motion, on every graphics card.
- All PC settings in the game's own menus and in the launcher. Nearly all take effect at once.
- Windowed, borderless or exclusive fullscreen with a choice of monitor, resolution and refresh rate.
- 16:9, 16:10, 21:9 and 32:9 without stretching. You choose where the HUD sits, how large it is and how far it stays from the edges.
- NVIDIA DLSS, AMD FSR and Intel XeSS for upscaling or as anti-aliasing at full size.
- Frame generation by NVIDIA DLSS on RTX 40 and 50 cards, and by AMD FSR on others.
- Sharper shadows and textures, farther shadows and detail, finer stone, field of view and camera distance. Depth of field, bloom and vignette can be turned off.
- HDR through the game's own HDR mode.
- Keyboard and mouse with raw mouse look and a pointer in every menu. Every key can be changed, and the game shows your own keys.
- Xbox and PlayStation controllers by cable or Bluetooth, with vibration and their own button prompts.
- Low latency of the port's own, NVIDIA Reflex and AMD Anti-Lag 2.
- 5.1 and 7.1 sound, and the game's 3D sound on headphones.
- Trophies as achievements with a pop-up and a list.
- Automatic backups of your saves in a folder of your choice, and import of decrypted PS5 saves.
- All of the game's languages for texts, subtitles and voices, whatever region your copy is from. The port's own menus and launcher speak 22.
- The game can also be one .zar archive that takes a third less room. The launcher makes one from your game folder, and a folder from the archive again.
- A launcher that checks your game, prepares it for your graphics card and updates the port when you choose.

## Performance

On the test PC (Ryzen 9 5900X, RTX 4090) at 2560x1440 without upscaling the game runs at about 120 frames a second on average over 20 places from the whole game. That is with Frames In Between on Automatic.

Before you play, the launcher prepares the game's shaders on your PC, once, and again after a new graphics driver. This takes less than ten minutes on a fast PC and longer on others, and the launcher says about how long on yours. You can play without it, but the game may stutter then.

## Known issues

- This version was tested by scripts on one PC with an NVIDIA card. AMD and Intel graphics cards, Intel processors, HDR screens and real controllers have not been tested with it.
- RX 9070 cards can still crash.
- Intel's built-in graphics from before Arc can't run the port yet.
- Only the European release of the game was tested. The American, Japanese and Asian ones should work.
- Online features are not available. The game plays offline.

See [all known issues](docs/known-issues.md). Found a bug? Here is [how to report it](docs/report-a-bug.md).

## Roadmap

Goals, roughly in order. They are aims, not promises or dates.

- Fix what players find first, above all on graphics cards nobody has tested yet.
- Higher frame rates in the busiest places, and a steady 60 on smaller PCs.
- A shorter first start.
- Ray-traced shadows and ambient occlusion.
- The haptics and adaptive triggers of the DualSense.
- A native Linux version that also runs on the Steam Deck.
- A native macOS version for Apple silicon.
- Mod support that never changes your game files.
- Online play with messages, bloodstains, co-op and invasions. This is the biggest goal and the furthest off.

## More

- [Install, update and uninstall](docs/install.md)
- [Controls](docs/controls.md)
- [Settings and saves](docs/settings.md)
- [System requirements](docs/requirements.md)
- [Known issues](docs/known-issues.md)
- [How it works](docs/how-it-works.md)
- [Building from source](docs/building.md)

Regaliant is free software under the GNU General Public License version 3 or later, with an additional permission for DLSS and XeSS. That covers its own code, not the game. See [License](docs/license.md).

Please don't share game files, keys, decrypted files or download links in this project's issues or on the Discord.
