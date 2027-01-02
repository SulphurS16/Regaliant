# Install, update and uninstall

[Back to the main page](../README.md)

## What you need

- Windows 10 or 11, 64-bit.
- A graphics card with Vulkan 1.3 and a current driver. See [System requirements](requirements.md).
- Your own copy of Demon's Souls for PS5 with update 1.007, with its files decrypted. That means `eboot.bin` and the two libraries `libc.prx` and `libSceNpCppWebApi.prx` in `sce_module`.
- About 3 GB of free disk space for prepared shaders, saves and backups.

Every release of the game works in the same way.

| Release | Number |
| --- | --- |
| Europe | PPSA01341 |
| America | PPSA01342 |
| Japan | PPSA01339 |
| Asia | PPSA01340 |

The update can be merged into the game's folder or lie beside it in a folder of its own, such as `PPSA01341-patch`.

**Keep the game in a short folder**, for example `C:\Games\Demons Souls`. On Windows a file's whole path can have 259 characters. In a folder with a long name thousands of the game's files don't get there when you copy or unpack it, mostly without a word. The launcher tells you when files are missing. Moving the folder doesn't bring them back, so copy the game again then.

## Install

The easiest way is the [Reshelve Launcher](https://github.com/SulphurS16/Reshelve-Launcher), one launcher for all my ports. It installs this one and keeps it up to date. By hand it goes like this.

1. Download `Regaliant-<version>.zip` from the [latest release](https://github.com/SulphurS16/Regaliant/releases/latest).
2. Unzip it into a folder of its own, for example `C:\Games\Regaliant`.
3. Start `regaliant-launcher.exe`. If Windows says "Windows protected your PC", click **More info**, then **Run anyway**. The programs are not signed.
4. Choose your game folder. The launcher checks it and says how many files are missing.
5. Click **Prepare Shaders** and wait until they are ready. The launcher says about how long that takes on your PC. It is needed once, and again after a new graphics driver. Without it the game may stutter.
6. Click **Play**.

## Update

The launcher offers a new version when there is one. **Undo Update** brings the last one back until you have played the new one. You can also unzip the new version over the old one or into a new folder. Settings and saves stay.

## Uninstall

Click **Uninstall** in the launcher. It asks what to keep. Your game is never touched.

## Where things are

Settings, saves and their backups are in `%APPDATA%\Regaliant`. Prepared shaders and logs are in `%LOCALAPPDATA%\Regaliant`.

To keep everything in one place, put an empty file named `portable.txt` beside `regaliant.exe`. All of it then goes into the folder `user` there.

## A .zar archive of the game

The launcher can pack the game folder into one .zar archive, which the game reads in place. With the tested copy it takes 54 GB instead of 82.

1. On the **Game** page click **Compress...** and choose where to put the archive. That drive needs about two thirds of the folder's size free.
2. When it is done, the launcher offers to play from it. Prepared shaders, settings and saves stay.
3. Delete the game folder yourself once the game runs from the archive. Keep it if you want to switch back.

While the game runs from an archive, **Unpack...** in the same place makes a folder of it again. That drive needs room for the whole game.

Areas load about as fast from the archive as from the folder, and the frame rate is the same.
