Regaliant {VERSION}
===============
An unofficial PC port of Demon's Souls (Bluepoint, PS5, 2020). It plays your own
copy of the game. Nothing of the game is included.

Join the Discord at https://discord.gg/rSr5JhxxtZ for news, help and more ports.
Report bugs at https://github.com/SulphurS16/Regaliant/issues


PLAY
1. Unzip everything into a folder of its own, not into Program Files.
2. Start regaliant-launcher.exe.
3. Choose your game folder.
4. Press Prepare Shaders and wait until they are ready.
5. Press Play.

Windows may warn about an unknown program. Choose "More info" and "Run anyway".
To check your download, compare its SHA-256 with the one on the release page.
    certutil -hashfile Regaliant-{VERSION}.zip SHA256

The launcher says about how long preparing the shaders takes on your PC. It is
needed once, and again after a new graphics driver. You can play without it, but
the game may stutter then.


THE GAME
Your own copy of any release of the game with its newest update, with its files
decrypted. It can be a folder or one .zar archive of that folder. The update can
be merged into the game's folder or lie beside it in a folder of its own, and
content you own is found in the same place. The launcher checks the files and
says how many are missing. The port decrypts nothing.
Keep the game in a short folder, such as C:\Games\Demons Souls. On Windows a
file's whole path can have 259 characters. In a folder with a long name
thousands of the game's files don't get there when you copy it.
Only the European release PPSA01341 could be tried so far.


YOUR PC
Windows 10 or 11, 64-bit
A processor with eight threads or more, Intel Core from 2013 on or AMD Ryzen
A graphics card with Vulkan 1.3 and 4 GB, with a current driver
16 GB of memory
About 3 GB of disk space besides the game


CONTROLS
Controllers work by cable or Bluetooth, plugged in at any time. Every key and
button can be changed. These are the keys at first.
  W A S D        move                     Space          dash, roll, back
  Mouse          camera                   Left Alt       walk
  Left button    attack                   Shift + left   strong attack
  Right button   guard                    Left Ctrl      parry
  Q, middle one  lock on                  F              two-hand
  E, Enter       interact, confirm        R              use item
  Arrows, wheel  switch spells and gear   G              tool belt
  I J K L        camera                   Esc            menu
  Alt+Enter      window or whole screen   F1             free the mouse


GOOD TO KNOW
- All settings are in the launcher and in the game, on the PC tab of its
  settings. Most of them take effect at once.
- The launcher's first page offers all of the game's languages for its texts,
  subtitles and voices.
- DLSS needs a file from NVIDIA. The port offers to download it when you choose
  DLSS.
- FSR and XeSS need Microsoft's Visual C++ Runtime, which most PCs have. Without
  it the port doesn't offer them.
- If buttons press twice, turn off Steam Input or DS4Windows for this game.
- Settings and saves with their backups are in %APPDATA%\Regaliant, what the port
  prepares and its logs in %LOCALAPPDATA%\Regaliant. With a file named
  portable.txt beside regaliant.exe all of it is in the folder user there.
- The launcher fetches new versions itself. To update by hand, unzip the new
  version over the old one.
- Uninstall in the launcher takes the port off your PC. Your game stays.
- The game plays offline. Linux, Proton and the Steam Deck aren't supported yet.


TESTED
One PC with a Ryzen 9 5900X, 32 GB of memory, an NVIDIA RTX 4090 and Windows 11.
On another with an RTX 3070 Ti, eight threads and Windows 10 an earlier build of
this version was played for two hours.
AMD and Intel graphics cards and PCs with 16 GB of memory have not been tested.


LICENSE
The port is not affiliated with Sony Interactive Entertainment, Bluepoint Games,
FromSoftware or any other rights holder.

Copyright (C) 2026 SulphurS16 and the Regaliant contributors.

The port is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License as published by the Free Software Foundation, either version 3 of
the License, or (at your option) any later version. It is distributed in the hope that it will
be useful, but WITHOUT ANY WARRANTY, without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License, whose full text follows
at the end of this file, for more details.

Additional permission under GNU GPL version 3 section 7: If you modify this program, or any
covered work, by linking or combining it with NVIDIA DLSS (the NGX runtime nvngx_dlss.dll and
the NVIDIA Streamline libraries) or Intel XeSS (libxess.dll), or modified versions of those
libraries, containing parts covered by the terms of their own licenses, the licensors of this
program grant you additional permission to convey the resulting work. The Corresponding Source
for a non-source form of such a combination need not include the source code of those
libraries.

The license covers the port's own code only, not the game. The notices of the third-party
components in the two programs follow below.
