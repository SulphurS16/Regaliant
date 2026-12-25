Regaliant {VERSION} - an unofficial PC port of Demon's Souls for Windows (64-bit)
=============================================================================

Regaliant is an unofficial PC port of Demon's Souls for PS5. It runs the game's own program
from your copy of the game and draws it with a renderer made for PC graphics cards. Nothing
of the game is included.

Not affiliated with, endorsed or sponsored by Sony Interactive Entertainment, Bluepoint Games,
FromSoftware or any other rights holder.

This is an early version. Read "Known issues" below before you play.

Join the Discord at https://discord.gg/rSr5JhxxtZ for news, help and more ports.
Report bugs at https://github.com/SulphurS16/Regaliant/issues


What you need
-------------
- Your own copy of Demon's Souls for PS5, PPSA01341 or the US release PPSA01342, at version
  01.007.000. It can be a folder or one .zar archive of that folder.
- Its eboot.bin, libc.prx and libSceNpCppWebApi.prx decrypted. Regaliant decrypts nothing.
- Windows 10 or 11, 64-bit.
- A graphics card and driver with Vulkan 1.3.
- An Intel processor from 2013 on or an AMD Ryzen.
- About 3 GB of disk space besides the game.


Getting started
---------------
1. Unpack this zip into a folder, for example C:\Games\Regaliant.
2. Start regaliant-launcher.exe. If Windows says "Windows protected your PC", click
   "More info", then "Run anyway". The programs are not code-signed.
3. Choose the game folder on the Game page. The launcher checks it and says what is missing.
4. Click Play. The first start makes the game's shaders for your PC. This takes a few minutes
   and happens again after a graphics driver update. Make Now on the Game page can do it before
   you play.


Controls
--------
Xbox and PlayStation controllers work over USB and Bluetooth without other programs. Connect
them at any time. If you use Steam Input or DS4Windows, turn it off for this game, or buttons
can press twice.

Keyboard and mouse

  W A S D              move
  Mouse                camera
  Left Alt             walk
  Space                dash while held, roll, back in menus
  Left button          attack
  Shift + left button  strong attack
  Right button         guard
  Left Ctrl            parry
  F                    two-hand
  R                    use item
  E, Enter             interact, confirm
  Q, middle button     lock on
  G                    tool belt
  Escape               menu
  Arrow keys, wheel    switch spells, items and weapons
  I J K L              camera
  F1                   free the mouse
  Alt + Enter          fullscreen or window

Every key and button can be changed in the game under Settings, PC, Key Bindings.

The game asks for your character's name in a text box. Type it and press Enter. With a
controller the box shows a keyboard.


Settings
--------
The game's own Settings screen has a PC tab. Each setting has a short help text, and most take
effect at once. The launcher has the same settings, and both speak the game's languages.

DLSS needs one more file from NVIDIA. The Image page of the launcher can download it once you
accept NVIDIA's license. FSR and XeSS come with Regaliant.


The launcher
------------
- Game chooses the game folder or archive, makes the shaders ahead and can pack the folder into
  one .zar archive, about two thirds of its size. It also has a safe mode for the next start and
  makes shortcuts.
- Display, Graphics, Image, Effects, Controls and General have every setting of the game's PC tab.
- Keys and Buttons changes keys, mouse buttons and controller buttons.
- Saves backs up, restores and imports saves, and chooses their folder.
- Update appears when a new version is out. Undo Update brings the last one back.
- Reset Settings brings back the defaults. Open Logs shows the logs of the last session.
- Mouse, keyboard and controller each work for all of it.


Settings, saves and logs
------------------------
- Settings, key bindings and saves are in %APPDATA%\Regaliant.
- Logs and shaders are in %LOCALAPPDATA%\Regaliant.
- With an empty file named portable.txt next to regaliant.exe everything stays in a "user"
  folder beside it. A new version unpacked beside a portable one takes its settings, saves and
  shaders over at its first start. The old one stays as it is.
- Logs leave out your user name, your computer's name and your profile folder.


When something goes wrong
-------------------------
The game tells you when it cannot go on, and names its log folder. Please report the problem on
the issues page and attach that folder. If the game does not start, try safe mode in the
launcher.


Known issues
------------
- Only a PC with a Ryzen 9 5900X, 32 GB of memory and an RTX 4090 has been tested. AMD and Intel
  graphics cards, PCs with 16 GB of memory and HDR screens have not.
- A full playthrough has not been made.
- Online features are not available. The game plays offline.
- Linux, Proton and the Steam Deck are not supported yet.


License
-------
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
