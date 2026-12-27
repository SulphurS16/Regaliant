# How it works

[Back to the main page](../README.md)

Regaliant is not rebuilt from the game's source code, and it is no emulator. A PS5 has the same kind of processor as a PC, so the game's own code runs on yours as it is.

- **The game's code.** The port loads the game's program from your files and runs it directly. The few instructions some PCs don't have are replaced as it loads.
- **The console's libraries.** Memory, threads, files, saves, sound, movies, screen and controllers are the port's own versions of them, written for the PC.
- **The renderer.** It is made for PC graphics cards and draws with Vulkan. The game says what is to be drawn, and the port keeps textures, shapes and passes in the form a PC card is fastest with. The game's shaders come from your own files and are translated on your PC, which is what the first start prepares.
- **The frame rate.** The game was made for 60 frames a second at most. Wherever something went by the frame instead of the time, the port puts it right, so that it runs at its own speed at every rate.
- **Frames in between.** While the game works on its next frame, the port draws the last one again for the moments in between, with the camera and everything that moves where they are by then. These are real frames, not guessed ones.

Changes to the game's code are made in memory as it loads, and only in the exact program the port knows. Your files are never changed. Nothing from the game is in this repository.
