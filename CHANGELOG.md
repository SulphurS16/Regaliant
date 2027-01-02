# Changelog

## 0.3.4

- Smoke and dust are soft again and no longer show through walls with an upscaler or a low Render
  Scale (issues #100 and #103).
- The thin lines all over the sky on AMD cards should be gone. Not yet seen on such a card.
- GTX 10 and other older NVIDIA cards should no longer stop after some minutes (issues #94, #98,
  #101 and #103). Not yet seen on such a card.
- RX 9070 cards may still crash (issue #88). This version makes their shaders another way, which
  couldn't be tested on such a card.
- Intel Arc B390 graphics should show a picture (issue #104). Not yet seen on such a card.
- The launcher can unpack a .zar archive back into a folder (issue #96).
- Mono can be switched on and off without distorting the sound (issue #95).
- Cards with 8 GB keep more memory free when a place is too large for them.
- DLSS is tried again at the next start when it failed before (issue #90).
- Frame Generation offers 3x and 4x only on RTX 50 cards. Other cards could crash with them.
- NVIDIA Reflex and AMD Anti-Lag are about as quick as On. With a frame limit they were as slow as
  Off.
- Moving actions to other controller buttons leaves the buttons in the menus as they were.
- Subtitles stand at the lower edge of 16:10 screens.
- The game goes on without XeSS when its file doesn't answer (issue #98).
- The game's Brightness page says that HDR has to be on in Windows too (issue #97).
- AMD and Intel cards need their shaders prepared once more after this update.

## 0.3.3

- Save Folder can be any folder on any drive. Your saves go along when you pick one, and none is
  deleted.
- The launcher has a button to the Reshelve Launcher, one launcher for all my ports.
- DLSS and XeSS no longer look blurry beside the game's own picture. Frames In Between are clearer
  with them too.
- DLSS no longer gives way to FSR when NVIDIA's driver says no once (issue #90).
- RX 9070 cards may still crash in 1-1 (issue #88). The cause isn't found yet, but this version
  tries something new that couldn't be tested on such a card.
- No strip flashes along the bottom of 16:10 screens any more when the picture turns black (issue
  #88).
- Shadows from lamps are smooth with Shadow Quality on Max too (issue #91).
- Lights should no longer flicker with Detail Distance above 100 % (issue #91).
- With Shadow Distance above 100 % small things keep their shadows farther away (issue #91).
- Texture Quality on Original (PS5) only uses what your graphics card has. It asked for 8 GB on
  every card.
- DLC is found in the game's own folder too (issue #92).
- Update installs with one click. The launcher sometimes asked you to close a game that wasn't
  running.
- The very first start works without the launcher too while RivaTuner or MSI Afterburner is
  running. The game closed by itself there.
- When the game ends without a word, the launcher writes into the log what Windows knows about it.

## 0.3.2

- The game no longer stops with "The graphics driver stopped responding" on RX 5000 and 6000 cards
  (issue #89). AMD's driver left a piece of some shaders behind that read memory at random. Not yet
  seen on such a card.
- The logo, the title and the opening film are whole again on RX 5000 and 6000 cards. In 0.3.1 their
  right side was full of green and purple blocks. Not yet seen on such a card either.
- Circles no longer glow in the water, and squares no longer flicker over the messages on the
  ground. An RX 6750 XT showed them, because effects were drawn by the numbers of an earlier moment.
- The launcher no longer says that a file of the Tower of Latria is missing. Many copies never had
  it, and the game plays the same without it.
- The crashes in 1-1 on an RTX 5060 Ti with 8 GB (issue #85) and on RX 9070 cards (issue #88) should
  be gone. Everything found that could cause them is changed, but it couldn't be tried on such a
  card. If it happens again, the log now says more.
- The launcher asks you to prepare the shaders once after this update. Nearly all of them stay good,
  so it only takes a moment. RX 5000 and 6000 cards need all of them once more.

## 0.3.1

- The game starts from a .zar archive again. In 0.3.0 the window stayed black at every start (issue
  #83).
- The picture has its blue back on RX 5000 and 6000 cards. It was yellow, green or purple there,
  because AMD's driver leaves out a part of the picture's last step (issues #79 and #80). Not yet
  seen on such a card.
- DLSS has the room in memory again that it lacked in 0.3.0 on some PCs with an RTX 50 card (issue
  #84). Not yet seen on such a PC.
- FSR and XeSS stay when DLSS can't start. DLSS stays in the list too, the game and the launcher say
  that it couldn't start, and choosing it again tries it again.
- DLSS's file has a second way to download when the first one fails.
- The launcher checks whether all of the game's files are there. It says how many are missing before
  you prepare the shaders or press Play, and when the folder's path is too long for them. Before, the
  game started all the same and crashed later.
- A frame rate limit counts the added frames on every screen now. In 0.3.0 a limit of 60 could show
  up to 120 with Frames In Between or Frame Generation.
- A limit of 60 gives 60 in the game's Visual Mode Cinematic too. It was 30 there.
- A loading screen shows no more frames than your limit, and loading stays as quick.
- When another program such as RivaTuner limits the frames, the game keeps to that limit and stays
  smooth. Before, it stuttered. Not yet tested with RivaTuner itself.
- Frame Generation always comes on when you turn it on. Before, it sometimes stayed off until you
  chose it again.
- Closing the game while it starts no longer counts as a crash, and neither does stopping the
  preparation of the shaders.
- Shaders you prepared for 0.3.0 stay good. RX 5000 and 6000 cards need them prepared once more.

## 0.3.0

- The port is native now. A renderer of its own draws the whole game, made for PC graphics cards,
  and takes over from everything that still followed the PS5's.
- **Prepare Shaders** in the launcher makes the whole game ready for your graphics card, every
  effect in it, and says about how long that takes on your PC. A fast PC needs less than ten
  minutes, where it took about 20.
- A first play no longer stutters while shaders are made, on the first visit to a place either.
- Frames In Between draws real pictures between the game's own for smoother motion. It starts on
  Automatic, which shows the most it can while the game still makes about 60 of its own. DLSS and
  FSR Frame Generation work beside it.
- New frame rate limits of 90, 120, 144, 165 and 240, the display's own rate and a number of your
  own.
- V-Sync is a setting now, with On, Fast and Off. It is off at first.
- A frame rate limit is the number of frames you see, those in between included. Unlimited holds
  nothing back.
- The Performance Overlay shows one FPS number with all frames in it.
- With V-Sync off a frame that is a little late shows as soon as it is done. Before, it waited for
  the screen's next refresh.
- What you do shows on the screen sooner. Low Latency is on from the start and works with every
  graphics card. NVIDIA Reflex and AMD Anti-Lag 2 are choices where the card has them.
- At the same frame rate the game takes about 40 percent less of the processor, less than half as
  much of the PC's memory and less of the graphics card's.
- Cards with 4 and 6 GB of memory hold only what is in use.
- On Intel processors the game's own code no longer slows down the rest. Not yet tested on one.
- Areas load about a third faster.
- Shadow Quality, Shadow Distance, Detail Distance and Geometry Detail go beyond the PS5, or below
  it for more frames.
- Field of View, Camera Distance and Depth of Field are new settings.
- Upscaling and Upscaling Quality are settings of their own now, from Native AA to Ultra
  Performance. Your settings are taken over.
- DLSS stands in the list on every RTX card and offers to download NVIDIA's file when it is
  missing, in the launcher and in the game. Later versions find that file again.
- A new launcher. It has every setting of the game's PC tab and all keys and buttons, and mouse,
  keyboard or controller each do for all of it.
- The launcher's first page offers all of the game's languages for its texts, subtitles and voices,
  whatever region your copy is from (issue #82).
- The game's PC tab has a page for each kind of setting, in the same order as the launcher, with
  short names and a line of help for each. What does nothing right now is grey and says why.
- HUD Size and Menu Size are settings of their own now.
- The launcher and the port's own pages and messages in the game are in all the game's languages.
- The first start picks the settings that suit your graphics card and screen.
- A new version unpacked beside a portable one takes over its settings, saves and shaders.
- The picture is sharper on screens below 4K, and so are menus and text.
- The menus fit on 16:10 screens. Before, they were cut off at the sides.
- With Motion Blur on, a fast mouse no longer smears the whole picture. Off is off everywhere now.
- The backs of cloth, hair, leaves and branches get their own light. Before, some were black or
  too dark.
- Cloth moves as on the PS5 at every frame rate. Before, it was stiff and trembled at high ones.
- Films play at their own speed at every frame rate (issue #76). Before, the opening, the films on
  loading screens and the credits ran too fast above 60 frames a second and too slow below.
- Your blows and those of enemies reach as far and hit as hard as on the PS5 at every frame rate.
- Enemies hear just as far at every frame rate.
- What falls, rolls or slides comes to rest after as long as on the PS5.
- Going up stairs is smooth at high frame rates. Before, everybody was drawn jumping from step to
  step.
- Whoever gets stuck in a wall no longer shoots up along it at high frame rates.
- Letting go of the stick just before the button still gives a roll at high frame rates. Before,
  it often became a step back.
- Healing knights and soldiers, Ed's Grindstone, drying clothes, sliding down steep ground, the
  ballista, clouds of poison and acid, grass, water and tracks go by the PS5's time at every frame
  rate.
- The camera turns after you as fast as on the PS5 when you run sideways, and no longer comes too
  close in narrow places when the frame rate jumps.
- Holding a direction in a menu moves as fast as on the PS5.
- In the game's menus what is under the mouse is chosen at once, and a click works right away, in
  the character creation too. Before, both came late and some clicks did nothing.
- A slider in the menus follows the mouse while you hold the button, and an arrow goes on while you
  hold it. A click on another page's name goes straight there.
- The view follows the mouse sooner, with Frames In Between and Frame Generation too, and when you
  aim with a bow.
- The mouse has a sensitivity for up and down of its own, and left and right can be inverted too.
  In the mirrored world it turns the right way.
- The mouse and the keys work again right after you come back from another window, and a
  controller moves nothing while another window is in front.
- On French and other keyboards the default keys stay in their places. More keys can be bound,
  those of the number block too.
- A key the port has no name for no longer resets all key bindings at the next start.
- The game can be muted or paused while another window is in front.
- The sound no longer crackles where many sounds play at once on processors with few threads. The
  port has it ready with much less work.
- When the graphics driver stops answering the game says so and ends. Before, it stood still for
  good.
- On NVIDIA cards before the RTX 20 series the game should start and look right now (issue #66).
  Not yet tested on such a card.
- DLSS no longer turns itself off on some laptops (issue #73). Not yet tested on such a laptop.
- The game starts even when another program has taken some of its memory addresses (issue #15).
- Every region's release of the game works, with its newest update, whether the update is in the
  game's folder or in a folder of its own. Releases from Japan and Asia are not yet tested.
- Two rare crashes around loading an area are fixed.
- Settings, controls and saves are safe when another program holds their file for a moment.
- Backups to Keep sets how many backups of your saves stay.

## 0.2.3

- A stutter that came back about every second is fixed. It came on PCs with less than about 4 GB
  of memory free, even with 32 GB installed, and on 8 GB cards. In several logs from players it
  was most of the stutter, and it held the frame rate down too.
- Random crashes during play are fixed. When the graphics driver took over some of the game's
  memory, a few bytes the game had just written could be lost.
- One cause of the distance or the whole screen turning black, white, green or blue (the fog fault)
  is fixed. It can still happen. Restarting the game clears it, and the search goes on.
- On AMD RX 5000 and 6000 cards the crash or white screen at the start is fixed. It was tested
  with AMD's own driver, but not on a real card yet (issue #53).
- On AMD and Intel cards many shaders ran in a way they were not made for. This likely caused the
  black parts in the sky and the very low frame rates some saw (issues #65 and #68). Not yet
  tested on a real card. The shader preparation runs once more there after this update.
- Choosing an option in Graphics & Display no longer changes a controller button (issue #71).
- Up to 9 percent more frames in the busiest places.
- The performance overlay shows the right 1% and 0.1% lows with DLSS Frame Generation on RTX 50
  cards. Before, it showed about half.

## 0.2.2

- On AMD RX 6000 cards the game no longer shows a white screen and closes. AMD's newer drivers
  crashed on how the game's lighting shaders were built, and they are now built in a way the
  driver accepts (issue #53).
- After a graphics driver update the shader preparation now also rebuilds the shaders your own
  play had made. Before, the game rebuilt those while you played, with freezes of a few seconds.
- On PCs with 16 GB of memory the game no longer squeezes its own memory when other programs
  need some. This caused heavy stutters on some PCs.
- The freeze of about two seconds at the studio logo on a first start is gone.
- Effects the game resets by filling their memory are now always reset. Before, some resets were
  skipped, which may have left old images behind.
- A frozen picture now leaves a report in the log, so its cause can be found.
- A new game starts in Windows' language, subtitles included, as a PS5 starts in its own. The
  subtitles keep their own setting in Settings > Language > Subtitles Language (issue #68).
- On RTX 20 and 30 cards a flickering tower edge, stepped edges and shimmer on walls are fixed
  (issue #67). Not yet tested on such a card.
- Reflex no longer clashes with the game showing its frames, which the graphics driver could
  take badly.
- Shaders that read past their data now read zeros on every graphics card, as on the PS5. Other
  drivers than NVIDIA's RTX 40 could read wrong values or crash there. The launcher's shader
  preparation runs once more after this update.

## 0.2.1

- The 60 FPS limit holds on fast fixed-refresh screens such as 320 Hz (issue #60).
- The game no longer ends at its start when the graphics card refuses DLSS Frame Generation's
  setup. It plays on without DLSS and frame generation instead (issue #63).
- Frame generation works again when the game starts with it on. Before, it showed no generated
  frames until it was turned off and on.
- On GTX 10 series cards the game may no longer stop at its start with the graphics card not
  responding. It now builds its shaders the older way there. Not yet tested on such a card.
- On AMD RX 6000 cards the game no longer closes in the first minute. AMD's driver fails on a
  few shaders there, and the game now plays on without them (issue #53).
- DLSS Model in Graphics & Display picks NVIDIA's model letter for DLSS. Default keeps NVIDIA's
  choice for each mode.
- On 8 GB cards and on PCs short of memory the game swaps textures in and out less, so long
  sessions stay smoother.
- DLSS gets cleaner motion data. This may help the white character some saw in character
  creation (issue #61).
- A possible cause of the distance turning black or white (the fog fault) is fixed. If it still
  happens, please report it with your log.

## 0.2.0

- The native renderer, made for PC graphics cards, now draws the game. The old renderer
  translated the PS5's graphics commands one by one. The native renderer takes what the game
  already knows about each frame and makes its shaders ahead from the game's own files.
- The shader preparation reads the game's shader files instead of playing through the game. It
  takes about 20 minutes once on a fast PC, longer on others, and runs again after a graphics
  driver update.
- DLSS, FSR and XeSS were rebuilt for the native renderer and checked frame by frame in every
  mode at 1440p, Ultra Performance included.
- Frame generation: DLSS Frame Generation on RTX 40 and RTX 50 cards, with 3x and 4x on RTX 50
  (not tested yet), and FSR Frame Generation on other cards. The launcher downloads NVIDIA's
  frame generation files with the DLSS file.
- The performance overlay shows the frames frame generation adds beside the game's own.
- Texture Detail in Graphics & Display. Automatic keeps full textures and picks smaller ones on
  6 GB cards.
- Fog, smoke and particles no longer flicker with an upscaler (issue #54).
- Bright lights such as embers and sunlit windows no longer flash into large coloured glows for
  a few frames.
- When the game closes because files are missing from the game folder, it names them (issues
  #56 and #57).
- When Windows runs out of memory, the game says so instead of closing without a message
  (issue #5).
- When Windows does not let the launcher change its folder, it says so before downloading an
  update or the DLSS file. Before, the update failed with error 5 after the whole download.

## 0.1.10

- The US release (PPSA01342, version 1.07) is supported.
- DLSS is offered again where it was missing, and no longer ends the game at start on some PCs.
- GTX 10-series cards start again (issue #34).
- Fewer shader stutters and less memory: prepared shaders load faster, each level's are made
  while it loads, and unused ones are freed when memory runs low (issue #38).
- A shorter shader preparation, after driver updates too.
- The Shaders page can move prepared shaders and logs to another drive (issues #19 and #41).
- HUD Area keeps the HUD in a 16:9 or 21:9 area on wide screens (issue #33).
- Language Region offers the game's other language lists, with Thai, Korean and Chinese
  (issue #29).
- 6 GB cards no longer lose the graphics device, and large textures are drawn at half resolution
  there instead of turning black (issue #27).
- The game recovers on its own when the graphics driver stops showing frames (issue #1).
- Fewer sound dropouts in busy moments (issue #5).
- A rare one-frame black flash over the top half of the picture is fixed.

## 0.1.9

- The launcher checks for a new version of Regaliant at every start. When one is out, Update
  downloads it, checks that it is a genuine Regaliant release and restarts the launcher. Nothing
  changes until you press it, and your saves, settings and prepared shaders are kept. Until a game
  session of the new version ends normally, Roll back puts the earlier version back. A check box
  on the Game page turns the check off. This version still has to be installed by hand once.
- The README's first line names the version it came with. Before, it always said 0.1.2.
- DLSS, FSR and XeSS really upscale now. The PC tab's new Upscaling row sets how far below your
  screen's resolution the game renders (Quality, Balanced, Performance, Ultra Performance), and
  the upscaler fills in to your screen's resolution. Native AA keeps the full resolution. Before,
  they only smoothed edges at the game's own render size, so they gave no frames. Motion Blur Fix
  moved to the Graphics & Display list to make room.
- Fixed the frame rate falling after several changes of Render Scale, Upscaling or the
  upscaler, until a restart (issue #26). FSR and XeSS kept their working memory for every size
  they had run at, and for an upscaler no longer chosen. It is now freed.
- Probably fixed starts with DLSS that ended at once on some PCs, seen with an RTX 5080 beside
  an integrated graphics chip. Code in NVIDIA's files stops when it sees a debugger, and
  Regaliant runs the game under a helper that Windows counts as one. The game's files no longer
  see it. If the game still ends at an error, its log now says where.
- Graphics & Display has a Performance Overlay. In the bottom-right corner it shows the frame
  rate and its 1% and 0.1% lows, the CPU use of the game's busiest thread, the GPU's use, clock
  and video memory, and memory. Frame Rate shows the first line only.
- Uninstall no longer removes the launcher's own file through a hidden command. Antivirus
  programs flag that method as malware, and Kaspersky reported 0.1.8's launcher (issue #11). After
  an uninstall the launcher now shows its folder for you to delete.
- The launcher's Display page can download NVIDIA's DLSS file. It fetches it from NVIDIA's own
  DLSS SDK on GitHub after you accept NVIDIA's license, and checks it is NVIDIA's file as
  released. Copying your own file still works.
- Saves made in another program can be brought over now. The launcher's Saves page has Import
  saves: choose the folder that holds them, such as that program's own folder or a decrypted PS5
  save. Saves copied into the save folder by hand are found at the next start too. Before, only
  the PS5 Saves folder was read, and saves copied in by hand were not seen. The saves an import
  replaces are kept as backups.

## 0.1.8

- Fixed the washed-out, too bright picture with ghosting and black blotches at Render Scale
  100% on a 4K screen (issue #6). Above 2048 lines two of the game's render targets share one
  compression block, and Regaliant sometimes cleared only one of them. A clear now reaches both,
  so the full 2160 lines render right.
- Fixed white specks like stars in the sky on RTX 50-series cards. Regaliant handled one of the
  game's shader rules for invalid numbers differently from the console, and those cards keep
  such numbers where others drop them. After the update the launcher prepares the shaders once
  more.
- Fixed the character preview in character creation and the equipment menu showing in a corner
  of the screen, at the screen's edge or dark when Render Scale is set to a percentage or the
  screen is wider than 16:9 (issue #1). The menus took their render size from the game's own mode
  table instead of the size Regaliant renders at.
- Changing Render Scale or Visual Mode, resizing the window or switching between the window and
  fullscreen no longer keeps the old size's render images in video memory until the game restarts (issue #1).
  Each change kept another set, up to about 1 GB at 4K, and the game then had to load its
  textures again and again, which made it stutter.
- Fixed the game closing at every start with some DLSS files (`nvngx_dlss.dll`). The check
  before DLSS loads now also asks DLSS whether it supports your card, the step that crashed,
  and a start that ends before DLSS has drawn its first frame is counted. A DLSS file that
  crashes is left out, and the game starts with its own TAA.
- Fixed "status 10" at every start on PCs where Windows itself puts a few thread stacks into
  the memory range the game needs (issue #15). The game now leaves those few megabytes out and
  starts.
- Fixed the Tool Belt not opening (the touch pad, or View on an Xbox controller), from any
  controller, keyboard or mouse. The game asks which half of the touch pad was pressed, and no
  finger was reported. The left half opens the Tool Belt by default, the new binding "Touch Pad
  Right" presses the right half, and a PlayStation controller's own touch pad presses the half
  you touch.
- On PCs with integrated graphics beside the graphics card, other programs' video memory was
  counted on both, which could make the game drop textures early. Only the card the game uses
  counts now.
- Quit Game where a PC game has one. The title menu has EXIT GAME after Settings and Gallery, in
  the game's own words and look in every language. In game, the PC page of SETTINGS ends with Save and Quit
  to Desktop, a copy of the game's own Save and Exit Game button: the game saves and leaves for
  the title as its own button does, then Regaliant closes. Quitting, and closing the window,
  wait for a save the game is still writing.
- The launcher has an Uninstall button (issue #19). It removes Regaliant's program files,
  prepared shaders, logs and settings, never your game files or add-ons, and asks before
  deleting your saves.

## 0.1.7

- Fixed the crash with Aspect Ratio 21:9 or 32:9 and Visual Mode Cinematic, also at every
  start after it (issue #20). At shapes wider than 16:9 the game now renders at most 1512
  lines, which its render targets have room for.
- Fixed DLSS, FSR and XeSS not working after a restart of the game. The Anti-Aliasing setting
  still showed the upscaler, but the game used its own TAA. Now the chosen upscaler takes over
  as soon as it is ready.
- Fixed a crash inside the graphics driver a few seconds after DLSS started, seen here with the
  newest DLSS file (310.9.16). When the game combined two batches of graphics work, it gave the
  upscaler the wrong command buffer. DLSS, FSR and XeSS now draw into the right one. This likely
  also fixes the game closing without a message with FSR on (issue #5).
- The shader preparation now always uses the game's own TAA, even with an upscaler saved. Its
  hidden sessions show nothing, so a saved DLSS choice cannot get in its way.
- A crash inside the graphics driver now leaves a line in the log that names where it happened.
- Ctrl+F10 in the game's window writes what the game is waiting for into the log. If the game
  hangs but keeps drawing, such as a loading screen that never ends (issue #14), press it,
  wait a few seconds before closing the game, then attach the log.
- Motion Blur Fix's choices are now named by what they give: No Blur (the default), Reduced
  Blur and Game's Blur. They were On, Reduced Blur and Off, and "Off" read as no blur while it
  turned on the game's full motion blur, which smears every camera move (issue #6). Your saved
  choice stays as it was.
- When another program holds part of the memory the game needs ("status 10") with memory that
  names no owner, the message and `early-failure.txt` now also list the modules other programs
  put into the game at that moment, to help find the program (issue #15).

## 0.1.6

- Fixed the shader preparation and the game ending when the graphics driver stops on a debug
  break while it compiles a shader (seen with NVIDIA's driver 621.40 as "crashed (status
  0x80000003)", and likely the silent ends of issue #5). The game runs under its own helper,
  which counts as a debugger, so the driver broke where it would otherwise go on. It now goes
  on. Should the driver still fail there, the shader is left out, the step runs again, and the
  log names the shader.
- On PCs where Vulkan lists the graphics card twice, for example through Windows' OpenCL,
  OpenGL and Vulkan Compatibility Pack, the game now takes the card's own driver. Before, it
  could take the other entry and stop with "vkCreateDevice: Extension specified does not
  exist". The log lists every device with its driver and what it lacks.
- When another program holds part of the memory the game needs ("status 10"), the game tries
  again for a moment. If it still cannot start, a file in the logs folder names what holds the
  memory (the launcher's Open logs shows it).

## 0.1.5

- Fixed the game not starting at all for players who put their own DLSS file
  ('nvngx_dlss.dll') in the 'upscalers' folder and whose DLSS version could not be loaded: every
  start, and the shader preparation, ended with an error at once. DLSS is now first tried in a
  separate short check; if that check fails, the game starts without DLSS and its log says why.
  It tries again when the DLSS files or Regaliant change. On PCs without an NVIDIA driver DLSS is
  not loaded at all.
- When a graphics driver crashes while it compiles one of the game's shaders, the game now
  remembers which compiles were running even when the crash leaves no error report, and the
  next start leaves them out of the background compiles (a compile that crashes again is left
  out everywhere). Before, such a crash could repeat at every start, as seen with NVIDIA's
  driver 621.40. The log now names the shaders on that list.
- Fixed video memory filling up and the game slowing down the longer it ran with DLSS, XeSS or
  FSR chosen. In menus that show your character (the equipment menu), the game runs its
  anti-aliasing on the small preview too, and the upscaler followed it: it switched size every
  frame or two and kept a new 30 MB image each time, never freed. A 16 GB card filled within
  minutes. The upscaler now stays on the game's view and frees images it no longer needs.
- Fixed HUD trails, menus that stayed on screen after closing, and likely some black screens
  (seen with HDR on at 2160p). After the game rebuilt its images, for example on a display mode
  change, it could use one block of the graphics card's compression data for two images. The
  port then cleared the wrong image each frame: the HUD layer kept its old picture, and the
  scene's lighting was cleared before the HUD was drawn over it.
- Load Game now shows your characters to choose from, as the PS5 does. Before, it loaded the
  first one without asking. Choose with up and down or the mouse wheel. Load with Cross, A,
  Enter or a left click. Go back with Circle, B, Esc or a right click.
- Add-ons: the game also looks for your add-on packages in an 'Add-ons' folder in
  '%LOCALAPPDATA%\Regaliant' and next to 'regaliant.exe', besides the one in
  '%APPDATA%\Regaliant' (AppData\Roaming), and finds them by the content ID inside them,
  whatever their names. Its log now says what it found where. Their items go to Stockpile
  Thomas's storage in the Nexus when a character loads (the pre-order's weapon under the
  weapons tab). The game gives the Digital Deluxe items only to characters created while the
  add-ons are in place.
- A controller the port does not see now leaves a line in the log after a minute: which
  controllers Windows lists and which programs that hide or translate controllers are running.

## 0.1.4

- Fixed the mostly black picture in play on RTX 50-series graphics cards (black shapes and streaks
  across the view from the first tunnel on). The game gives the unused slots of some draws
  "not a number" positions so that the graphics card drops them, and the port moves them out of
  view; the driver for these cards was allowed to skip that check and drew them across the
  screen. The game's shaders now tell the driver to keep it, on RTX 50-series cards and on AMD and
  Intel ones. Confirmed on an RTX 5090. On these cards the launcher prepares the shaders again
  once; RTX 40-series and older cards keep their prepared shaders.

## 0.1.3

- Game folders whose executable and libraries are decrypted but still in their SELF containers
  (as some dumps keep them) now work as they are, and so do .zar archives made from them.
  Before, the launcher called them encrypted and they had to be converted to ELF files first. A
  container the port cannot read, for example one cut short by a copy, now says why instead of
  being called encrypted.
- Fixed a timing fault on the graphics card in the texture streaming's statistics: resetting them
  could overtake reading them, and the game then kept textures at low detail. Vulkan's
  synchronization checks found it. It was not seen to cause problems on the tested cards.
- Your own pre-order and Digital Deluxe add-on packages count: put them in a folder named
  'Add-ons' in '%APPDATA%\Regaliant', and the game finds them as owned when it starts. Before,
  it was told that no add-ons were installed.
- Import PS5 Saves also takes save folders named 'sdimg_SAVEDATA...', as PS5 save tools name
  them. Before, such a save was not found. The PS5's own backups beside them are left out.
- Fixed a rare hang after slow first shader compiles: a part of the graphics work that fell
  behind could wait forever for a frame that had already passed, and the game stopped.

## 0.1.2

- On RTX 50-series graphics cards (and AMD and Intel ones) the game's shaders now tell the driver
  to keep each group of shader threads together after they take different paths. The game's
  translated shaders rely on it, and RTX 40-series cards do it on their own. On an RTX 5090, an
  RTX 5080 and an RTX 5060 Ti the tunnel at the game's start showed black shapes, stretched
  geometry or an almost black picture, in 0.1.1 too. This is the likely cause, not yet confirmed
  on such a card. On these cards the launcher prepares the shaders again once.
- **Open logs** in the launcher now selects the newest session's folder, the one to send with a
  bug report. The launcher's own quick checks keep their logs in a `checks` folder.
- When Windows reports more video memory in use by other programs than the graphics card has (a
  12 GB card reported 38 GB), the game no longer shrinks its texture memory to half the card
  because of it. That caused stutter, and restarts of the shader preparation, on such PCs. The
  log also names the programs that hold the most video memory.

## 0.1.1

- The game can be one .zar archive instead of its folder, read in place: about two thirds of the
  folder's size (54 GB instead of 82 GB for the tested copy). On the launcher's Game page,
  "Compress to .zar..." makes one from the game folder and then offers to play from it, and
  ".zar file..." chooses an existing one. The game folder is left as it is. On the tested PC the
  game started about 2 s sooner from the archive and loaded levels from the drive as fast or
  faster; reloading a level still in memory took about 0.3 s longer. Frame rate and stutter were
  the same.
- PlayStation controllers work directly, without Steam Input: DualSense, DualSense Edge and
  DUALSHOCK 4, over USB or Bluetooth, also when connected while the game runs. While you use one,
  the game shows its own PlayStation buttons. Vibration and the light bar work on them.
- All connected controllers play together as one pad. Before, only the first Xbox controller was
  read.
- The picture fills the window and the screen in every display mode when Windows display scaling is
  above 100%. Before, it could cover only the top-left part, as on a 4K screen at 175% or a 1440p
  screen at 200%.
- On RTX 50-series graphics cards (and AMD and Intel ones) every compute shader now runs in its
  portable form. The faster forms some shaders used were only checked on RTX 40-series cards, and
  on an RTX 5090 and an RTX 5080 the tunnel at the game's start was drawn black. This is the likely
  cause, not yet confirmed on such a card.

## 0.1.0

The first version of Regaliant. It runs the PS5 game Demon's Souls (PPSA01341, version 01.007.000) from the
player's own game files on Windows.

- The game's own program runs on the PC's processor. Its system calls, audio, saves, controllers
  and video output are reimplemented for Windows. Its graphics commands and shaders run on Vulkan.
- A launcher checks the game files and their version, sets the display (window mode, monitor,
  resolution, refresh rate, render scale, frame rate limit), prepares the shaders ahead (the game
  plays a new game and then its levels, enemies, bosses and cutscenes by itself in the background,
  hidden and silent: about an hour once on a fast PC, longer on others), lists save backups and restores them, and starts the game. It also offers a safe mode, a settings reset and
  a button that opens the Discord invite.
- PC settings inside the game's own menus (SETTINGS > PC): window mode with monitor, resolution and
  refresh rate, HDR, aspect ratios up to 32:9, render scale, sharpening, quality presets,
  geometry detail, shadow distance, texture filtering, anti-aliasing with DLSS, FSR or XeSS, bloom, vignette, a
  frame rate limit of 30, 60 or uncapped, menu and HUD size, HUD margin, button prompts, key and
  controller bindings, mouse sensitivity and inversion, a motion blur fix that keeps plants sharp
  while the camera moves, sound output and device, the save folder and the import of a decrypted
  PS5 save.
- Keyboard and mouse with raw mouse look, key prompts in the game's style, a mouse pointer that
  points and clicks in the menus (it selects what it points at at once and hides in cutscenes), a text box in the game's window for the character's name
  (with a keyboard of its own for controllers), and Xbox prompts for Xbox controllers.
- 5.1 and 7.1 sound, headphone and Windows Sonic or Dolby Atmos output of the game's 3D sound.
  The controller speaker's sounds can play through the PC's speakers (Pad Speaker).
- The game keeps its normal speed at any frame rate, and its frames are paced evenly at any
  refresh rate, with G-SYNC and FreeSync in borderless and exclusive fullscreen.
- Shaders the launcher did not prepare compile in the background where that is safe: an object
  can be missing for a moment instead of the game pausing.
- The shader preparation looks after itself: a step that stops responding or crashes runs once
  more, and when preparing cannot finish on a PC (no usable graphics card, a full drive, steps
  that keep failing) the launcher says why and Play starts the game. An interrupted preparation
  goes on where it stopped, and after a graphics driver or port update only the compile is done
  again. Some graphics drivers stop taking prepared shaders after Windows events. The launcher
  notices this when it starts and compiles them again. On battery, Play starts the game without
  preparing, and a preparation stops when the battery runs low.
- Trophies as achievements with a pop-up and a list.
- Saves are backed up before each session changes them.

Fixed and added while 0.1.0 was prepared, before it was published:

- A shorter freeze when the world first appears after loading a save: large textures the game
  creates while arriving are prepared on the graphics card again.
- 3D textures are prepared on the graphics card, which takes work off the processor while playing.
- Fewer crashes while shaders are prepared: a shader whose preparation crashed the graphics
  driver is not prepared ahead again.
- No more flicker right after loading: the world no longer vanishes in every other frame for
  a moment.
- Smoother frame rates where many shadows are drawn: clearing shadows no longer stalls the
  graphics card.
- No more flicker while turning the camera at the start of the first level.
- The shader preparation finishes on more PCs. Pressing Prepare or Play while the launcher
  checks the game now waits for the check. An old preparation is never taken as done.
- When the graphics driver crashes on a shader, the preparation leaves that shader out and goes
  on. Play does the same.
- When the graphics card runs out of memory, the game no longer slows to a crawl or stops
  responding.
- When graphics memory runs short, textures now go to system memory instead of being left out,
  so the picture stays whole. The frame rate can drop in busy places.
- Graphics cards with 4 to 6 GB of video memory: the game runs there and draws the whole
  picture, slowly. On cards with 4 or 5 GB, large images stay in system memory from the start.
- Fixed a crash when graphics memory ran out while the game made room for its work.
- The launcher says what to expect on a card with little video memory.
- A long preparation that runs short of graphics memory goes on in a fresh session.
- PCs with 16 GB of memory: in a simulation of one, the game no longer freezes at level loads.
  When the graphics card's share of memory runs short, the game frees memory it has not used
  lately.
- A preparation step that finished its work is no longer run again when it is slow to close.
- Prepare now on prepared shaders gives shaders that once crashed the graphics driver another
  chance.
