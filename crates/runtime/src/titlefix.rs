//! Patches of the title's own code (PPSA01341 01.007.000): stand-ins for
//! behavior this port does not reproduce yet, fixes of title bugs the port's
//! runs reach, adaptations to a shared PC (`jobidle`) and PC controls
//! (`camhook`). Each fix checks the original bytes first (another
//! title version is left alone and the mismatch logged), every applied fix is
//! logged, and `DS_TITLEFIX=0` turns them all off (to investigate the
//! underlying problem). With the `own!` tables (whole functions replaced by
//! ours, `own`), `FIXES` is the port's table of changes to the game's code:
//! nothing else patches a function of the game by its address but the
//! diagnostics (text hooks, breakpoints).

use std::sync::atomic::{AtomicU64, Ordering};

enum Change {
    /// Instructions that run before the ones `at` bytes into `from` (in a
    /// trampoline, `patch::Patcher::insert`), built at load time (they may
    /// name the fix's run counter).
    Insert { at: usize, code: fn(counter: u64) -> Vec<u8> },
    /// A host function called with the registers before the instructions
    /// `at` bytes into `from` (`patch::Patcher::hook`).
    Hook { at: usize, handler: extern "sysv64" fn(*const u64, u32) },
}

struct Fix {
    name: &'static str,
    /// Module-relative address of the instructions the fix expects in the main executable.
    offset: usize,
    /// Their length and FNV-1a hash (the game's own bytes are not kept in the port's source).
    from: (usize, u64),
    change: Change,
    kind: &'static str,
    why: &'static str,
    /// Applied only when one of these environment variables (`|`-separated) is set
    /// (diagnosis); `!NAME`: only when NAME is not set.
    only_with: Option<&'static str>,
}

/// How many times each fix's inserted code ran (`status`; hooks keep their
/// own statistics).
static RUNS: [AtomicU64; FIXES.len()] = [const { AtomicU64::new(0) }; FIXES.len()];
/// Which fixes were applied.
static APPLIED: [std::sync::atomic::AtomicBool; FIXES.len()] = [const { std::sync::atomic::AtomicBool::new(false) }; FIXES.len()];

/// The stand-in used until 2026-10-11 (a byte patch) kept static meshes off
/// the GPU-driven batches (eboot+0xa21e77 `jne` -> `nop; jmp`), which drew
/// nothing here: the title's batch culling stores compare ballots, which the
/// shader translation now builds completely (STATUS: architecture).
const FIXES: &[Fix] = &[
    Fix {
        name: "motion blur while the mouse turns the view",
        offset: 0x9e7369,
        from: (7, 0x59cc_9741_a319_5bd4),
        change: Change::Insert { at: 0, code: crate::camhook::blur_code },
        kind: "PC settings (Motion Blur)",
        why: "a hand turns the view many times as fast as the stick can, and the whole picture was smeared as far as the blur goes",
        only_with: None,
    },
    // What the game takes for a frame of the console's where a number of its own doesn't stand alone (`bodies`, `rates`).
    Fix {
        name: "steps down at any frame rate",
        offset: 0x386b22,
        from: (9, 0x0e61_f2ec_daee_2502),
        change: Change::Insert { at: 0, code: crate::bodies::step_down_code },
        kind: "frame rate",
        why: "how fast a body may go down before it isn't eased over a step any more was told by the way of one frame",
        only_with: None,
    },
    Fix {
        name: "the spring on steps at any frame rate",
        offset: 0x386e23,
        from: (5, 0xd79c_831c_333a_a555),
        change: Change::Hook { at: 0, handler: crate::bodies::spring_hook },
        kind: "frame rate",
        why: "the easing of a body's height over steps grew stiffer by a share a frame",
        only_with: None,
    },
    Fix {
        name: "the last rises at any frame rate",
        offset: 0x386fe4,
        from: (6, 0x91bd_b98f_b31e_02a9),
        change: Change::Hook { at: 0, handler: crate::bodies::rises_hook },
        kind: "frame rate",
        why: "the easing of a body's height over steps looks at the last eight frames",
        only_with: None,
    },
    Fix {
        name: "slides at any frame rate",
        offset: 0xe6700,
        from: (16, 0x457a_67e1_ca90_a434),
        change: Change::Insert { at: 8, code: crate::bodies::slide_code },
        kind: "frame rate",
        why: "a body on steep ground got the same speed more in every frame, however short",
        only_with: None,
    },
    Fix {
        name: "a body stuck in a wall at any frame rate",
        offset: 0xe76bc,
        from: (8, 0x8b1cbc2130cf455d),
        change: Change::Hook { at: 0, handler: crate::bodies::lift_hook },
        kind: "frame rate",
        why: "a body that sticks in a wall rose by a step's height in every frame, however short, up to a roof",
        only_with: None,
    },
    Fix {
        name: "feet at any frame rate",
        offset: 0x1a48670,
        from: (6, 0x82d7_5a35_aabe_38aa),
        change: Change::Hook { at: 0, handler: crate::bodies::foot_hook },
        kind: "frame rate",
        why: "a foot went a fifth of the way to the ground, and to its slope, in every frame",
        only_with: None,
    },
    Fix {
        name: "wet clothes dry at any frame rate",
        offset: 0xeb0531,
        from: (8, 0x022f_aa78_5f5d_ff99),
        change: Change::Hook { at: 0, handler: crate::bodies::wet_count_hook },
        kind: "frame rate",
        why: "what is wet or dirty on a body dries by a step in every ninth frame",
        only_with: None,
    },
    Fix {
        name: "wet clothes dry at any frame rate (the step)",
        offset: 0xa4aa85,
        from: (10, 0x46ae_2568_2df8_27b1),
        change: Change::Hook { at: 0, handler: crate::bodies::wet_step_hook },
        kind: "frame rate",
        why: "that step goes by the length of one frame, and is rounded away in a short one",
        only_with: None,
    },
    Fix {
        name: "the ballista turns at any frame rate",
        offset: 0x2868ca,
        from: (7, 0xc4b8_fbc5_84fc_b0ef),
        change: Change::Insert { at: 0, code: crate::bodies::ballista_code },
        kind: "frame rate",
        why: "the ballista turned by so much in every frame",
        only_with: None,
    },
    Fix {
        name: "the ballista turns at any frame rate (up and down)",
        offset: 0x2868ef,
        from: (7, 0xc4b8_ebc5_84fc_95bf),
        change: Change::Insert { at: 0, code: crate::bodies::ballista_code },
        kind: "frame rate",
        why: "the ballista turned by so much in every frame",
        only_with: None,
    },
    Fix {
        name: "the ballista zooms at any frame rate",
        offset: 0x18286c,
        from: (8, 0x52c9_4e3c_e178_8ec2),
        change: Change::Insert { at: 0, code: crate::bodies::ballista_zoom_code },
        kind: "frame rate",
        why: "the ballista zoomed by so much in every frame",
        only_with: None,
    },
    Fix {
        name: "the camera after a talk at any frame rate",
        offset: 0x181326,
        from: (6, 0xcef8_2e29_4fa1_db35),
        change: Change::Hook { at: 0, handler: crate::camhook::talk_hook },
        kind: "frame rate",
        why: "the close camera of a talk looks back on the last eight frames",
        only_with: None,
    },
    Fix {
        name: "sharp turns at any frame rate",
        offset: 0x3b7da0,
        from: (9, 0x63af_4761_4846_7595),
        change: Change::Hook { at: 0, handler: crate::bodies::turn_hook },
        kind: "frame rate",
        why: "a sharp turn is told by how far the stick went round between two frames",
        only_with: None,
    },
    Fix {
        name: "the glide to a ladder at any frame rate",
        offset: 0x32742d,
        from: (8, 0x57f2_ff98_025f_5fee),
        change: Change::Hook { at: 0, handler: crate::bodies::glide_hook },
        kind: "frame rate",
        why: "a glide to a ladder took a share a frame of what was left",
        only_with: None,
    },
    Fix {
        name: "collision mesh unload keeps a slot index",
        // BPCollisionMeshManager's unload (eboot+0xd51f0) moves components whose
        // collision body it releases back to the pending list
        // (`mov rcx,[rcx+28h]; cmp r12,[rbx+270h]`, rcx = the component) but
        // leaves their slot index (+0x33C) set. CollisionMeshBodyDestroy
        // (eboot+0xd4780) trusts that index: once the slot belongs to another
        // component, destroying this one releases the other's body and leaves
        // this one in the pending list, freed, for the next level's
        // loading-completed job to read (eboot+0xd4e16: World 8's levels
        // toured with three locations each, then the Nexus or 1-1; FINDINGS.md
        // 2026-10-19 night). The inserted code clears the index there, as the
        // destroy's own slot path does (eboot+0xd48f4).
        offset: 0xd5372,
        from: (11, 0xa66232c848f2b6bb),
        change: Change::Insert { at: 4, code: cmesh_unload_code },
        kind: "title bug",
        why: "components the collision mesh unload returns to the pending list lose their slot index",
        only_with: None,
    },
    // BPE's wait for work (eboot+0x83b640), where its scan of this worker's
    // job counters found nothing: `pause; mov r15,[rbx+r14*8+0E10h]`.
    Fix {
        name: "idle job workers sleep (wait)",
        offset: 0x83b6fd,
        from: (10, 0x6404c4c949f860c6),
        change: Change::Hook { at: 0, handler: crate::jobidle::wait_hook },
        kind: "shared-PC adaptation, `tune job_idle`",
        why: "the title's 13 job workers poll for work on 13 logical CPUs at all times",
        only_with: None,
    },
    // BPE's take (eboot+0x83b880), at the end of its pass over one queue
    // (`add r15,9220h`; the last queue's end is a take that found nothing).
    Fix {
        name: "idle job workers sleep (take)",
        offset: 0x83bf17,
        from: (7, 0x71e3819aac9c152e),
        change: Change::Hook { at: 0, handler: crate::jobidle::take_hook },
        kind: "shared-PC adaptation, `tune job_idle`",
        why: "jobs whose conditions do not hold yet are taken and put back by every worker without pause",
        only_with: None,
    },
    // The worker loop (eboot+0x83b520) running a job it took: `mov rdi,rbx;
    // mov rsi,r15` before the call.
    Fix {
        name: "idle job workers sleep (run)",
        offset: 0x83b570,
        from: (6, 0xe2b7f7c3f95da47a),
        change: Change::Hook { at: 0, handler: crate::jobidle::run_hook },
        kind: "shared-PC adaptation, `tune job_idle`",
        why: "a worker that runs a job is busy again",
        only_with: None,
    },
    // The player's field of view and camera distance (`camhook::lens_hook`).
    Fix {
        name: "field of view, camera distance",
        offset: 0x18b739,
        from: (6, 0x6b325d5679ef4d6f),
        change: Change::Hook { at: 0, handler: crate::camhook::lens_hook },
        kind: "PC settings, Field of View and Camera Distance",
        why: "the game has one angle of view and one distance",
        only_with: None,
    },
    // Raw mouse look (`camhook`, FINDINGS.md 2026-10-21 evening): the camera
    // stick reader (eboot+0x18bd60) after it loaded the stick into rdx: `mov
    // edi,[rbx+74h]; mov rsi,[rbx]` (rbx the camera's work context).
    Fix {
        name: "raw mouse look (stick)",
        offset: 0x18bd99,
        from: (6, 0x6b3b326505e11815),
        change: Change::Hook { at: 0, handler: crate::camhook::stick_hook },
        kind: "PC controls, `mouse_look_raw`",
        why: "mouse look through the right stick inherits the stick's response curve and top speed",
        only_with: None,
    },
    // ... and the end of the stage that adds the stick to the camera's pitch
    // and yaw (eboot+0x18cf00), which all of its paths reach: `mov
    // rax,[r15]; cmp rax,[rbp-20h]` (its stack guard check; rbx the context).
    Fix {
        name: "raw mouse look (angles)",
        offset: 0x18d1c4,
        from: (7, 0xd82de55227e30b5e),
        change: Change::Hook { at: 0, handler: crate::camhook::apply_hook },
        kind: "PC controls, `mouse_look_raw`",
        why: "the mouse turns the camera by its counts, not through the stick",
        only_with: None,
    },
    // ... and the bow's precision aim (`camhook::aim_hook`): after its stick stage stored the
    // aim's pitch and yaw (eboot+0x17692e), `vmovss xmm1,[rbx+9Ch]` (rbx the aim controller).
    Fix {
        name: "raw mouse look (bow aim)",
        offset: 0x176936,
        from: (8, 0xd74d122ae79883ef),
        change: Change::Hook { at: 0, handler: crate::camhook::aim_hook },
        kind: "PC controls, `mouse_look_raw`",
        why: "the mouse aims the bow by its counts, not through the stick",
        only_with: None,
    },
    // Diagnosis (`DS_CAMDEBUG=1`): the camera rig update's entry
    // (eboot+0x181b00: `push rbp; mov rbp,rsp; push r15`), rdi the rig: the
    // rigs seen, for the `cam` control command.
    // The speed a body is given for the frame (`HavokChara::_UpdateMoveVelocity`, `vmovups [rbx+0AD0h],xmm1`; rbx the body, r14 the step).
    Fix {
        name: "a body's speeds (diagnosis)",
        offset: 0xe6ade,
        from: (8, 0xe36afbc63f64c62e),
        change: Change::Hook { at: 0, handler: crate::bodies::speed_hook },
        kind: "diagnosis",
        why: "the `where` command says what moves the player, frame by frame",
        only_with: Some("DS_BODYTRACE"),
    },
    Fix {
        name: "camera rigs (diagnosis)",
        offset: 0x181b00,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::camhook::rig_hook },
        kind: "diagnosis",
        why: "the `cam` command lists the camera rigs and their controllers",
        only_with: Some("DS_CAMDEBUG"),
    },
    Fix {
        name: "VG spawning held after scene resets (per frame)",
        offset: 0xa553c7,
        from: (13, 0x9cb16a09a6dccd4c),
        change: Change::Hook { at: 0, handler: crate::vgdiag::list_hook },
        kind: "title timing",
        why: "a held spawn enable goes back once the scene has kept its numbering for a few frames",
        only_with: None,
    },
    // ... the reset of the scene's model numbering a new generation makes
    // (`mov eax,[rbp-131Ch]; mov byte ptr [r14+1],0`) ...
    Fix {
        name: "VG spawning held after scene resets (reset)",
        offset: 0xa656dc,
        from: (11, 0xeb41e0551ea737db),
        change: Change::Hook { at: 0, handler: crate::vgdiag::reset_hook },
        kind: "title timing",
        why: "plants spawned with a scene numbering a reset replaces a frame later keep the old model numbers (weeds drawn as tall grass out of the tutorial tunnel's walls)",
        only_with: None,
    },
    // ... and the spawn enable CreateScene stores (`mov [r15+1],al; mov rsi,[r15+0B0h]`),
    // held off for the frames after a reset.
    Fix {
        name: "VG spawning held after scene resets (enable)",
        offset: 0xa66b93,
        from: (11, 0xda3d353d8164bd25),
        change: Change::Hook { at: 0, handler: crate::vgdiag::enable_hook },
        kind: "title timing",
        why: "spawning waits until the scene's model numbering has held for a few frames",
        only_with: None,
    },
    // Diagnosis: the VG spawn grid's new centre stored (`vmovss [rdi+20h],xmm2; vmovss
    // [rdi+24h],xmm1`), the rebuild of the frame's spawn data marked after it.
    Fix {
        name: "VG spawn grid's centre changes logged",
        offset: 0xa5c37d,
        from: (10, 0xc67eedbe37e67377),
        change: Change::Hook { at: 0, handler: crate::vgdiag::cell_hook },
        kind: "diagnosis",
        why: "the spawn grid's centre cell changes, with the camera's position (DS_VG_DIAG)",
        only_with: Some("DS_VG_DIAG"),
    },
    // The VirtualGeometryRendering constructor after its budget stores (`mov r13,[r12+28h]`,
    // after `mov dword [r12+18h],24000h` and a call that reads only its locals).
    Fix {
        name: "VG instance pool raised",
        offset: 0xa54223,
        from: (5, 0x0b5567a3b0018a0b),
        change: Change::Hook { at: 0, handler: crate::vgdiag::pool_hook },
        kind: "title budget",
        why: "the views' plant capacities overran the 147,456-instance pool near a level view (the tutorial courtyard's leaves vanished in view as the camera tilted)",
        only_with: None,
    },
    // The TAA's per-view jitter (`jitter`): its function's entry, `mov rax,[rdi+68h]; cmp
    // dword ptr [rax+0AACh],0` (the forced index's test).
    Fix {
        name: "TAA jitter noted",
        offset: 0x9ed8d0,
        from: (11, 0x93065f1746a483d6),
        change: Change::Hook { at: 0, handler: crate::jitter::hook },
        kind: "PC settings: DLSS, FSR, XeSS",
        why: "the upscalers need each frame's jitter, which the title keeps in its projection",
        only_with: None,
    },
    // The planes everything outside a view is left out by (0x99b170: the view's matrix in rsi, its projection in rdx), its entry: `push rbp;
    // mov rbp,rsp; push r15`.
    Fix {
        name: "view's edges widened for pictures between frames",
        offset: 0x99b170,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::render::between::widen },
        kind: "the new renderer's pictures between frames",
        why: "a picture between two frames looks past the edge of the first, where the title has left everything out",
        only_with: None,
    },
    // The render resolution (`dispmode`, `DS_DISPLAY_MODE`): the per-frame
    // display mode choice (eboot+0x9fe6a3..), `test ecx,ecx; cmovne esi,ecx`
    // before `test eax,eax; cmovne esi,eax` (eax the options' mode).
    Fix {
        name: "display mode held (render resolution)",
        offset: 0x9fe6a8,
        from: (5, 0x64be9b4d9841022e),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_display },
        kind: "PC settings: Render Scale, `DS_DISPLAY_MODE`",
        why: "the title's render resolution follows its options (2560x1440 at the gate) and no PC setting",
        only_with: None,
    },
    // ... the same choice kept as the effective mode (eboot+0xb26030, +0xD28),
    // the same instructions ...
    Fix {
        name: "display mode held (effective mode)",
        offset: 0xb2606e,
        from: (5, 0x64be9b4d9841022e),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_rax },
        kind: "PC settings, `DS_DISPLAY_MODE`",
        why: "the effective mode follows the options",
        only_with: None,
    },
    // ... and the UI's 4K output test (eboot+0xde88c0): `test r15d,r15d; mov
    // rcx,[rdx]` before `cmovne eax,r15d` (r15d the options' mode).
    Fix {
        name: "display mode held (UI scale)",
        offset: 0xde88c0,
        from: (6, 0x009edbe6ece0abb9),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_r15 },
        kind: "PC settings, `DS_DISPLAY_MODE`",
        why: "the UI's scale follows the options' mode (4K for modes 3-5)",
        only_with: None,
    },
    // ... and the frame's copy of the settings (eboot+0xa4f2dd: memcpy of
    // 0xD8A bytes to r14+0x390), after it: `mov edx,1`.
    Fix {
        name: "display mode held (frame settings)",
        offset: 0xa4f2e9,
        from: (5, 0x5019e61086cedfec),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_snapshot },
        kind: "PC settings, `DS_DISPLAY_MODE`",
        why: "the frame's copy of the settings keeps the options' mode",
        only_with: None,
    },
    // The render size within a mode (`dispmode`, `DS_RENDER_SIZE`; and the
    // output size, `DS_OUTPUT_SIZE`): set display mode (eboot+0x90a600)
    // after it built the sizes for the render resolution manager: `lea
    // rdi,[rbx+0A8h]` before its call.
    Fix {
        name: "render size",
        offset: 0x90a6fc,
        from: (7, 0x1ff36c6035ccf317),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_render_size },
        kind: "PC settings, `DS_RENDER_SIZE`",
        why: "the title renders at its mode's size (2560x1440 at the gate) and no PC setting",
        only_with: None,
    },
    // The output size (`dispmode`: the Aspect Ratio setting, `DS_OUTPUT_SIZE`;
    // the hooks do nothing at the title's own size): the video-out
    // constructor's size block before its use, `mov rsi,r15; mov rdi,[rax]` ...
    Fix {
        name: "output size (constructor)",
        offset: 0x90b278,
        from: (6, 0x2247b521bcdead6b),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_ctor_sizes },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the title outputs 3840x2160 whatever the display",
        only_with: None,
    },
    // ... its two display targets, after `mov edi,0F00h; mov esi,870h`:
    // `mov edx,1` ...
    Fix {
        name: "output size (display target 0)",
        offset: 0x90af7e,
        from: (5, 0x5019e61086cedfec),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_targets },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the display targets are made at 3840x2160",
        only_with: None,
    },
    Fix {
        name: "output size (display target 1)",
        offset: 0x90b06b,
        from: (5, 0x5019e61086cedfec),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_targets },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the display targets are made at 3840x2160",
        only_with: None,
    },
    // ... the current mode's size getter (eboot+0x90ab90) before it stores
    // the output size: `mov [rsi+0Ch],rdx; mov [rsi+14h],r9d` ...
    Fix {
        name: "output size (size getter)",
        offset: 0x90ac57,
        from: (8, 0xe366030876dbf04d),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_size_getter },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the mode's sizes come from per-mode tables (the UI's target among their users)",
        only_with: None,
    },
    // ... and the UI's canvas before its layout (eboot+0xde8680): `lea
    // rsi,[rbp-30h]; mov rdi,rbx`.
    Fix {
        name: "output size (UI canvas)",
        offset: 0xde85db,
        from: (7, 0xa7e4cfea432e97d5),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_ui_canvas },
        kind: "PC settings (Aspect Ratio), `DS_OUTPUT_SIZE`",
        why: "the UI is laid out on a 3840x2160 canvas in modes 3-5",
        only_with: None,
    },
    // ... and how many units high it is (ecx, 1080), as the title makes its interface (eboot+0xddeac0, called once): `push rbp; mov rbp,rsp; push r15`.
    Fix {
        name: "output size (UI units)",
        offset: 0xddeac0,
        from: (6, 0x82d7_5a35_aabe_38aa),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_canvas_height },
        kind: "PC settings (Aspect Ratio)",
        why: "the UI's pages are 1920 units wide and lose their sides on a screen less wide than 16:9",
        only_with: None,
    },
    // How large the sun's shadow maps are, on its way into a view's block (eboot+0x9e26d0): `vcvtsi2ss xmm0,xmm0,eax; vmovss [rbx+24Ch],xmm0`.
    Fix {
        name: "shadows' edges as wide as on the PS5",
        offset: 0x9e26ee,
        from: (12, 0x51c3_c0ce_2194_b961),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_shadow_edges },
        kind: "PC settings (Shadow Quality)",
        why: "the lamps' shadows take their soft edges by the size of the sun's maps",
        only_with: None,
    },
    // Which models throw shadows into the sun's maps, and how far away (eboot+0xab46f0's walk over them, `dispmode::SUN_REACH`): `vsqrtss xmm1,xmm3,xmm3; vmovd xmm3,edx`,
    Fix {
        name: "models' shadows as far as Shadow Distance says",
        offset: 0xab4a0f,
        from: (8, 0x0837_a091_a5ba_fd24),
        change: Change::Insert { at: 0, code: crate::dispmode::shadow_fade_code },
        kind: "PC settings (Shadow Distance)",
        why: "a thing's shadow went as soon as the thing was too small on the screen, whatever the distance",
        only_with: None,
    },
    // `vdivss xmm2,xmm0,[r12+10Ch]`,
    Fix {
        name: "models' shadows as far as Shadow Distance says (2)",
        offset: 0xab4a42,
        from: (10, 0x0a7f_b505_1ac9_9a5d),
        change: Change::Insert { at: 0, code: crate::dispmode::shadow_faded_code },
        kind: "PC settings (Shadow Distance)",
        why: "the same, into its four shadows",
        only_with: None,
    },
    // `vcmpltss xmm0,xmm0,xmm3`,
    Fix {
        name: "shadows far away for what has them on the PS5",
        offset: 0xab4ab9,
        from: (5, 0xd6ff_b097_618c_5b6c),
        change: Change::Insert { at: 0, code: crate::dispmode::last_map_code },
        kind: "PC settings (Shadow Distance)",
        why: "a thing's shadow goes by its size in the map, which is wider with a longer distance",
        only_with: None,
    },
    // and the standing world, whose program gets the maps' widths (eboot+0xa1f600): `vmovss [rbp-144h],xmm1`.
    Fix {
        name: "shadows far away for what has them on the PS5 (the standing world)",
        offset: 0xa1f6bd,
        from: (8, 0x3f16_fa95_0d93_1464),
        change: Change::Insert { at: 0, code: crate::dispmode::static_map_code },
        kind: "PC settings (Shadow Distance)",
        why: "the same for what the card goes through by itself",
        only_with: None,
    },
    // The height a view's lamps are picked by (eboot+0xaae980): `vmovss xmm1,[rdx+14h]`.
    Fix {
        name: "lamps by the PS5's height",
        offset: 0xaaec0c,
        from: (5, 0xf540_5d9b_6a98_d0ec),
        change: Change::Hook { at: 0, handler: crate::dispmode::hook_lamps },
        kind: "PC settings (Detail Distance)",
        why: "a lamp goes by its size in pixels as well, and there are shadows for 16 at a time",
        only_with: None,
    },
    // The title menu's handler of a choice (eboot+0x7c9ae0): r12d the chosen item's hash, read
    // from the game values and compared with its items' from eboot+0x7c9d70, `cmp r12d,imm32`
    // (7 bytes; an unknown choice leaves the menu as it was). `quit::menu_hook` answers the
    // port's Exit Game item (`QuitGame`, `pcsettings::front_end`).
    Fix {
        name: "title menu Exit Game",
        offset: 0x7c9d70,
        from: (7, 0xd918dc0def1635c6),
        change: Change::Hook { at: 0, handler: crate::quit::menu_hook },
        kind: "Quit Game (the title menu's Exit Game)",
        why: "the port's Exit Game item on the title menu ends the session",
        only_with: None,
    },
    // The title's handler of a changed setting (eboot+0xb4700, an observer of
    // its settings registry; rsi the setting): `push rbp; mov rbp,rsp; push
    // rbx; push rax`. The PC settings learn every change there (`pcsettings`).
    Fix {
        name: "setting changes (PC settings)",
        offset: 0xb4700,
        from: (6, 0x83070935aae6d2c9),
        change: Change::Hook { at: 0, handler: crate::pcsettings::changed_hook },
        kind: "PC settings",
        why: "the port applies its settings when the title's SETTINGS screen changes them",
        only_with: None,
    },
    // The PC settings' values at the title's own settings paths (`pcsettings::store`): the
    // menu bindings' scans of the store (`UISetting_<type>::Evaluate`) for the PC keys ...
    // The button prompts (`pcsettings::prompts`): the text renderer's inline-image draw
    // (eboot+0x150e380) after its map from a text's button hash to a glyph entity's name hash
    // (r15d), before the entity's lookup: `lea rcx,[rbp-90h]`.
    // The languages (`languages`): the releases' lists, one being set, the kept options being read; and those options handed to the menus (`pcsettings::published_hook`). Each at its entry: `push rbp; mov rbp,rsp; push r15`.
    Fix {
        name: "every language of the copy offered",
        offset: 0x883f00,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::languages::titles_hook },
        kind: "languages",
        why: "every release offers those of its region alone, and every copy holds all of them",
        only_with: None,
    },
    Fix {
        name: "the languages the player chose",
        offset: 0x865210,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::languages::set_hook },
        kind: "languages",
        why: "the launcher's first page and the game's own page are one choice",
        only_with: None,
    },
    Fix {
        name: "kept options read",
        offset: 0x22410,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::languages::read_hook },
        kind: "languages",
        why: "what the game kept is known from there on",
        only_with: None,
    },
    Fix {
        name: "the game's options as its menus get them",
        offset: 0xb4ec0,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::pcsettings::published_hook },
        kind: "PC settings",
        why: "what earlier versions of the port had settings for goes into the game's own once",
        only_with: None,
    },
    // The interface's nodes, noted as the game makes and destroys them (their constructor and destructor, the only places that name their table of functions): `push rbp; mov rbp,rsp; push r14` / `r15`.
    Fix {
        name: "menu nodes noted (made)",
        offset: 0xe0cf40,
        from: (6, 0x82d75b35aabe3a5d),
        change: Change::Hook { at: 0, handler: crate::uistate::made_hook },
        kind: "PC controls",
        why: "the mouse pointer has to know what lies under it",
        only_with: None,
    },
    Fix {
        name: "menu nodes noted (gone)",
        offset: 0xe0d0d0,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Hook { at: 0, handler: crate::uistate::gone_hook },
        kind: "PC controls",
        why: "the mouse pointer has to know what lies under it",
        only_with: None,
    },
    Fix {
        name: "button prompts (glyphs)",
        offset: 0x150e645,
        from: (7, 0x5852fe0d91453bd2),
        change: Change::Hook { at: 0, handler: crate::pcsettings::prompts::glyph_hook },
        kind: "PC controls",
        why: "the title's text shows PlayStation buttons only: keyboard, mouse and Xbox glyphs stand in for them",
        only_with: None,
    },
    Fix {
        name: "PC settings (bool lookups)",
        offset: 0xc3a8e5,
        from: (8, 0xc752abb0241b5555),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::eval_bool_hook },
        kind: "PC settings",
        why: "the achievement pop-up is shown by a setting the title's store does not hold",
        only_with: None,
    },
    Fix {
        name: "PC settings (int lookups)",
        offset: 0xc24245,
        from: (8, 0xd03f73fd5c6e9315),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::eval_int_hook },
        kind: "PC settings",
        why: "the title's store holds only the settings it registers",
        only_with: None,
    },
    Fix {
        name: "PC settings (float lookups)",
        offset: 0xc24d15,
        from: (7, 0x75b77c455c297c78),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::eval_float_hook },
        kind: "PC settings",
        why: "the title's store holds only the settings it registers",
        only_with: None,
    },
    // ... and the menu's setters (`mov qword ptr [rbp-48h],0` after each loads the store).
    Fix {
        name: "PC settings (int changes)",
        offset: 0xfa5cba,
        from: (8, 0x484e6b386f04fc65),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::set_int_hook },
        kind: "PC settings",
        why: "the port keeps and applies the PC settings the menu changes",
        only_with: None,
    },
    Fix {
        name: "PC settings (float changes)",
        offset: 0xfa5ee5,
        from: (8, 0x484e6b386f04fc65),
        change: Change::Hook { at: 0, handler: crate::pcsettings::store::set_float_hook },
        kind: "PC settings",
        why: "the port keeps and applies the PC settings the menu changes",
        only_with: None,
    },
    // RAD's sound system: a voice's speaker-gain setter (eboot+0x1e4b340, `cmp edx,8; mov
    // ecx,8`: rdi the voice, rsi a speaker-by-channel gain matrix, edx the speaker count).
    // The title's movie player routes Bink track k to speaker k alone (eboot+0x981dec: a 5.1
    // movie as six mono tracks), so the one movie with sound, the PlayStation Studios logo
    // (one stereo track), played its left channel from the front left and lost its right.
    Fix {
        name: "stereo movie sound on both front speakers",
        offset: 0x1e4b340,
        from: (8, 0x3933a16e8590f353),
        change: Change::Hook { at: 0, handler: crate::hle::libs::devices::rad_speaker_hook },
        kind: "title bug",
        why: "a stereo movie track routed like a 5.1 movie's mono tracks keeps only its left channel",
        only_with: None,
    },
    // What the enemies hear (a list of noises, each with its reach at +0x14 and the time it has left at +0x18; eboot+0x10a7a0 for a list, +0x10a840 for one): the reach lost a
    // hundredth at every frame. `vmovss xmm1,[0.99]` came before `mov rbx,rdi; mov rax,r14`; the second is a function of its own, whole.
    Fix {
        name: "a noise reaches as far at every frame rate",
        offset: 0x10a7c0,
        from: (6, 0x8a29c2b053e08b14),
        change: Change::Insert { at: 0, code: crate::gamestep::noises_code },
        kind: "PC frame rates",
        why: "enemies heard less far above 60 frames a second",
        only_with: Some("!DS_BY_FRAMES"),
    },
    Fix {
        name: "a noise reaches as far at every frame rate (one)",
        offset: 0x10a840,
        from: (33, 0x7b7df9f02a2b9ac),
        change: Change::Insert { at: 0, code: crate::gamestep::noise_code },
        kind: "PC frame rates",
        why: "enemies heard less far above 60 frames a second",
        only_with: Some("!DS_BY_FRAMES"),
    },
    // The camera of eboot+0x181b00 in its fourth state goes a tenth of the way to what it follows at every frame, sideways (`vbroadcastss xmm3,[0.1]` before `mov rdi,r13;
    // vshufps xmm2,xmm1,xmm1,0E8h`).
    Fix {
        name: "a camera that lags behind does so by time",
        offset: 0x182039,
        from: (8, 0xcc5ca86bf4f1fb59),
        change: Change::Insert { at: 0, code: crate::gamestep::lag_code },
        kind: "PC frame rates",
        why: "it caught up sooner above 60 frames a second",
        only_with: Some("!DS_BY_FRAMES"),
    },
    // Memory the renderer lets go (`RenderDeferredMemoryDeleter::FlushPendingFree`, eboot+0x901c40: `push rbp; mov rbp,rsp; push r15`; rdi the object, sil forced or not).
    Fix {
        name: "memory let go waits its time",
        offset: 0x901c40,
        from: (6, 0x82d75a35aabe38aa),
        change: Change::Insert { at: 0, code: crate::gamestep::flush_code },
        kind: "PC frame rates",
        why: "it goes three frames after it was let go, sooner than the texture streaming is done with it at high frame rates",
        only_with: Some("!DS_FREE_BY_FRAMES"),
    },
    // The frame step (`gamestep`): after the application's per-frame call of it returned
    // (eboot+0xb27f77 calls eboot+0xb280e0; `mov rax,[rbx+28E8h]`, rbx the application
    // object, its timer at +0x28F0).
    Fix {
        name: "the frame step follows the frames shown",
        offset: 0xb27f7c,
        from: (7, 0x6aae3b529a211d65),
        change: Change::Hook { at: 0, handler: crate::gamestep::after_step },
        kind: "PC frame rates, `tune pace_step`",
        why: "the title steps the game by 1/59.94 s at least and in halves of it, whatever the frames' real spacing",
        only_with: None,
    },
    // A frame's main thread is through with it (`mov rdi,[rbx+28F0h]`, r14 the frame), and after its wait for the render thread
    // (0x9febb0) hands it over (`mov rax,[rbx+40F0h]`).
    Fix {
        name: "a frame's work is over on the main thread",
        offset: 0xb2608b,
        from: (7, 0x6fda9be6f0aed055),
        change: Change::Hook { at: 0, handler: crate::latency::through },
        kind: "PC settings: Low Latency",
        why: "how long frames wait for one another",
        only_with: None,
    },
    Fix {
        name: "a frame goes to the render thread",
        offset: 0xb260e0,
        from: (7, 0x3b11a28afad74fd5),
        change: Change::Hook { at: 0, handler: crate::latency::handed },
        kind: "PC settings: Low Latency",
        why: "how long frames wait for one another",
        only_with: None,
    },
    // (The engine runs a job, 0x83c1e0, r14; it is over: `mov [rbp-38h],rax; shl rax,4`.)
    Fix {
        name: "a job is over",
        offset: 0x83c488,
        from: (8, 0x28efea4ac2ca82b0),
        change: Change::Hook { at: 0, handler: crate::jobtrace::end },
        kind: "diagnosis",
        why: "what the engine's workers run when (the control command `jobtrace`)",
        only_with: Some("DS_JOB_TRACE"),
    },
    // (RenderThread::ProcessRenderThread, 0x9ffc20, its state set back to idle: `mov rdi,r14; xor esi,esi`.)
    Fix {
        name: "the render thread is through with a frame",
        offset: 0x9ffe37,
        from: (5, 0x94ea4c0702bd5f80),
        change: Change::Hook { at: 0, handler: crate::latency::over },
        kind: "PC settings: Low Latency",
        why: "how long frames wait for one another",
        only_with: None,
    },
];

/// Whether the fix of this name was applied.
/// FNV-1a (64-bit) of `b`: how a fix's expected instructions are recognized.
fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3))
}

pub fn applied(name: &str) -> bool {
    FIXES.iter().position(|f| f.name == name).is_some_and(|i| APPLIED[i].load(Ordering::Relaxed))
}

/// `mov dword ptr [rcx+33Ch], -1` after counting the run (rax kept; the
/// System V red zone below rsp skipped; the flags the counter changes are set
/// again by the displaced `cmp`).
fn cmesh_unload_code(counter: u64) -> Vec<u8> {
    let mut c = vec![0x48, 0x8d, 0x64, 0x24, 0x80, 0x50, 0x48, 0xb8]; // lea rsp,[rsp-80h]; push rax; mov rax, imm64
    c.extend_from_slice(&counter.to_le_bytes());
    c.extend_from_slice(&[0xf0, 0x48, 0xff, 0x00]); // lock inc qword ptr [rax]
    c.extend_from_slice(&[0x58, 0x48, 0x8d, 0xa4, 0x24, 0x80, 0x00, 0x00, 0x00]); // pop rax; lea rsp,[rsp+80h]
    c.extend_from_slice(&[0xc7, 0x81, 0x3c, 0x03, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff]); // mov dword ptr [rcx+33Ch], -1
    c
}

/// Where they are, from the module's start.
pub fn places() -> impl Iterator<Item = u64> {
    FIXES.iter().map(|f| f.offset as u64)
}

/// Applies the fixes to the main executable (`ranges`: its functions, for
/// inserted code).
pub fn apply(p: &mut crate::patch::Patcher, ranges: &[(u64, u64)]) {
    if std::env::var("DS_TITLEFIX").ok().as_deref() == Some("0") {
        crate::info!("title fixes off (DS_TITLEFIX=0)");
        return;
    }
    crate::dispmode::init();
    crate::pcsettings::convar::init(p.base, p.image);
    crate::gamestep::init(p.base);
    for (i, f) in FIXES.iter().enumerate() {
        let unmet = |n: &str| match n.strip_prefix('!') {
            Some(x) => std::env::var_os(x).is_some(),
            None => std::env::var_os(n).is_none(),
        };
        if f.only_with.is_some_and(|v| v.split('|').all(unmet)) {
            continue;
        }
        if p.image.get(f.offset..f.offset + f.from.0).map(fnv1a) != Some(f.from.1) {
            crate::warn!("title fix '{}': unexpected bytes at eboot+{:#x} (another title version?); not applied", f.name, f.offset);
            continue;
        }
        let done = match &f.change {
            Change::Insert { at, code } => p.insert((f.offset + at) as u64, ranges, &code(RUNS[i].as_ptr() as u64)).map(|_| ()),
            Change::Hook { at, handler } => p.hook((f.offset + at) as u64, ranges, *handler as usize as u64, i as u32).map(|_| ()),
        };
        match done {
            Ok(()) => {
                APPLIED[i].store(true, Ordering::Relaxed);
                crate::info!("title fix '{}' at eboot+{:#x} ({}): {}", f.name, f.offset, f.kind, f.why);
            }
            Err(e) => crate::warn!("title fix '{}' at eboot+{:#x}: {e}; not applied", f.name, f.offset),
        }
    }
    // The idle job workers' sleep needs all three of its hooks.
    if (1..=3).all(|i| APPLIED[i].load(Ordering::Relaxed)) {
        crate::jobidle::enable();
    }
    // Raw mouse look needs both of its hooks.
    if (4..=5).all(|i| APPLIED[i].load(Ordering::Relaxed)) {
        crate::camhook::enable();
    }
}

/// For the status report: how often the applied fixes' code ran.
pub fn status() -> String {
    let runs: Vec<String> = FIXES
        .iter()
        .enumerate()
        // (The engine map's inserted code keeps no count: `engine` reports it.)
        .filter(|(i, f)| APPLIED[*i].load(Ordering::Relaxed) && matches!(f.change, Change::Insert { .. }) && !f.kind.starts_with("engine map"))
        .map(|(i, f)| format!("'{}' ran {} times", f.name, RUNS[i].load(Ordering::Relaxed)))
        .collect();
    let fixes = if runs.is_empty() { String::new() } else { format!("    title fixes: {}\n", runs.join(", ")) };
    fixes + &crate::jobidle::status() + &crate::fence::status() + &crate::attacks::status() + &crate::rates::status() + &crate::films::status() + &crate::gamestep::status() + &crate::loading::status() + &crate::filemap::status() + &crate::render::outside::status() + &crate::camhook::status() + &crate::vgdiag::status() + &crate::dispmode::status() + &crate::pcsettings::store::status()
}
