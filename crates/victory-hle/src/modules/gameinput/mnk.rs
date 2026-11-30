//! Keyboard and mouse as the title's pad: PhialsBasement's gta6-mnk-mod
//! (`mouse-pad.py`, `look_model.py`, `look_sender.py`, `cmd_gta.c`) on the
//! Xbox build, in process (`VICTORY_MNK=1`).
//!
//! The 0 key takes control (the cursor is hidden and kept in the window) and gives
//! it back; Ctrl+Alt+Backspace always gives it back. While it is taken, the
//! keys and mouse buttons drive the title's pad by the mod's layout (GTA V's
//! PC defaults, a vehicle layout while in a vehicle), and the keyboard device
//! shows no keys. The mouse turns the camera through the right stick: each
//! poll sends the stick value whose turn rate, by the title's own response
//! (the look model), equals the mouse's mean rate over the last game frame.
//! `[` / `]` make the mouse slower / faster by 10 %; X held is gentle input.
//!
//! The title's state comes from its own input actions, read in process: a
//! vehicle while `INPUT_VEH_ACCELERATE` is active, a menu while
//! `INPUT_MOVE_UP_ONLY` is not (the action table the Vertex kit found on this
//! build). After 10 s of play the look actions' scale is raised to
//! `VICTORY_MNK_LOOK_SCALE` (3; 0 leaves it stock), as the mod's look patch
//! does, and the look model follows the scale the title really has.
//!
//! In-game settings the look model assumes, as the mod's README says: right
//! stick dead zone 0, sensitivity sliders at maximum, free aim, the default
//! response curve, invert look off (`VICTORY_MNK_INVERT_Y=1` instead).
//! `VICTORY_MNK_SPEED` (16000): mouse counts per second that turn the camera
//! at its fastest; lower is faster.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicIsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
use windows_sys::Win32::UI::Input::{
    GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT,
    RIM_TYPEMOUSE, RegisterRawInputDevices,
};
use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
use windows_sys::Win32::UI::WindowsAndMessaging::{ClipCursor, GetClientRect};

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT,
    RIGHT_SHOULDER, RIGHT_STICK, UP, VIEW, X, Y,
};

// ---- the look model (look_model.py) ---------------------------------------

/// The in-game dead zone slider at 0.
const DEADZONE: f64 = 0.01;
/// The sensitivity sliders at maximum.
const SENSITIVITY: f64 = 1.65;
const INVERSE_STEPS: usize = 4096;

/// Segments `(outStart, inStart, inEnd, outEnd, exp)` of a response curve.
type Curve = &'static [(f64, f64, f64, f64, f64)];
/// Response curve "set1", on foot (tuning block + 336, slot +168).
const ON_FOOT_CURVE: Curve = &[(0.0, 0.0, 0.9, 0.7, 2.0), (0.7, 0.9, 1.0, 0.75, 0.5)];
/// Free aim (slot +8).
const AIM_CURVE: Curve = &[(0.0, 0.0, 1.0, 0.6, 1.25)];
/// MaxHeadingSpeed, MaxPitchSpeed (degrees a second).
const ON_FOOT_MAX_SPEEDS: (f64, f64) = (170.0, 108.0);
const AIM_MAX_SPEEDS: (f64, f64) = (216.0, 138.0);

fn segment_curve(segments: Curve, m: f64) -> f64 {
    for &(out_start, in_start, in_end, out_end, exp) in segments {
        if in_end < m {
            continue;
        }
        let span = in_end - in_start;
        let x = if span > 0.0 { (m - in_start) / span } else { 1.0 };
        return (out_start + (out_end - out_start).max(0.0) * x.max(0.0).powf(exp)).clamp(0.0, 1.0);
    }
    segments.last().map_or(0.0, |s| s.3)
}

/// The title's right stick to camera turn rate, and its inverse.
struct LookModel {
    curve: Curve,
    gain: (f64, f64),
    scale: f64,
    mag_at_1: f64,
    /// `g(r) = r * MAG(r)` on `[0, 1]`: monotone, inverted by table.
    g: Vec<f64>,
}

impl LookModel {
    fn new(curve: Curve, max_speeds: (f64, f64), scale: f64) -> LookModel {
        let mag = |m: f64| segment_curve(curve, m).min(m);
        let g = (0..=INVERSE_STEPS).map(|i| i as f64 / INVERSE_STEPS as f64).map(|r| r * mag(r)).collect();
        LookModel {
            curve,
            gain: (SENSITIVITY * max_speeds.0, SENSITIVITY * max_speeds.1),
            scale,
            mag_at_1: mag(1.0),
            g,
        }
    }

    fn mag(&self, m: f64) -> f64 {
        segment_curve(self.curve, m).min(m)
    }

    /// Turn rate (degrees a second; right and down positive) for
    /// the stick the title reads.
    fn rate(&self, fx: f64, fy: f64) -> (f64, f64) {
        let f = fx.hypot(fy);
        if f <= DEADZONE {
            return (0.0, 0.0);
        }
        let t = ((f - DEADZONE) / (1.0 - DEADZONE)).min(1.0);
        let k = t * self.scale / f;
        let (vx, vy) = (fx * k, fy * k);
        let mag = self.mag(vx.hypot(vy).min(1.0));
        (mag * self.gain.0 * vx, mag * self.gain.1 * vy)
    }

    /// The stick (right and down positive) for a turn rate, at most full stick.
    fn stick(&self, rate_h: f64, rate_p: f64) -> (f64, f64) {
        let (wx, wy) = (rate_h / self.gain.0, rate_p / self.gain.1);
        let w = wx.hypot(wy);
        if w == 0.0 {
            return (0.0, 0.0);
        }
        let v = if w >= self.mag_at_1 {
            (w / self.mag_at_1).min(self.scale)
        } else {
            let i = self.g.partition_point(|&g| g < w).clamp(1, INVERSE_STEPS);
            let (g0, g1) = (self.g[i - 1], self.g[i]);
            let r0 = (i - 1) as f64 / INVERSE_STEPS as f64;
            r0 + (w - g0) / (g1 - g0) / INVERSE_STEPS as f64
        };
        let f = (DEADZONE + (1.0 - DEADZONE) * v / self.scale).min(1.0);
        (f * wx / w, f * wy / w)
    }

    /// Fastest heading turn (degrees a second): full stick across.
    fn max_rate(&self) -> f64 {
        self.rate(1.0, 0.0).0
    }
}

// ---- the look sender (look_sender.py) -------------------------------------

/// Counts in one poll are spread over this much time (s).
const COUNT_SPAN_S: f64 = 0.002;

/// Mouse counts in, the stick out, so the camera turns as far as
/// the mouse: the stick always shows the mouse's mean rate over the
/// last game frame, whenever the title reads it.
#[derive(Default)]
struct LookSender {
    total: (f64, f64),
    /// `(time, total x, total y)`, oldest first.
    points: VecDeque<(f64, f64, f64)>,
}

impl LookSender {
    fn record(&mut self, now: f64, dx: f64, dy: f64) {
        if self.points.back().is_none_or(|p| p.0 < now - COUNT_SPAN_S) {
            self.points.push_back((now - COUNT_SPAN_S, self.total.0, self.total.1));
        }
        self.total = (self.total.0 + dx, self.total.1 + dy);
        self.points.push_back((now, self.total.0, self.total.1));
    }

    fn total_at(&self, t: f64) -> (f64, f64) {
        let (t0, x0, y0) = self.points[0];
        let (t1, x1, y1) = self.points[1];
        if t <= t0 {
            return (x0, y0);
        }
        let k = (t - t0) / (t1 - t0);
        (x0 + k * (x1 - x0), y0 + k * (y1 - y0))
    }

    /// The stick (right and down positive) for this moment.
    fn step(&mut self, now: f64, dx: f64, dy: f64, deg_per_count: f64, model: &LookModel, frame_s: f64) -> (f64, f64) {
        if dx != 0.0 || dy != 0.0 {
            self.record(now, dx, dy);
        }
        let start = now - frame_s;
        while self.points.len() >= 2 && self.points[1].0 <= start {
            self.points.pop_front();
        }
        if self.points.len() < 2 {
            self.points.clear();
            return (0.0, 0.0);
        }
        let (sx, sy) = self.total_at(start);
        let rate_h = deg_per_count * (self.total.0 - sx) / frame_s;
        let rate_p = deg_per_count * (self.total.1 - sy) / frame_s;
        model.stick(rate_h, rate_p)
    }
}

// ---- the title's state (cmd_gta.c, through the action table) --------------

/// The input system's actions: u32 count, then the array (title
/// offsets; the Vertex kit's `keyboard_events`).
const ACTION_COUNT: usize = 0xab7_7bd4;
const ACTION_ARRAY: usize = 0xab7_7bd8;
const ACTION_SIZE: usize = 0x160;
const ACTION_ID_AT: usize = 0x128;
const ACTION_FLAGS_AT: usize = 0x158;
const ACTIVE_BIT: u32 = 2;
/// The action's value object (+0xD0) and its scale (+0x40 in it).
const ACTION_SCALE_AT: usize = 0xD0 + 0x40;
const VEH_ACCELERATE: u32 = 0x5B9F_D4E2;
const MOVE_UP_ONLY: u32 = 0x8FD0_15D8;
const LOOK_LR: u32 = 0xA987_235F;
const LOOK_UD: u32 = 0xD204_7988;
/// The camera's frame time (float, s): the title's `dt`, read by
/// its look-speed code (`0x140A055F0`, the reversal brake).
const CAMERA_DT: usize = 0xabb_ef4c;

// The camera tuning patches (gta_tuning.py), found in this exe:
// - `0x140A050A0` CamParam_LookSpeed_Update, `0x140A05140` _Apply,
//   `0x140A05220` the speed slew; same layout as on the PS5.
// - `0x140E4E680` calls the update directly (the camera's look
//   component calls it so, never through the vtable): that call
//   goes to us, we tune the param and call the update.

/// The one call of CamParam_LookSpeed_Update: `call rel32` here.
const UPDATE_CALL: usize = 0xe4_e799;
const PARAM_UPDATE: usize = 0xa0_50a0;
/// 1000.0 in read-only data: the slew limits point here.
const CONST_1000: usize = 0x615_9c28;
const PARAM_ID_AT: usize = 24;
const LOOK_SPEED_ID: u32 = 58;
/// The param's accel and decel pointers (`_ApproachSpeeds`).
const SLEW_PTRS: [usize; 2] = [0x68, 0x70];
/// Its MaxSpeeds contributors: u32 count at +12, array at +16; the
/// active one is the last (`_Apply`).
const CONTRIBUTORS: (usize, usize) = (12, 16);

/// The title's frame update for look-speed params, ours in front.
static PARAM_ORIGINAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Where the snap enable byte sits from a contributor, once found
/// by its data (enable 1, then 20.0 and 10.0 degrees).
static SNAP_AT: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(isize::MIN);
static TUNED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Slew off and axis snap off for one live look-speed param.
///
/// # Safety
/// `param` is a param the title is updating on this thread.
unsafe fn tune(param: *mut u8, base: usize) {
    // SAFETY: fields of a live param and of its live contributor.
    unsafe {
        if param.add(PARAM_ID_AT).cast::<u32>().read() != LOOK_SPEED_ID {
            return;
        }
        let one = base + CONST_1000;
        for off in SLEW_PTRS {
            let ptr = param.add(off).cast::<usize>();
            if ptr.read() != one {
                ptr.write(one);
            }
        }
        let count = param.add(CONTRIBUTORS.0).cast::<u32>().read() as usize;
        let array = param.add(CONTRIBUTORS.1).cast::<*const usize>().read();
        if count == 0 || count > 64 || array.is_null() {
            return;
        }
        let contributor = array.add(count - 1).read();
        if contributor == 0 {
            return;
        }
        let mut at = SNAP_AT.load(Ordering::Relaxed);
        if at == isize::MIN {
            let snap = |k: isize| {
                let p = (contributor as isize + k) as *const u8;
                p.read() == 1 && p.add(4).cast::<f32>().read() == 20.0 && p.add(8).cast::<f32>().read() == 10.0
            };
            let Some(k) = (-0x40..=0x80).step_by(4).find(|&k| snap(k)) else { return };
            at = k;
            SNAP_AT.store(k, Ordering::Relaxed);
            let speeds = (contributor as *const u8).add(16).cast::<[f32; 2]>().read();
            tracing::info!(snap_at = k, max_speeds = ?speeds, "keyboard and mouse: the look input's axis snap found");
        }
        let flag = (contributor as isize + at) as *mut u8;
        if flag.read() == 1 && flag.add(4).cast::<f32>().read() == 20.0 {
            flag.write(0);
        }
    }
    if TUNED.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!("keyboard and mouse: look speed slew and axis snap off (mod tuning patches)");
    }
}

extern "system" fn look_speed_update(param: *mut u8) -> isize {
    if let Some(base) = crate::runtime::main_image() {
        // SAFETY: the title calls this for a live param, on its thread.
        unsafe { tune(param, base) };
    }
    let original = PARAM_ORIGINAL.load(Ordering::Relaxed);
    // SAFETY: the title's own update, of this signature.
    let original: extern "system" fn(*mut u8) -> isize = unsafe { std::mem::transmute(original) };
    original(param)
}

/// A page within reach of a `rel32` from `near`, executable:
/// `jmp [rip]` to `target`.
fn stub_near(near: usize, target: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
    const STEP: usize = 64 << 10;
    let start = near & !(STEP - 1);
    // Below the image first (its own range is taken), then above.
    let tries = (1..16384).map(|i| start.wrapping_sub(i * STEP)).chain((1..16384).map(|i| start + i * STEP));
    for at in tries {
        if at.abs_diff(near) >= 0x7fff_0000 {
            continue;
        }
        // SAFETY: a fresh page at an address of our choosing, or null.
        let page = unsafe { VirtualAlloc(at as _, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) } as usize;
        if page == 0 {
            continue;
        }
        let mut code = [0xFFu8, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        code[6..].copy_from_slice(&target.to_le_bytes());
        // SAFETY: our page, 14 bytes of it.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len()) };
        return Some(page);
    }
    None
}

/// Points the title's one call of the look-speed update at
/// [`look_speed_update`], if the call is as expected.
fn hook_look_speed(base: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    let call = base + UPDATE_CALL;
    let original = base + PARAM_UPDATE;
    let rel = |to: usize| (to as i64 - (call as i64 + 5)) as i32;
    if read::<u8>(call) != Some(0xE8) || read::<i32>(call + 1) != Some(rel(original)) {
        tracing::warn!("keyboard and mouse: the look-speed update call is not as expected; tuning patches off");
        return false;
    }
    let Some(stub) = stub_near(call, look_speed_update as *const () as usize) else {
        tracing::warn!("keyboard and mouse: no page near the title for the look-speed hook");
        return false;
    };
    PARAM_ORIGINAL.store(original, Ordering::Relaxed);
    let mut old = 0;
    // SAFETY: the call's 4-byte operand, made writable for one store
    // (within one cache line: a thread sees old or new) and protected.
    unsafe {
        if VirtualProtect((call + 1) as _, 4, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        ((call + 1) as *mut i32).write_unaligned(rel(stub));
        VirtualProtect((call + 1) as _, 4, old, &mut old);
    }
    tracing::info!(stub = format_args!("{stub:#x}"), "keyboard and mouse: look-speed update hooked at its call");
    true
}

/// Play this long (s) before the look scale is written: while
/// the title brings its tables up a write could land in freed memory.
const PATCH_SETTLE_S: f64 = 10.0;
const PATCH_CHECK_S: f64 = 5.0;

fn read<T: Copy + Default>(at: usize) -> Option<T> {
    let mut value = T::default();
    let mut got = 0;
    // SAFETY: a read of our own process that fails on unmapped memory.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), at as _, (&raw mut value).cast(), size_of::<T>(), &mut got)
    };
    (ok != 0 && got == size_of::<T>()).then_some(value)
}

/// A plain store, as the title's own: the layer write-guards title
/// pages, and its fault handler takes a store (WriteProcessMemory
/// under Wine refuses a guarded page).
fn write_f32(at: usize, value: f32) -> bool {
    // SAFETY: a float of a live title object the caller read and
    // checked; aligned (the action's fields are).
    unsafe { (at as *mut f32).write_volatile(value) };
    read::<f32>(at) == Some(value)
}

/// The title's input actions, found by id and kept until they move.
#[derive(Default)]
struct Actions {
    found: Vec<(u32, usize)>,
}

impl Actions {
    fn table() -> Option<(usize, usize)> {
        let base = crate::runtime::main_image()?;
        let count = read::<u32>(base + ACTION_COUNT)? as usize;
        let array = read::<usize>(base + ACTION_ARRAY)?;
        (array != 0 && (1..4096).contains(&count)).then_some((array, count))
    }

    /// The action with id `id`, if the table holds it now.
    fn get(&mut self, id: u32) -> Option<usize> {
        if let Some(&(_, at)) = self.found.iter().find(|(i, _)| *i == id)
            && read::<u32>(at + ACTION_ID_AT) == Some(id)
        {
            return Some(at);
        }
        self.found.retain(|(i, _)| *i != id);
        let (array, count) = Self::table()?;
        let at = (0..count).map(|i| array + i * ACTION_SIZE).find(|&a| read::<u32>(a + ACTION_ID_AT) == Some(id))?;
        self.found.push((id, at));
        Some(at)
    }

    fn active(&mut self, id: u32) -> Option<bool> {
        let at = self.get(id)?;
        Some(read::<u32>(at + ACTION_FLAGS_AT)? & ACTIVE_BIT != 0)
    }
}

// ---- input ------------------------------------------------------------------

/// Logical pad controls.
#[derive(Clone, Copy)]
enum Spec {
    Button(u32),
    LeftTrigger,
    RightTrigger,
    Left(f32, f32),
    Right(f32, f32),
}

use Spec::{Button as Bt, Left as Ls, LeftTrigger as L2, Right as Rs, RightTrigger as R2};

/// Virtual keys the layout names.
mod vk {
    pub const LBUTTON: u8 = 0x01;
    pub const RBUTTON: u8 = 0x02;
    pub const MBUTTON: u8 = 0x04;
    pub const XBUTTON1: u8 = 0x05;
    pub const XBUTTON2: u8 = 0x06;
    pub const BACK: u8 = 0x08;
    pub const TAB: u8 = 0x09;
    pub const RETURN: u8 = 0x0D;
    pub const CAPITAL: u8 = 0x14;
    pub const ESCAPE: u8 = 0x1B;
    pub const SPACE: u8 = 0x20;
    pub const PRIOR: u8 = 0x21;
    pub const NEXT: u8 = 0x22;
    pub const LEFT: u8 = 0x25;
    pub const UP: u8 = 0x26;
    pub const RIGHT: u8 = 0x27;
    pub const DOWN: u8 = 0x28;
    pub const NUMPAD0: u8 = 0x60;
    pub const LSHIFT: u8 = 0xA0;
    pub const LCONTROL: u8 = 0xA2;
    pub const LMENU: u8 = 0xA4;
    pub const COMMA: u8 = 0xBC;
    pub const PERIOD: u8 = 0xBE;
    pub const OEM_4: u8 = 0xDB;
    pub const OEM_6: u8 = 0xDD;
}

/// GTA V's PC defaults onto GTA VI's pad (the mod's `GLOBAL`). The
/// pad's Y axis is up positive here: W pushes the left stick up.
fn global(key: u8) -> &'static [Spec] {
    const NUM: u8 = vk::NUMPAD0;
    match key {
        b'W' => &[Ls(0.0, 1.0)],
        b'S' => &[Ls(0.0, -1.0)],
        b'A' => &[Ls(-1.0, 0.0)],
        b'D' => &[Ls(1.0, 0.0)],
        k if k == NUM + 8 => &[Ls(0.0, 1.0)],
        k if k == NUM + 5 || k == NUM + 2 => &[Ls(0.0, -1.0)],
        k if k == NUM + 4 => &[Ls(-1.0, 0.0)],
        k if k == NUM + 6 => &[Ls(1.0, 0.0)],
        k if k == NUM + 7 => &[Bt(X)],
        k if k == NUM + 9 => &[Bt(B)],
        k if k == NUM + 1 => &[Bt(LEFT)],
        k if k == NUM + 3 => &[Bt(RIGHT)],
        k if k == NUM => &[Bt(RIGHT_SHOULDER)],
        b'I' => &[Rs(0.0, 1.0)],
        b'K' => &[Rs(0.0, -1.0)],
        b'J' => &[Rs(-1.0, 0.0)],
        b'L' => &[Rs(1.0, 0.0)],
        vk::LBUTTON => &[R2],
        vk::RBUTTON => &[L2],
        vk::MBUTTON => &[Bt(UP)],
        vk::XBUTTON1 => &[Bt(X)],
        vk::XBUTTON2 => &[Bt(LEFT)],
        vk::SPACE | vk::RETURN => &[Bt(A)],
        vk::LCONTROL | b'H' | vk::BACK => &[Bt(B)],
        b'R' | b'T' => &[Bt(X)],
        b'E' | b'F' => &[Bt(Y)],
        vk::TAB | vk::PRIOR => &[Bt(LEFT_SHOULDER)],
        b'Q' | vk::NEXT => &[Bt(RIGHT_SHOULDER)],
        vk::LSHIFT => &[Bt(LEFT_STICK)],
        b'C' => &[Bt(RIGHT_STICK)],
        vk::CAPITAL => &[Bt(LEFT_STICK), Bt(RIGHT_STICK)],
        vk::UP => &[Bt(UP)],
        vk::DOWN | b'Z' => &[Bt(DOWN)],
        vk::LEFT | b'B' | vk::COMMA | vk::PERIOD => &[Bt(LEFT)],
        vk::RIGHT | b'G' | vk::LMENU => &[Bt(RIGHT)],
        b'M' | b'V' => &[Bt(VIEW)],
        vk::ESCAPE | b'P' => &[Bt(MENU)],
        _ => &[],
    }
}

/// GTA V PC vehicle keys onto GTA VI's vehicle buttons (`VEHICLE`).
fn vehicle(key: u8) -> Option<&'static [Spec]> {
    Some(match key {
        b'W' => &[R2],
        b'S' => &[L2],
        vk::LBUTTON => &[Bt(RIGHT_SHOULDER)],
        b'G' => &[Bt(LEFT_STICK)],
        b'Q' => &[Bt(LEFT)],
        b'E' => &[Bt(RIGHT)],
        vk::LSHIFT => &[Ls(0.0, 1.0)],
        vk::LCONTROL => &[Ls(0.0, -1.0)],
        _ => return None,
    })
}

const GENTLE: u8 = b'X';
/// Takes and gives back control: the top-row 0 key (F10, the
/// system's menu key, needed two presses under Wine).
const TOGGLE_KEY: u8 = b'0';
const ZOOM_PULSE_S: f64 = 0.15;
const SPEED_STEP: f64 = 1.1;

/// Clamped to the unit circle, so diagonals are not faster.
fn unit(x: f32, y: f32) -> (f32, f32) {
    let (x, y) = (x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0));
    let n = x.hypot(y);
    if n > 1.0 { (x / n, y / n) } else { (x, y) }
}

// ---- the bridge ---------------------------------------------------------------

/// Whether the bridge is on at all (`VICTORY_MNK=1`).
pub(crate) fn enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("VICTORY_MNK").is_some_and(|v| v == "1"));
    *ON
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).filter(|v: &f64| v.is_finite()).unwrap_or(default)
}

/// Mouse motion since the last poll, from raw input.
static DX: AtomicI64 = AtomicI64::new(0);
static DY: AtomicI64 = AtomicI64::new(0);
static WHEEL: AtomicI64 = AtomicI64::new(0);
/// The title's window, raw input registered for it.
static WINDOW: AtomicIsize = AtomicIsize::new(0);
/// Control is taken: the cursor is hidden and kept in the window.
static TAKEN: AtomicBool = AtomicBool::new(false);

struct Bridge {
    start: Instant,
    held: Vec<u8>,
    pulses: Vec<(u32, f64)>,
    speed: f64,
    invert_y: bool,
    look_scale: f64,
    /// The look scale the title has now, and models for it.
    scale_now: f64,
    foot: LookModel,
    aim: LookModel,
    sender: LookSender,
    actions: Actions,
    vehicle: bool,
    menu: bool,
    in_world_since: Option<f64>,
    next_patch_check: f64,
    /// The look-speed hook was tried (once).
    hooked: bool,
    said: Vec<String>,
    next_state: f64,
    clipped: bool,
    /// Game frames counted, for the frame time.
    frames: (f64, u64),
    frame_s: f64,
}

static BRIDGE: LazyLock<Mutex<Bridge>> = LazyLock::new(|| {
    let look_scale = env_f64("VICTORY_MNK_LOOK_SCALE", 3.0).max(0.0);
    let speed = env_f64("VICTORY_MNK_SPEED", 16000.0).max(1.0);
    tracing::info!(speed, look_scale, "keyboard and mouse bridge (gta6-mnk-mod): the 0 key takes control");
    Mutex::new(Bridge {
        start: Instant::now(),
        held: Vec::new(),
        pulses: Vec::new(),
        speed,
        invert_y: std::env::var_os("VICTORY_MNK_INVERT_Y").is_some_and(|v| v == "1"),
        look_scale,
        scale_now: 1.0,
        foot: LookModel::new(ON_FOOT_CURVE, ON_FOOT_MAX_SPEEDS, 1.0),
        aim: LookModel::new(AIM_CURVE, AIM_MAX_SPEEDS, 1.0),
        sender: LookSender::default(),
        actions: Actions::default(),
        vehicle: false,
        menu: true,
        in_world_since: None,
        next_patch_check: 0.0,
        hooked: false,
        said: Vec::new(),
        next_state: 0.0,
        clipped: false,
        frames: (0.0, 0),
        frame_s: 1.0 / 30.0,
    })
});

/// Registers the title's window for raw mouse input; on the thread
/// that made it. Under Wine raw input follows focus only with no
/// target window and no flags (an input sink gets nothing).
pub(crate) fn register(hwnd: HWND) {
    if !enabled() || hwnd.is_null() {
        return;
    }
    WINDOW.store(hwnd as isize, Ordering::Relaxed);
    let device = RAWINPUTDEVICE { usUsagePage: 1, usUsage: 2, dwFlags: 0, hwndTarget: std::ptr::null_mut() };
    // SAFETY: one device description of the right size.
    let ok = unsafe { RegisterRawInputDevices(&device, 1, size_of::<RAWINPUTDEVICE>() as u32) } != 0;
    tracing::info!(ok, "raw mouse input registered for the title's window");
}

/// A `WM_INPUT` of the title's window: mouse motion and wheel.
pub(crate) fn on_input(lparam: isize) {
    if !enabled() {
        return;
    }
    let mut raw = std::mem::MaybeUninit::<RAWINPUT>::zeroed();
    let mut size = size_of::<RAWINPUT>() as u32;
    // SAFETY: room for one RAWINPUT; the handle is the message's.
    let got = unsafe {
        GetRawInputData(lparam as HRAWINPUT, RID_INPUT, raw.as_mut_ptr().cast(), &mut size, size_of::<RAWINPUTHEADER>() as u32)
    };
    if got == u32::MAX || got == 0 {
        return;
    }
    // SAFETY: filled by the system above.
    let raw = unsafe { raw.assume_init() };
    if raw.header.dwType != RIM_TYPEMOUSE {
        return;
    }
    // SAFETY: a mouse record, as the header says.
    let mouse = unsafe { raw.data.mouse };
    const MOUSE_MOVE_ABSOLUTE: u16 = 1;
    const RI_MOUSE_WHEEL: u16 = 0x0400;
    if mouse.usFlags as u16 & MOUSE_MOVE_ABSOLUTE == 0 {
        DX.fetch_add(i64::from(mouse.lLastX), Ordering::Relaxed);
        DY.fetch_add(i64::from(mouse.lLastY), Ordering::Relaxed);
    }
    // SAFETY: the button fields of the record.
    let (flags, data) = unsafe { (mouse.Anonymous.Anonymous.usButtonFlags, mouse.Anonymous.Anonymous.usButtonData) };
    if flags & RI_MOUSE_WHEEL != 0 {
        WHEEL.fetch_add(i64::from(data as i16), Ordering::Relaxed);
    }
}

/// Whether the bridge has control now: its pad is the reading.
pub(crate) fn taken() -> bool {
    enabled() && TAKEN.load(Ordering::Relaxed)
}

/// Whether the title's window shows no cursor now (`WM_SETCURSOR`).
pub(crate) fn hide_cursor() -> bool {
    enabled() && TAKEN.load(Ordering::Relaxed)
}

/// Keeps the cursor in the title's window while control is taken.
fn clip(on: bool) {
    let hwnd = WINDOW.load(Ordering::Relaxed) as HWND;
    // SAFETY: plain window queries; a null rectangle frees the cursor.
    unsafe {
        if !on || hwnd.is_null() {
            ClipCursor(std::ptr::null());
            return;
        }
        let mut rect = RECT::default();
        GetClientRect(hwnd, &mut rect);
        let mut corner = [POINT { x: rect.left, y: rect.top }, POINT { x: rect.right, y: rect.bottom }];
        for p in &mut corner {
            ClientToScreen(hwnd, p);
        }
        let screen = RECT { left: corner[0].x, top: corner[0].y, right: corner[1].x, bottom: corner[1].y };
        ClipCursor(&screen);
    }
}

fn mouse_buttons() -> Vec<u8> {
    [vk::LBUTTON, vk::RBUTTON, vk::MBUTTON, vk::XBUTTON1, vk::XBUTTON2]
        .into_iter()
        // SAFETY: plain queries.
        .filter(|&b| unsafe { GetAsyncKeyState(i32::from(b)) } < 0)
        .collect()
}

impl Bridge {
    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    /// The game's frame time: the camera's own `dt`, as the mod reads
    /// it; else from the frames the title begins.
    fn follow_frames(&mut self, now: f64) {
        if let Some(base) = crate::runtime::main_image()
            && let Some(dt) = read::<f32>(base + CAMERA_DT)
            && (1.0 / 240.0..=0.1).contains(&f64::from(dt))
        {
            self.frame_s = f64::from(dt);
            return;
        }
        let frames = victory_gpu::frames_begun();
        let (since, counted) = self.frames;
        if now - since >= 0.25 {
            if frames > counted && since > 0.0 {
                let frame_s = (now - since) / (frames - counted) as f64;
                if (1.0 / 240.0..=0.1).contains(&frame_s) {
                    self.frame_s = 0.5 * self.frame_s + 0.5 * frame_s;
                }
            }
            self.frames = (now, frames);
        }
    }

    /// Vehicle and menu from the title's actions; the look scale
    /// kept applied after `PATCH_SETTLE_S` of play.
    fn follow_title(&mut self, now: f64) {
        if now < self.next_state {
            return;
        }
        self.next_state = now + 0.05;
        let (Some(veh), Some(play)) = (self.actions.active(VEH_ACCELERATE), self.actions.active(MOVE_UP_ONLY)) else {
            self.in_world_since = None;
            return;
        };
        let vehicle = veh && play;
        if vehicle != self.vehicle {
            self.vehicle = vehicle;
            tracing::info!(vehicle, "keyboard and mouse: vehicle layout {}", if vehicle { "on" } else { "off" });
        }
        self.menu = !play;
        if self.menu {
            self.in_world_since = None;
            return;
        }
        let since = *self.in_world_since.get_or_insert(now);
        if now - since >= PATCH_SETTLE_S && now >= self.next_patch_check {
            self.next_patch_check = now + PATCH_CHECK_S;
            self.keep_look_scale();
            if !self.hooked
                && let Some(base) = crate::runtime::main_image()
            {
                self.hooked = true;
                hook_look_speed(base);
            }
        }
    }

    /// The look actions' scale, raised as the mod's look patch does;
    /// the models follow whatever scale the title has.
    fn keep_look_scale(&mut self) {
        let mut seen = None;
        for id in [LOOK_LR, LOOK_UD] {
            let Some(action) = self.actions.get(id) else {
                self.say_once(format!("look action {id:#x} not in the title's action table"));
                return;
            };
            let at = action + ACTION_SCALE_AT;
            let Some(scale) = read::<f32>(at) else {
                self.say_once(format!("look action {id:#x} at {action:#x}: scale unreadable"));
                return;
            };
            let want = self.look_scale as f32;
            let stock = (scale - 1.0).abs() < 1e-6;
            if want > 0.0 && stock && write_f32(at, want) {
                tracing::info!(action = format_args!("{id:#x}"), scale = want, "look scale raised (mod look patch)");
                seen = Some(want);
                continue;
            }
            if want > 0.0 && (scale - want).abs() > 1e-6 {
                self.say_once(format!("look action {id:#x} at {action:#x}: scale reads {scale}, left alone"));
            }
            seen = seen.or(Some(scale));
        }
        if let Some(scale) = seen.map(f64::from).filter(|s| (0.5..=16.0).contains(s))
            && (scale - self.scale_now).abs() > 1e-6
        {
            self.scale_now = scale;
            self.foot = LookModel::new(ON_FOOT_CURVE, ON_FOOT_MAX_SPEEDS, scale);
            self.aim = LookModel::new(AIM_CURVE, AIM_MAX_SPEEDS, scale);
            tracing::info!(scale, "look model follows the title's look scale");
        }
    }

    /// A warning, once per distinct text.
    fn say_once(&mut self, text: String) {
        if !self.said.contains(&text) {
            tracing::warn!("keyboard and mouse: {text}");
            self.said.push(text);
        }
    }

    fn spec(&self, key: u8) -> &'static [Spec] {
        if self.vehicle
            && let Some(s) = vehicle(key)
        {
            return s;
        }
        global(key)
    }

    /// Keys pressed since the last poll, and control taken or given back.
    fn edges(&mut self, held: &[u8]) {
        let pressed: Vec<u8> = held.iter().copied().filter(|k| !self.held.contains(k)).collect();
        for key in pressed {
            match key {
                TOGGLE_KEY => self.take(!TAKEN.load(Ordering::Relaxed)),
                vk::BACK if held.contains(&vk::LCONTROL) && held.contains(&vk::LMENU) => self.take(false),
                vk::OEM_4 | vk::OEM_6 => {
                    self.speed *= if key == vk::OEM_4 { SPEED_STEP } else { 1.0 / SPEED_STEP };
                    tracing::info!("keyboard and mouse: mouse speed VICTORY_MNK_SPEED={:.0}", self.speed);
                }
                _ => {}
            }
        }
        self.held = held.to_vec();
    }

    fn take(&mut self, on: bool) {
        TAKEN.store(on, Ordering::Relaxed);
        self.sender = LookSender::default();
        self.pulses.clear();
        DX.store(0, Ordering::Relaxed);
        DY.store(0, Ordering::Relaxed);
        WHEEL.store(0, Ordering::Relaxed);
        if !on {
            clip(false);
            self.clipped = false;
        }
        let mode = if self.vehicle { "vehicle" } else { "on foot" };
        tracing::info!(taken = on, mode, "keyboard and mouse control");
    }

    /// The pad for this poll, or `None` while control is not taken.
    fn pad(&mut self, keys: &[KeyState], focused: bool) -> Option<PadState> {
        let now = self.now();
        self.follow_frames(now);
        self.follow_title(now);
        let mut held: Vec<u8> = keys.iter().map(|k| k.virtual_key).collect();
        if focused {
            held.extend(mouse_buttons());
        }
        self.edges(&held);
        let (dx, dy, wheel) = (DX.swap(0, Ordering::Relaxed), DY.swap(0, Ordering::Relaxed), WHEEL.swap(0, Ordering::Relaxed));
        if !TAKEN.load(Ordering::Relaxed) {
            return None;
        }
        if focused != self.clipped {
            clip(focused);
            self.clipped = focused;
        }
        let aiming = held.contains(&vk::RBUTTON) && !self.vehicle;
        // The wheel zooms the scope, only while aiming.
        if wheel != 0 && held.contains(&vk::RBUTTON) {
            self.pulses.push((if wheel > 0 { UP } else { DOWN }, now + ZOOM_PULSE_S));
        }
        self.pulses.retain(|&(_, until)| until > now);
        let gentle = held.contains(&GENTLE);
        let mut pad = PadState::default();
        let (mut lx, mut ly, mut kx, mut ky) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for &key in &held {
            for spec in self.spec(key) {
                match *spec {
                    Spec::Button(bit) => pad.buttons |= bit,
                    Spec::LeftTrigger | Spec::RightTrigger => {
                        let soft = gentle && (key == b'W' || key == b'S');
                        let v = if soft { 128.0 / 255.0 } else { 1.0 };
                        let t = if matches!(spec, Spec::LeftTrigger) { &mut pad.left_trigger } else { &mut pad.right_trigger };
                        *t = t.max(v);
                    }
                    Spec::Left(x, y) => (lx, ly) = (lx + x, ly + y),
                    Spec::Right(x, y) => (kx, ky) = (kx + x, ky + y),
                }
            }
        }
        for &(bit, _) in &self.pulses {
            pad.buttons |= bit;
        }
        (lx, ly) = unit(lx, ly);
        if gentle {
            (lx, ly) = (lx * 0.5, ly * 0.5);
        }
        (pad.left_x, pad.left_y) = (lx, ly);
        let dy = if self.invert_y { -dy } else { dy };
        let deg_per_count = self.foot.max_rate() / self.speed;
        let model = if aiming { &self.aim } else { &self.foot };
        // The sender works right and down positive; the pad is up positive.
        let (rx, ry) = self.sender.step(now, dx as f64, dy as f64, deg_per_count, model, self.frame_s);
        (pad.right_x, pad.right_y) = (rx as f32, -ry as f32);
        let (kx, ky) = unit(kx, ky);
        if kx != 0.0 || ky != 0.0 {
            (pad.right_x, pad.right_y) = (kx, ky);
        }
        Some(pad)
    }
}

/// The pad keyboard and mouse make for this poll (`keys`: what the
/// keyboard holds now), or `None` while control is not taken.
pub(super) fn pad(keys: &[KeyState], focused: bool) -> Option<PadState> {
    if !enabled() {
        return None;
    }
    BRIDGE.lock().unwrap_or_else(|e| e.into_inner()).pad(keys, focused)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_look_model_inverts_its_own_rates() {
        for scale in [1.0, 3.0] {
            let model = LookModel::new(ON_FOOT_CURVE, ON_FOOT_MAX_SPEEDS, scale);
            for (h, p) in [(5.0f64, 0.0f64), (40.0, -12.0), (-120.0, 30.0), (300.0, 80.0)] {
                if h.abs() > model.max_rate() * scale {
                    continue;
                }
                let (fx, fy) = model.stick(h, p);
                let (rh, rp) = model.rate(fx, fy);
                assert!((rh - h).abs() < 0.05 * h.abs().max(1.0), "{scale} {h} {rh}");
                assert!((rp - p).abs() < 0.05 * p.abs().max(1.0), "{scale} {p} {rp}");
            }
        }
    }

    #[test]
    fn the_sender_shows_the_mean_rate_over_one_frame() {
        let model = LookModel::new(ON_FOOT_CURVE, ON_FOOT_MAX_SPEEDS, 1.0);
        let mut sender = LookSender::default();
        let frame = 1.0 / 30.0;
        let mut stick = (0.0, 0.0);
        for i in 0..100 {
            stick = sender.step(i as f64 * 0.002, 10.0, 0.0, 0.01, &model, frame);
        }
        let rate = model.rate(stick.0, stick.1).0;
        // 10 counts per 2 ms at 0.01 degrees a count: 50 degrees a second.
        assert!((rate - 50.0).abs() < 2.0, "{rate}");
        assert_eq!(sender.step(10.0, 0.0, 0.0, 0.01, &model, frame), (0.0, 0.0));
    }
}
