//! Presents shown at an even pace (`VICTORY_PRESENT_PACE=0`: as they come,
//! as before): one that is ready early is held back, by a thread of its own,
//! until the frames' mean time since the one before it has passed.
//!
//! Why. The title presents on an even beat, but its threads submit the next
//! frame's lists while a present stands, and how much of them lies ahead of
//! the present in the line of submissions alternates from frame to frame. The
//! host's present is called when the line reaches it, so it comes early after
//! little work and late after much. Driving in traffic on a Ryzen 7 9800X3D
//! with an RTX 4090 (release build of e1251c31 with this, 2560x1440, DLSS
//! Quality, no frame generation, 2026-12-01, run pp-ab-1, the phases with it
//! switched off): the title's presents 37.4 ms apart in the mean, the host's
//! 37.3 ms, but 76 % of the host's frames 10 ms or more from the one before,
//! 24.6 ms in the mean, the 95th hundredth 64.2 ms. (On a tree of two days
//! before, runs tbase-1 and tbase-2 of 2026-11-30: 30.6, 51.0, 28.2, 52.2 ms
//! on end, with 2,220, 11,850, 1,602, 12,372 draws between the presents.)
//! The slowest hundredth of the frames averaged 10.6 a second for that, not
//! for want of work done. A frame-rate cap does not help: it paces the
//! title, which is paced already. The console shows each frame at a refresh,
//! whenever its present was called.
//!
//! What it does. The frame's copy into the back buffer is recorded and sent
//! where it was, in the frame's place among the submissions; only the call
//! that shows it waits. The thread that serves the line goes on with the
//! next submissions meanwhile: nothing is taken from the frame rate. A
//! present that finds the one before it still held shows that one first, at
//! once, so at most one is ever held and the back buffers keep their turn.
//!
//! What it does not touch: a present with frame generation (Streamline's
//! reads the tagged depth and motion vectors when the present is called, and
//! later submissions would have written them; FidelityFX's swap chain
//! likewise), or through Streamline's swap chain at all; nor a present
//! handed to the thread of `present_aside` (`VICTORY_PRESENT_ASIDE`,
//! `VICTORY_PRESENT_QUEUE`, with `VICTORY_PACE` its own pace by refreshes).
//! Those are shown as they come.
//!
//! What it gave (the same PC and drive, on and off every 12 s of one run,
//! eleven phases of each, some 3,300 frames a side; run pp-ab-1): frames
//! 10 ms or more from the one before in 16 % against 76 %, 5.1 against
//! 24.6 ms from one frame to the next in the mean, the 95th hundredth 46.7
//! against 64.2 ms, the slowest hundredth 13.6 against 10.6 frames a second;
//! the mean 37.5 against 37.3 ms, which the phases' own scatter covers. With
//! the camera swung round six times in the drive (run pp-ab-2): 20 % against
//! 74 %, the 95th hundredth 52.9 against 67.0 ms, the slowest hundredth 12.0
//! against 10.0 frames a second, the mean 40.1 against 39.8 ms. Four presents
//! in five were held, 11 to 15 ms each.
//!
//! What it costs: a frame held is shown up to three fifths of a frame later
//! than it could have been, every other frame in the alternation above.

use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESENT_PACE").is_none_or(|v| v != "0"))
}

/// A longer time between two presents is no frame (a load, a pause).
const NO_FRAME_NS: f64 = 250e6;
/// Presents the mean time between them is smoothed over.
const SMOOTH: f64 = 8.0;
/// The share of the mean that must have passed since the last one shown: a
/// little under all of it, so that what is held never adds up.
const SHARE: f64 = 0.97;
/// The most a present is held, as a share of the mean.
const HOLD_MOST: f64 = 0.6;
/// Less than this is not worth a thread's waking.
const LEAST_NS: f64 = 1e6;

/// How long a present that is ready now is held, in nanoseconds (0: shown
/// at once). `gap`: since the present before it was ready; `ago`: since one
/// was last shown; `mean`: the mean of the gaps, brought up to date here.
fn hold(mean: &mut f64, gap: Option<f64>, ago: Option<f64>) -> f64 {
    match gap {
        Some(gap) if gap > 0.0 && gap < NO_FRAME_NS => *mean = if *mean == 0.0 { gap } else { *mean + (gap - *mean) / SMOOTH },
        _ => {
            *mean = 0.0;
            return 0.0;
        }
    }
    let Some(ago) = ago else {
        return 0.0;
    };
    let hold = (*mean * SHARE - ago).min(*mean * HOLD_MOST);
    if hold < LEAST_NS { 0.0 } else { hold }
}

/// What a swap chain's presents keep for their pace.
#[derive(Default)]
pub(super) struct Pace {
    /// When the last present was ready, and when one was last shown.
    ready: Option<Instant>,
    shown: Option<Instant>,
    /// The mean time between presents being ready, in nanoseconds.
    mean: f64,
    /// The frame whose present is held, and when it is due.
    pub(super) held: Option<(u64, Instant)>,
    /// Since the last line: presents, those held, the time they were held
    /// in nanoseconds, and those shown early because the next one came.
    stats: [u64; 4],
    said: Option<Instant>,
}

impl Pace {
    /// A present is ready at `now`: when it is to be shown, if later.
    pub(super) fn ready(&mut self, now: Instant) -> Option<Instant> {
        let since = |at: Option<Instant>| at.map(|at| now.saturating_duration_since(at).as_nanos() as f64);
        let hold = hold(&mut self.mean, since(self.ready.replace(now)), since(self.shown));
        self.stats[0] += 1;
        (hold > 0.0).then(|| now + Duration::from_nanos(hold as u64))
    }

    /// `frame`'s present is held until `due`.
    pub(super) fn hold(&mut self, frame: u64, due: Instant, now: Instant) {
        self.held = Some((frame, due));
        self.stats[1] += 1;
        self.stats[2] += due.saturating_duration_since(now).as_nanos() as u64;
    }

    /// The held present, if there is one: shown now, `early` if the next
    /// one came before it was due.
    pub(super) fn take(&mut self, early: bool) -> Option<u64> {
        let (frame, _) = self.held.take()?;
        self.stats[3] += u64::from(early);
        Some(frame)
    }

    /// A present was called at `now`.
    pub(super) fn shown(&mut self, now: Instant) {
        self.shown = Some(now);
        let said = *self.said.get_or_insert(now);
        if now.saturating_duration_since(said) < Duration::from_secs(5) || self.stats[0] == 0 {
            return;
        }
        let [all, held, ns, early] = std::mem::take(&mut self.stats);
        self.said = Some(now);
        if held == 0 && !on() {
            return;
        }
        tracing::info!(
            "presents shown at an even pace (VICTORY_PRESENT_PACE=0: as they come) in the last 5 s: {held} of {all} held back, {:.1} ms each in the mean, \
             {early} of them shown when the next one came; the presents were ready {:.1} ms apart in the mean",
            if held == 0 { 0.0 } else { ns as f64 / held as f64 / 1e6 },
            self.mean / 1e6,
        );
    }
}

/// When the thread that shows held presents is to look, if it is.
static DUE: (Mutex<Option<Instant>>, Condvar) = (Mutex::new(None), Condvar::new());

/// The thread that shows held presents looks at `due`; `false` if there is
/// no such thread (the present is then shown at once, as without this).
pub(super) fn wake_at(due: Instant) -> bool {
    static STARTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let started = *STARTED.get_or_init(|| std::thread::Builder::new().name("victory-pace".into()).spawn(serve).is_ok());
    if started {
        *DUE.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(due);
        DUE.1.notify_one();
    }
    started
}

/// Shows each held present when it is due, for as long as the process runs.
fn serve() {
    let (lock, moved) = &DUE;
    loop {
        let due = {
            let mut due = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match due.take() {
                    Some(due) => break due,
                    None => due = moved.wait(due).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        // (`sleep`, not the condition's time-out: it wakes within half a
        // millisecond, the other at the system timer's next tick.)
        let wait = due.saturating_duration_since(Instant::now());
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        // Held again meanwhile, for later (the one this was for was shown
        // when the next came): looked at again then.
        if let Some(later) = super::host().and_then(Host::show_held) {
            let mut due = lock.lock().unwrap_or_else(|e| e.into_inner());
            if due.is_none() {
                *due = Some(later);
            }
        }
    }
}

use super::Host;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_held_without_a_mean_or_after_a_pause() {
        let ms = 1e6;
        let mut mean = 0.0;
        // The first present, and the first after it: shown as they come.
        assert_eq!(hold(&mut mean, None, None), 0.0);
        assert_eq!(hold(&mut mean, Some(30.0 * ms), None), 0.0);
        assert_eq!(mean, 30.0 * ms);
        // A pause forgets the mean.
        assert_eq!(hold(&mut mean, Some(400.0 * ms), Some(400.0 * ms)), 0.0);
        assert_eq!(mean, 0.0);
    }

    #[test]
    fn an_early_present_is_held_and_a_late_one_is_not() {
        let ms = 1e6;
        let mut mean = 40.0 * ms;
        // Ready 20 ms after the last was shown: held to 97 % of the mean.
        let held = hold(&mut mean, Some(40.0 * ms), Some(20.0 * ms));
        assert!((held - 18.8 * ms).abs() < 0.01 * ms, "{held}");
        // Ready when the mean has passed: at once. Just short of it: at once too.
        assert_eq!(hold(&mut mean, Some(40.0 * ms), Some(41.0 * ms)), 0.0);
        assert_eq!(hold(&mut mean, Some(40.0 * ms), Some(38.5 * ms)), 0.0);
        // Never longer than three fifths of the mean.
        assert_eq!(hold(&mut mean, Some(40.0 * ms), Some(2.0 * ms)), 24.0 * ms);
    }

    /// Presents ready 25 and 50 ms apart in turn are shown some 37 ms apart,
    /// and none later than three fifths of a frame after it was ready.
    #[test]
    fn frames_ready_in_turn_early_and_late_are_shown_evenly() {
        let ms = 1e6;
        let (mut mean, mut now, mut ready, mut shown) = (0.0, 0.0, None::<f64>, None::<f64>);
        let mut gaps = Vec::new();
        for n in 0..200 {
            now += if n % 2 == 0 { 25.0 * ms } else { 50.0 * ms };
            let held = hold(&mut mean, ready.map(|at| now - at), shown.map(|at| now - at));
            ready = Some(now);
            // (Of the mean as it stands, which swings a little about 37.5 ms.)
            assert!(held <= 0.6 * mean + 1.0, "{held} {mean}");
            let at = now + held;
            if let Some(before) = shown
                && n >= 40
            {
                gaps.push(at - before);
            }
            shown = Some(at);
        }
        let (least, most) = gaps.iter().fold((f64::MAX, 0.0f64), |(lo, hi), &g| (lo.min(g), hi.max(g)));
        assert!(least > 35.0 * ms && most < 40.0 * ms, "{least} {most}");
    }
}
