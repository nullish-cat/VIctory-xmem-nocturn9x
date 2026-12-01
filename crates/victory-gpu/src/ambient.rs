//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `VICTORY_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `VICTORY_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Shades the probes whose light the air reads (`CS_ShadeAlpha_`, ScarlettPort#843).
    AirProbes,
    /// Fallback air-probe shader (`CS_GatherAndShadeAlpha_Fallback`), logged once.
    AirProbesFallback,
    Miss,
    ScreenHits,
    /// Clamps opaque temporal reflection history (`CS_UpdateHistory`).
    Reflected,
    /// Clamps see-through/glass sky-probe reflections (`CS_DeferredFallbacksAlpha_SkyProbe`).
    ReflectedAlpha,
    /// Clamps named reflection resolves (`VICTORY_AMBIENT_REFLECT_IN`, e.g.
    /// `CS_TemporalResolve2_Opaque,CS_TemporalResolve1_Alpha` for indoor glasses/eyes).
    ReflectedIn,
}

fn reflect_in() -> &'static [String] {
    static SET: OnceLock<Vec<String>> = OnceLock::new();
    SET.get_or_init(|| {
        let text = std::env::var("VICTORY_AMBIENT_REFLECT_IN")
            .unwrap_or_else(|_| "CS_TemporalResolve2_Opaque,CS_TemporalResolve1_Alpha".into());
        let names: Vec<String> = text
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .collect();
        if !names.is_empty() && reflect_cap() > 0.0 && set() != Set::Off {
            tracing::info!(
                cap = reflect_cap(),
                count = names.len(),
                "named reflection resolves clamped (VICTORY_AMBIENT_REFLECT_IN)"
            );
        }
        names
    })
}

fn blue_filter() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_BLUE_FILTER").is_none_or(|v| v != "0"))
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    let variant = |name: &[u8]| {
        container.windows(name.len() + 9).any(|w| {
            w.starts_with(name)
                && w[name.len()..name.len() + 8]
                    .iter()
                    .all(u8::is_ascii_hexdigit)
                && w[name.len() + 8] == b'_'
        })
    };
    if variant(b"CS_RayMiss_") {
        Some(Role::Miss)
    } else if variant(b"CS_ResolveScreenSpace_") {
        Some(Role::ScreenHits)
    } else if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if has(b"CS_ShadeAlpha_") {
        Some(Role::AirProbes)
    } else if has(b"CS_GatherAndShadeAlpha_Fallback") {
        Some(Role::AirProbesFallback)
    } else if has(b"CS_DeferredFallbacksAlpha_SkyProbe") {
        Some(Role::ReflectedAlpha)
    } else if has(b"CS_UpdateHistory") {
        Some(Role::Reflected)
    } else if reflect_in().iter().any(|name| has(name.as_bytes())) {
        Some(Role::ReflectedIn)
    } else {
        None
    }
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where the light of the air's probes is (3D R11G11B10 volume, ScarlettPort#843).
pub(crate) const AIR_PROBES: (u8, u32) = (1, 96);
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
/// Where the miss program reads the title's small map of its sky (32x32
/// RGBA16F, absolute units) and the 16 bytes whose first float takes the
/// light's units to those (used by `VICTORY_AMBIENT=sky:<share>`).
pub(crate) const MISS_SKY: (u8, u32) = (0, 536);
pub(crate) const MISS_UNEXPOSE: (u8, u32) = (0, 176);
pub(crate) const HIT_LIGHT: (u8, u32) = (1, 128);
pub(crate) const HIT_DEPTH: (u8, u32) = (0, 448);
pub(crate) const REFLECTIONS: (u8, u32) = (1, 40);
pub(crate) const REFLECTIONS_ALPHA: (u8, u32) = (1, 48);
/// Candidate UAV slots for `VICTORY_AMBIENT_REFLECT_IN` programs
/// (`CS_TemporalResolve2_Opaque` at `(1, 128)`, `CS_TemporalResolve1_Alpha` at `(1, 136)`).
pub(crate) const REFLECTIONS_IN: [(u8, u32); 4] = [(1, 128), (1, 136), (1, 40), (1, 48)];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
    Sky(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| {
        t.trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
    };
    if let Some(share) = set.strip_prefix("sky:") {
        return number(share).map_or(Set::Off, Set::Sky);
    }
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

/// Whether the diffuse stand-in takes its level from the title's own sky map
/// (`VICTORY_AMBIENT=sky:<share>`), independent of camera angle.
pub(crate) fn sky_asked() -> bool {
    matches!(set(), Set::Sky(_))
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| {
        match parse(&std::env::var("VICTORY_AMBIENT").unwrap_or_else(|_| "0.8".into())) {
            // With the band asked for and no share, the band's level.
            Set::Off => rt_band().map_or(Set::Off, |b| Set::Estimate(b.level)),
            set => set,
        }
    })
}

/// With ray tracing (`VICTORY_AMBIENT_RT=<least>,<most>[,<level>]`; unset:
/// off, the title's own light whenever the builder runs): the diffuse light
/// the title's resolve leaves is kept between `least` and `most` times the
/// estimate (level: the share of the estimate when `VICTORY_AMBIENT` is not
/// set, 0.8). The title's traced light flickers and goes black indoors while
/// the structures its rays walk are partly wrong (reports/RT-FLICKER.md): its
/// detail stays inside the band, its swings and black rooms do not.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Band {
    least: f32,
    most: f32,
    level: f32,
}

pub(crate) fn rt_band() -> Option<Band> {
    static SET: OnceLock<Option<Band>> = OnceLock::new();
    *SET.get_or_init(|| {
        let asked = std::env::var("VICTORY_AMBIENT_RT").ok();
        let band = parse_band(&asked?)?;
        tracing::info!(
            least = band.least,
            most = band.most,
            level = band.level,
            "the stand-in keeps the traced indirect light in a band (VICTORY_AMBIENT_RT)"
        );
        Some(band)
    })
}

fn parse_band(set: &str) -> Option<Band> {
    if set.trim() == "0" {
        return None;
    }
    let mut parts = set.split(',').map(|p| {
        p.trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
    });
    let least = parts.next().flatten()?;
    let most = parts.next().flatten().unwrap_or(4.0).max(least).max(1e-3);
    let level = parts.next().flatten().filter(|v| *v > 0.0).unwrap_or(0.8);
    Some(Band { least, most, level })
}

/// Whether the stand-in is on: set, and the title's rays find nothing (or
/// the band is asked for with them).
pub(crate) fn on() -> bool {
    set() != Set::Off && (rt_band().is_some() || !crate::pipeline::builder_runs())
}

/// The title's leftover light is kept between these multiples of the
/// estimate: with rays, the band's; without, at least the estimate and at
/// most `VICTORY_AMBIENT_MOST` (default 4.0) times it.
fn bounds() -> (f32, f32) {
    static MOST: OnceLock<f32> = OnceLock::new();
    match rt_band() {
        Some(b) if crate::pipeline::builder_runs() => (b.least, b.most),
        _ => {
            let most = *MOST.get_or_init(|| {
                std::env::var("VICTORY_AMBIENT_MOST")
                    .ok()
                    .and_then(|v| v.trim().parse::<f32>().ok())
                    .filter(|v| v.is_finite() && *v >= 1.0)
                    .unwrap_or(2.2)
            });
            (1.0, most)
        }
    }
}

/// The most the air scatters, as a multiple of the light around
/// (`VICTORY_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_AIR").unwrap_or_else(|_| "1.5".into());
        set.trim()
            .parse()
            .ok()
            .filter(|v: &f32| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
    })
}

/// Maximum air-probe luminance without rays as a multiple of room light
/// (`VICTORY_AMBIENT_AIR_PROBES=<multiple>`, default 4.0; 0/off disables,
/// ScarlettPort#843).
fn air_probes() -> Option<f32> {
    static SET: OnceLock<Option<f32>> = OnceLock::new();
    *SET.get_or_init(|| {
        let text = std::env::var("VICTORY_AMBIENT_AIR_PROBES").unwrap_or_default();
        let s = text.trim();
        if s.is_empty() {
            return Some(4.0);
        }
        if ["off", "false", "no"].iter().any(|o| s.eq_ignore_ascii_case(o)) {
            return None;
        }
        s.parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .map_or(Some(4.0), |v| (v > 0.0).then_some(v))
    })
}

fn fallback_air_probes_seen() {
    static SAID: std::sync::Once = std::sync::Once::new();
    if SAID.is_completed() || air_probes().is_none() || crate::pipeline::builder_runs() {
        return;
    }
    SAID.call_once(|| {
        tracing::warn!(
            "air probes shaded by CS_GatherAndShadeAlpha_Fallback (VICTORY_AMBIENT_AIR_PROBES follows CS_ShadeAlpha only)"
        );
    });
}
fn reflect_cap() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_REFLECT").unwrap_or_else(|_| "1".into());
        set.trim()
            .parse()
            .ok()
            .filter(|v: &f32| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
    })
}

fn reflect_see_through() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("VICTORY_REFLECT_SEE_THROUGH").is_none_or(|v| v != "0"))
}

pub(crate) fn specular() -> Option<(f32, f32)> {
    static SET: OnceLock<Option<(f32, f32)>> = OnceLock::new();
    if crate::pipeline::builder_runs() {
        return None;
    }
    *SET.get_or_init(|| {
        let value = std::env::var("VICTORY_AMBIENT_SPECULAR").unwrap_or_else(|_| "0.8,0.0".into());
        let mut parts = value
            .split(',')
            .map(|v| v.trim().parse::<f32>().ok().filter(|v| v.is_finite()));
        Some((
            parts.next().flatten().filter(|v| *v > 0.0)?,
            parts.next().flatten().unwrap_or(0.0).clamp(0.0, 1.0),
        ))
    })
}

pub(crate) fn specular_on() -> bool {
    specular().is_some()
}

/// Whether screen points have been gathered at least once (`crate::mirror`).
static GATHERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For mirror views (`crate::mirror`): room cells/points buffers, active ambient
/// settings, and whether screen points were gathered (MiniVI#273).
pub(crate) fn around() -> Option<(&'static ID3D12Resource, &'static ID3D12Resource, f32, f32, bool)> {
    let (level, constant) = match set() {
        Set::Off => return None,
        Set::Estimate(level) => (level, 0.0),
        Set::Constant(level) => (0.0, level),
        Set::Sky(_) => (floor(), 0.0),
    };
    let gathered = GATHERED.load(std::sync::atomic::Ordering::Relaxed);
    if constant == 0.0 && !KEPT.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let pass = pass()?;
    Some((&pass.cells, &pass.points, level, constant, gathered))
}

/// How the slow mean of the light around follows the frames
/// (`VICTORY_AMBIENT_SETTLE=<time constant in ms>[,<jump factor>[,<fresh
/// seconds>]]`; unset: 250,3; 0: 0.04 of the way a frame, as before, which is 25
/// frames: 0.8 s at the console's 30 frames a second, 2-4 s at 7-13). Set,
/// it is the same share of the way a second whatever the frame rate, and a
/// change by more than the jump factor (default 3; 0: none) is taken at
/// once. Fresh seconds (default 0: none): for that long after such a jump
/// the light the title's own resolve left is bounded by the estimate, not
/// four times it, rising back to four times by the end.
#[derive(Clone, Copy)]
struct Settle {
    ms: f32,
    jump: f32,
    fresh: f32,
}

fn settle() -> Option<Settle> {
    static SET: OnceLock<Option<Settle>> = OnceLock::new();
    *SET.get_or_init(|| {
        // Default on (250 ms, jump factor 3: reports/LIGHT-POPIN.md); `0`
        // gives the old 0.04 of the way a frame.
        let set = std::env::var("VICTORY_AMBIENT_SETTLE").unwrap_or_else(|_| "250,3".to_owned());
        let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok());
        let ms = parts
            .next()
            .flatten()
            .filter(|v| v.is_finite() && *v > 0.0)?;
        let jump = parts
            .next()
            .flatten()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(3.0);
        let fresh = parts
            .next()
            .flatten()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        tracing::info!(
            ms,
            jump,
            fresh,
            "the stand-in's mean of the light around settles by the clock (VICTORY_AMBIENT_SETTLE)"
        );
        Some(Settle { ms, jump, fresh })
    })
}

/// The share of the way the slow mean goes at this frame's keeping
/// ([`Role::Radiance`]; the other passes do not read it).
fn follow(role: Role) -> f32 {
    match settle() {
        Some(settle) if role == Role::Radiance => 1.0 - (-frame_ms(role) / settle.ms).exp(),
        _ => 0.04,
    }
}

/// Milliseconds since the last keeping ([`Role::Radiance`], once a frame);
/// the first, and after a pause of over a second, as a frame of 30. Other
/// roles: the last answer.
fn frame_ms(role: Role) -> f32 {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static DT: AtomicU32 = AtomicU32::new(0x4204_0000); // 33.0
    if role != Role::Radiance {
        return f32::from_bits(DT.load(Relaxed));
    }
    // (Asked twice in a keeping: the words and the share.)
    static ASKED: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if ASKED.swap(now, Relaxed) == now {
        return f32::from_bits(DT.load(Relaxed));
    }
    let last = LAST.swap(now, Relaxed);
    let dt = match now.saturating_sub(last) {
        0 => 1.0,
        dt if last == 0 || dt > 1000 => 33.0,
        dt => dt as f32,
    };
    DT.store(dt.to_bits(), Relaxed);
    dt
}

fn filter() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_FILTER").unwrap_or_default();
        let v = set
            .trim()
            .parse()
            .ok()
            .filter(|v: &f32| v.is_finite() && *v >= 0.0)
            .unwrap_or(2.0);
        tracing::info!(
            filter = v,
            "probe colours taken as garbage (VICTORY_AMBIENT_FILTER)"
        );
        v
    })
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

/// `VICTORY_AMBIENT_FLOOR=<level>` (unset or `0`: none): with `sky:`, the
/// minimum diffuse ambient level in the title's light units so night scenes
/// and unlit interiors do not crush to pure black.
fn floor() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        parse_floor(&std::env::var("VICTORY_AMBIENT_FLOOR").unwrap_or_default())
    })
}

fn parse_floor(set: &str) -> f32 {
    set.trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=17, b0), DescriptorTable(SRV(t0, flags=DESCRIPTORS_VOLATILE)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), UAV(u3), DescriptorTable(SRV(t1, flags=DESCRIPTORS_VOLATILE)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define SKY_AT (2 * CELLS + 1)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; uint probe;
    float jump; float fresh; float dt; float least;
    float filter;
};
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are.
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
// For the light probe (`crate::lightprobe`): sampled pixels, and the sums of
// what the title's resolve left, what was found and what was written.
RWByteAddressBuffer stats : register(u3);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but not for everything.
        sum += c / max(1.0, dot(c, LUMA) / 20.0);
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    // (`jump` > 0: a change of more than that factor either way is
    // followed at once, as a new room is.)
    float a = max(dot(now, LUMA), 1e-5), b = max(dot(was.rgb, LUMA), 1e-5);
    bool jumped = jump > 0.0 && max(a / b, b / a) > jump;
    // Its fourth part: seconds since the light around last jumped (from
    // 0.001; 0: nothing kept yet).
    float age = was.a > 0.0 && !jumped ? was.a + dt : 0.001;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, jumped ? 1.0 : follow) : now, age);
}
#endif

#ifdef SKYLIGHT
#if defined(SKY_CUBE)
TextureCube<float4> sky_map : register(t1);
SamplerState smooth : register(s0);
#elif defined(SKY_ARRAY)
Texture2DArray<float4> sky_map : register(t1);
#else
Texture2D<float4> sky_map : register(t1);
#endif
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void sky_light() {
    float3 sum = 0;
    float n = 0;
#if defined(SKY_CUBE)
    for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        if (x == 0 && y == 0 && z == 0) continue;
        float3 c = sky_map.SampleLevel(smooth, normalize(float3(x, y, z)), 2.0).rgb;
        if (any(isnan(c)) || any(isinf(c))) continue;
        sum += max(c, 0.0);
        n += 1.0;
    }
#else
    uint w, h;
#if defined(SKY_ARRAY)
    uint layers;
    sky_map.GetDimensions(w, h, layers);
#else
    sky_map.GetDimensions(w, h);
#endif
    w = min(w, 64u);
    h = min(h, 64u);
    for (uint y = 0; y < h; y++) for (uint x = 0; x < w; x++) {
#if defined(SKY_ARRAY)
        float3 c = sky_map.Load(int4(x, y, 0, 0)).rgb;
#else
        float3 c = sky_map.Load(int3(x, y, 0)).rgb;
#endif
        if (any(isnan(c)) || any(isinf(c))) continue;
        sum += max(c, 0.0);
        n += 1.0;
    }
#endif
    if (n < 1.0 || !(air > 0.0)) return;
    float3 now = sum / n / air;
    float4 was = cells[SKY_AT];
    cells[SKY_AT] = float4(was.a > 0.0 ? lerp(was.rgb, now, 0.1) : now, 1.0);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is). In dark interiors
// near-field air must not exceed local surface luminance (MiniVI#263).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float seen_luma = max(dot(seen_there, LUMA), 0.0);
    float cells_luma = max(dot(cells[CELLS].rgb, LUMA), 0.0);
    float room = min(cells_luma, seen_luma);
    float far = float(at.z) / float(d);
    float cap = air * lerp(room, seen_luma, far);
    float3 c = scattered[at];
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
// Source cap on CS_ShadeAlpha_'s air probe volume without rays (ScarlettPort#843).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_probes(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float cap = air * max(dot(cells[CELLS].rgb, LUMA), 0.0);
    float3 c = scattered[at];
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#if defined(RAISE) || defined(RAISE_OUTLIERS) || defined(HOLD)
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
#endif

bool is_garbage_probe(float3 c) {
    // Reject magenta, neon-green, and (when FILTER_BLUE=1) excess blue probe noise.
    if (filter <= 0.5) return false;
    if (c.g < 0.5 * min(c.r, c.b) && max(c.r, c.b) > 0.02) return true;
    if (c.g > 1.8 * max(c.r, c.b) && c.g > 0.05) return true;
#if FILTER_BLUE
    if (filter > 1.5 && c.b > 2.5 * c.g && c.b > c.r && c.b > 0.02) return true;
#endif
    return false;
}

#ifdef HOLD
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    light.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 around = cells[CELLS].rgb;
    if (constant < 0.0) {
        float4 s = cells[SKY_AT];
        float3 sky = s.a > 0.0 ? s.rgb : float3(17.0, 17.0, 17.0);
        sky = (any(isnan(sky)) || any(isinf(sky))) ? 0.0 : max(sky, 0.0);
        float3 toned = lerp(sky, float3(1.0, 0.98, 0.94) * dot(sky, LUMA), 0.65);
        float lum = dot(toned, LUMA);
        float3 least_col = lum > 1e-6 ? toned / lum : float3(0.85, 0.9, 1.15);
        float3 own = max(toned * -constant, least_col * level);
        if (dot(own, LUMA) > dot(around, LUMA)) around = own;
    }
    float cap = max(air * dot(around, LUMA), 1e-6);
    float3 c = unpack(light[at.xy]);
    c = (any(isnan(c)) || any(isinf(c))) ? 0.0 : max(c, 0.0);
    if (is_garbage_probe(c)) c = 0.0;
    float cmax = max(c.r, max(c.g, c.b));
    float cmin = min(c.r, min(c.g, c.b));
    if (cmax > 6.0 * cap && cmin < 0.05 * cmax) c = 0.0;
    float has = max(dot(c, LUMA), 0.0);
    light[at.xy] = pack(c / (1.0 + has / cap));
}
#endif

#ifdef HOLDF
RWTexture2D<float3> reflected_f : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold_f(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected_f.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 around = cells[CELLS].rgb;
    if (constant < 0.0) {
        float4 s = cells[SKY_AT];
        float3 sky = s.a > 0.0 ? s.rgb : float3(17.0, 17.0, 17.0);
        sky = (any(isnan(sky)) || any(isinf(sky))) ? 0.0 : max(sky, 0.0);
        float3 toned = lerp(sky, float3(1.0, 0.98, 0.94) * dot(sky, LUMA), 0.65);
        float lum = dot(toned, LUMA);
        float3 least_col = lum > 1e-6 ? toned / lum : float3(0.85, 0.9, 1.15);
        float3 own = max(toned * -constant, least_col * level);
        if (dot(own, LUMA) > dot(around, LUMA)) around = own;
    }
    float cap = max(air * dot(around, LUMA), 1e-6);
    float3 c = reflected_f[at.xy];
    c = (any(isnan(c)) || any(isinf(c))) ? 0.0 : max(c, 0.0);
    if (is_garbage_probe(c)) c = 0.0;
    float cmax = max(c.r, max(c.g, c.b));
    float cmin = min(c.r, min(c.g, c.b));
    if (cmax > 6.0 * cap && cmin < 0.05 * cmax) c = 0.0;
    float has = max(dot(c, LUMA), 0.0);
    reflected_f[at.xy] = c / (1.0 + has / cap);
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float2 size = float2(width, height);
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen(p, size);
    if (c.z >= 999.0) return;
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / sum;
    found = clamp(found, 0.1 * all, 3.0 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level;
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    // Cap specular firefly bursts from bright sun/lamp glints.
    float f_luma = dot(found, LUMA);
    if (f_luma > 16.0) found *= 16.0 / f_luma;
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    // Reject uninitialized/corrupted magenta, green, or electric-blue reflection probes.
    if (is_garbage_probe(was)) was = 0.0;
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#if defined(RAISE) || defined(RAISE_OUTLIERS)
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    if (constant < 0.0) {
        float4 s = cells[SKY_AT];
        float3 sky = s.a > 0.0 ? s.rgb : float3(17.0, 17.0, 17.0);
        sky = (any(isnan(sky)) || any(isinf(sky))) ? 0.0 : max(sky, 0.0);
        float3 toned = lerp(sky, float3(1.0, 0.98, 0.94) * dot(sky, LUMA), 0.65);
        float lum = dot(toned, LUMA);
        float3 least_col = lum > 1e-6 ? toned / lum : float3(0.85, 0.9, 1.15);
        light[p] = pack(max(toned * -constant, least_col * level) * open);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * open;
    found = ((asuint(found) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(found, 0.0);
    float3 was = unpack(light[p]);
    was = ((asuint(was) & 0x7f800000u) == 0x7f800000u) ? 0.0 : max(was, 0.0);
    // Filter magenta, green, or electric-blue garbage probes left by uninitialized/corrupted memory on AMD.
    if (is_garbage_probe(was)) was = 0.0;
    float left = dot(was, LUMA);
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    // For `fresh` seconds after the light around jumped (a new room) the
    // title's leftover counts for no more than the estimate, then up to
    // `most` times it again: its history holds the place before.
    float bound = fresh > 0.0 ? lerp(1.0, most, saturate(cells[CELLS].a / fresh)) : most;
    float top = max(dot(found, LUMA) * bound, 1e-6);
    float has = dot(was, LUMA);
#ifdef RAISE_OUTLIERS
    float predicted = max(dot(found, LUMA), 1e-6);
    float dim = 1.0 - smoothstep(0.06, 0.18, predicted);
    float reject = dim * smoothstep(2.0, 5.0, has / predicted);
    float capScale = min(1.0, top / max(has, 1e-6));
    was = lerp(was, min(was, found / capScale), reject);
#endif
    was *= min(1.0, top / max(has, 1e-6));
    float3 written = max(was, found * least);
    light[p] = pack(written);
    if (probe != 0 && (at.x & 15) == 0 && (at.y & 15) == 0) {
        uint ignored;
        stats.InterlockedAdd(0, 1, ignored);
        stats.InterlockedAdd(4, uint(min(left, 1000.0) * 256.0), ignored);
        stats.InterlockedAdd(8, uint(min(dot(found, LUMA), 1000.0) * 256.0), ignored);
        stats.InterlockedAdd(12, uint(min(dot(written, LUMA), 1000.0) * 256.0), ignored);
    }
}
#endif
"#;

/// Bytes of the cells' buffer and of the points'.
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 2) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;
/// Where the slow mean is among the cells (float4s).
pub(crate) const CELLS_AT: u32 = CELLS as u32;

struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    raise_outliers: Option<ID3D12PipelineState>,
    air: ID3D12PipelineState,
    probes: ID3D12PipelineState,
    hold: ID3D12PipelineState,
    hold_f: ID3D12PipelineState,
    reflection: Option<ID3D12PipelineState>,
    /// For a 2D texture, 2D array, and cube sky map (`VICTORY_AMBIENT=sky:`).
    sky: [Option<ID3D12PipelineState>; 3],
    cells: ID3D12Resource,
    points: ID3D12Resource,
    stats: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(
    device: &ID3D12Device,
    buffer: impl Fn(u64) -> Option<ID3D12Resource>,
) -> windows::core::Result<Pass> {
    let filter_blue = u32::from(blue_filter());
    if filter_blue != 0 {
        tracing::info!(
            "diffuse & reflection probe blue filter enabled (VICTORY_AMBIENT_BLUE_FILTER=1)"
        );
    }
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(
            &format!("#define {part}\n#define FILTER_BLUE {filter_blue}\n{SOURCE}"),
            entry,
            s!("cs_5_1"),
        )?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let raise_outliers = if std::env::var_os("VICTORY_AMBIENT_PROBE_OUTLIERS")
        .is_some_and(|v| v == "1")
    {
        pipeline("RAISE_OUTLIERS", s!("raise"))
            .inspect_err(|e| tracing::warn!(%e, "could not build diffuse probe outlier filter"))
            .ok()
    } else {
        None
    };
    let air = pipeline("AIR", s!("clear_air"))?;
    let probes = pipeline("AIR", s!("clear_probes"))?;
    let hold = pipeline("HOLD", s!("hold"))?;
    let hold_f = pipeline("HOLDF", s!("hold_f"))?;
    let reflection = specular().and_then(|_| {
        pipeline("REFLECT", s!("reflect_light"))
            .inspect_err(|e| tracing::warn!(error = %e, "no ambient reflection pass"))
            .ok()
    });
    let sky = [
        "SKYLIGHT",
        "SKYLIGHT\n#define SKY_ARRAY",
        "SKYLIGHT\n#define SKY_CUBE",
    ]
    .map(|part| {
        pipeline(part, s!("sky_light"))
            .inspect_err(|e| {
                tracing::warn!(
                    error = %e,
                    part,
                    "the sky's light is not read: sky: gives its noon level"
                )
            })
            .ok()
    });
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        raise_outliers,
        air,
        probes,
        hold,
        hold_f,
        reflection,
        sky,
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
        stats: made(256)?,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

/// The probe's sums and the cells (with the slow mean), once the passes are
/// made and the stand-in is on.
pub(crate) fn probe_buffers() -> Option<(ID3D12Resource, ID3D12Resource)> {
    if !on() {
        return None;
    }
    pass().map(|p| (p.stats.clone(), p.cells.clone()))
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    pub(crate) depth_size: [u32; 2],
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    use std::sync::atomic::Ordering;
    if role == Role::AirProbesFallback {
        fallback_air_probes_seen();
        return false;
    }
    let Some(pass) = pass() else { return false };
    let (level, constant) = if role == Role::Miss {
        let Some(settings) = specular() else {
            return false;
        };
        settings
    } else {
        match set() {
            Set::Off => return false,
            Set::Estimate(level) => (level, 0.0f32),
            Set::Constant(level) => (0.0, level),
            Set::Sky(share) => (floor(), -share),
        }
    };
    if role != Role::Radiance
        && (constant == 0.0 || matches!(role, Role::Miss | Role::Air | Role::AirProbes))
        && !KEPT.load(Ordering::Relaxed)
    {
        return false;
    }
    if role == Role::Air && (constant > 0.0 || air() == 0.0) {
        return false;
    }
    let probes_cap = if role == Role::AirProbes {
        if crate::pipeline::builder_runs() || constant > 0.0 {
            return false;
        }
        match air_probes() {
            Some(most) => most,
            None => return false,
        }
    } else {
        0.0
    };
    if matches!(role, Role::Reflected | Role::ReflectedIn)
        && (constant > 0.0 || reflect_cap() == 0.0)
    {
        return false;
    }
    if role == Role::ReflectedAlpha
        && (constant > 0.0 || reflect_cap() == 0.0 || !reflect_see_through())
    {
        return false;
    }
    let surface = match role {
        Role::Miss => match &pass.reflection {
            Some(p) => p,
            None => return false,
        },
        Role::Reflected | Role::ReflectedIn => &pass.hold,
        Role::ReflectedAlpha => &pass.hold_f,
        Role::Resolve if !crate::pipeline::builder_runs() => {
            pass.raise_outliers.as_ref().unwrap_or(&pass.raise)
        }
        _ => &pass.raise,
    };
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let bit = 1 << role as u32;
        if *said & bit == 0 {
            *said |= bit;
            tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    list.keep(&pass.stats);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 17];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = follow(role).to_bits();
    let (least, most) = bounds();
    words[9] = most.to_bits();
    words[15] = least.to_bits();
    let cap_val = match role {
        Role::Reflected | Role::ReflectedAlpha | Role::ReflectedIn => reflect_cap(),
        Role::AirProbes => probes_cap,
        _ => air(),
    };
    words[10] = cap_val.to_bits();
    words[11] = u32::from(crate::lightprobe::on());
    words[12] = settle().map_or(0.0, |s| s.jump).to_bits();
    words[13] = settle().map_or(0.0, |s| s.fresh).to_bits();
    words[14] = (frame_ms(role) / 1000.0).to_bits();
    words[16] = filter().to_bits();
    let l = &list.list;
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 17, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.depth);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(5, pass.stats.GetGPUVirtualAddress());
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                KEPT.store(true, Ordering::Relaxed);
            }
            Role::Miss => {
                run(&pass.place, 8, 9, 1);
                run(&pass.gather, 20, 45, 1);
                run(
                    surface,
                    views.size[0].div_ceil(8),
                    views.size[1].div_ceil(8),
                    1,
                );
            }
            Role::ScreenHits => unreachable!(),
            Role::Air => run(
                &pass.air,
                views.size[0].div_ceil(8),
                views.size[1].div_ceil(8),
                views.slices.div_ceil(2),
            ),
            Role::AirProbes => run(
                &pass.probes,
                views.size[0].div_ceil(8),
                views.size[1].div_ceil(8),
                views.slices.div_ceil(2),
            ),
            Role::AirProbesFallback => {}
            Role::Reflected | Role::ReflectedAlpha | Role::ReflectedIn => run(
                surface,
                views.size[0].div_ceil(8),
                views.size[1].div_ceil(8),
                1,
            ),
            Role::Resolve => {
                if constant <= 0.0 {
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, 20, 45, 1);
                    GATHERED.store(true, Ordering::Relaxed);
                }
                run(
                    surface,
                    views.size[0].div_ceil(8),
                    views.size[1].div_ceil(8),
                    1,
                );
            }
        }
    }
    true
}

/// Reads the title's 32x32 sky map for `VICTORY_AMBIENT=sky:<share>` while
/// the miss program's tables are bound (`kind`: 0 = 2D, 1 = 2DArray, 2 = Cube).
pub(crate) fn sky(
    list: &HostList,
    map: D3D12_GPU_DESCRIPTOR_HANDLE,
    unexpose: f32,
    kind: usize,
) -> bool {
    if !sky_asked() || !(unexpose.is_finite() && unexpose > 1e-3 && unexpose < 1e9) {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    let Some(Some(pso)) = pass.sky.get(kind) else {
        return false;
    };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            unexpose,
            kind,
            "the sky's light is read from the title's map of its sky (VICTORY_AMBIENT=sky:)"
        )
    });
    list.keep(&pass.cells);
    let mut words = [0u32; 17];
    words[10] = unexpose.to_bits();
    let l = &list.list;
    // SAFETY: an open list with the heap of `map` bound; the miss shader has
    // just read `map`, and `pass.cells` is kept alive by the list.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 17, words.as_ptr().cast(), 0);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootDescriptorTable(6, map);
        l.SetPipelineState(pso);
        l.Dispatch(1, 1, 1);
        uav_barrier(l);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("sky:0.07"), Set::Sky(0.07));
        assert_eq!(parse("sky:0"), Set::Off);
        assert_eq!(parse("constant:nan"), Set::Off);
        assert_eq!(parse_floor("0.004"), 0.004);
        assert_eq!(parse_floor(""), 0.0);
        assert_eq!(parse_floor("-1"), 0.0);
    }

    #[test]
    fn the_band_with_rays() {
        assert_eq!(
            parse_band("0.5,1.5"),
            Some(Band {
                least: 0.5,
                most: 1.5,
                level: 0.8
            })
        );
        assert_eq!(
            parse_band("1,1,0.6"),
            Some(Band {
                least: 1.0,
                most: 1.0,
                level: 0.6
            })
        );
        // The top is never under the floor; a missing top is four times.
        assert_eq!(
            parse_band("2,1"),
            Some(Band {
                least: 2.0,
                most: 2.0,
                level: 0.8
            })
        );
        assert_eq!(
            parse_band("0.7"),
            Some(Band {
                least: 0.7,
                most: 4.0,
                level: 0.8
            })
        );
        assert_eq!(parse_band(""), None);
        assert_eq!(parse_band("x,1"), None);
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(
            role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."),
            Some(Role::Resolve)
        );
        assert_eq!(
            role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."),
            Some(Role::Radiance)
        );
        assert_eq!(
            role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"),
            Some(Role::Air)
        );
        assert_eq!(role(b"CS_TemporalResolve"), None);
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }
}
