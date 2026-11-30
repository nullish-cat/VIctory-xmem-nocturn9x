//! End-to-end tests of what a program tells about a view by how it uses it:
//! descriptors read for sizes (the dwords of a view no instruction uses) and
//! counters, lowered to DXIL, validated by `dxil.dll` when present, and run
//! on the host GPU and WARP.

use super::host::{Stride, View};
use super::waterfall_tests::run;
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

/// Lowers a wave32 compute program of one thread with the table of views at
/// s0 and the view heap at s1; `srv`: the dwords and the stride of the used
/// resource at the table's first entry (the third is a raw UAV).
fn build(words: &[u32], srv: (u8, u32)) -> Result<HostShader, ShaderError> {
    let param = |root, user_data| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: 0,
    };
    let range = |kind, table_offset_dwords, dwords, stride| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![param(RootType::Table, 0), param(RootType::ResourceHeap, 1)],
        used: vec![
            range(ResourceType::Srv, 0, srv.0, srv.1),
            range(ResourceType::Uav, 16, 4, 0),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })?;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
        half_views: lowered.half_views.clone(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    Ok(shader)
}

/// The table at s[2:3], its raw UAV's descriptor in s[20:23].
const TABLE: &[u32] = &[
    0xBE82_0300, // s_mov_b32 s2, s0
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
    0xFA00_0040,
];

/// Stores s4 and s5 at bytes 0 and 4 of the UAV.
const STORE: &[u32] = &[
    0x7E08_0204, // v_mov_b32 v4, s4
    0x7E0A_0205, // v_mov_b32 v5, s5
    0xE070_0000, // buffer_store_dword v4, off, s[20:23], 0
    0x8005_0400,
    0xE070_0004, // buffer_store_dword v5, off, s[20:23], 0 offset:4
    0x8005_0500,
    0xBF81_0000, // s_endpgm
];

/// `GetDimensions` of a texture as the console compiler expands it, from
/// the descriptor in s[8:15]: width in s4, height in s5, base level in s6.
const SIZES: &[u32] = &[
    0x9004_9E09, // s_lshr_b32 s4, s9, 30
    0x8F05_820A, // s_lshl_b32 s5, s10, 2
    0x8804_0504, // s_or_b32 s4, s4, s5
    0x8704_FF04, // s_and_b32 s4, s4, 0xffff
    0x0000_FFFF,
    0x9385_FF0A, // s_bfe_u32 s5, s10, 0x10000e
    0x0010_000E,
    0x9386_FF0B, // s_bfe_u32 s6, s11, 0x4000c
    0x0004_000C,
    0x8104_8104, // s_add_i32 s4, s4, 1
    0x8105_8105, // s_add_i32 s5, s5, 1
    0x9004_0604, // s_lshr_b32 s4, s4, s6
    0x9005_0605, // s_lshr_b32 s5, s5, s6
];

/// s_load_dwordx8 s[8:15], s[6:7], s12: entry 1 of the view heap.
const FROM_HEAP: &[u32] = &[
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xBE8C_03A0, // s_mov_b32 s12, 32
    0xF40C_0203,
    0x1800_0000,
];

/// `s_load_dwordx4 s[8:11], s[2:3], 0`, then the record count in s4 and 0
/// in s5.
const COUNT: &[u32] = &[
    0xF408_0201,
    0xFA00_0000,
    0xBE84_030A, // s_mov_b32 s4, s10
    0xBE85_0380, // s_mov_b32 s5, 0
];

/// A puddle pass of the title picks three textures from the view heap,
/// reads the first one's size and samples the other two.
#[test]
fn the_size_of_a_heap_texture_nothing_reads() {
    let words = [TABLE, FROM_HEAP, SIZES, STORE].concat();
    let shader = build(&words, (8, 0)).expect("translates");
    let (one, texels) = ([[0.0; 4]; 1], [[0.0; 4]; 15]);
    let views = [
        View::Texture(1, 1, &one),
        View::Texture(5, 3, &texels),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [5, 3], "{label}");
    }
}

/// The console compiler's null-view test of a `GetDimensions` (`s_cmp_eq_i32` of
/// the descriptor's dword 1 with 0, its form in the `ACCC` code the title carries)
/// gives the console's answer: "not null" for every bound texture, widths of 1 and 5
/// included (whose width-less-one has its two low bits clear: taken for null before
/// card #31), and "null" for a null view.
#[test]
fn a_null_view_test_of_a_bound_texture_says_not_null() {
    let null_test = [
        0xBF00_8009, // s_cmp_eq_i32 s9, 0
        0x8504_8081, // s_cselect_b32 s4, 1, 0
    ];
    let words = [TABLE, FROM_HEAP, SIZES, &null_test, STORE].concat();
    let shader = build(&words, (8, 0)).expect("translates");
    let one = [[0.0; 4]; 1];
    for width in [1u32, 4, 5] {
        let texels = vec![[0.0f32; 4]; width as usize * 3];
        let views = [
            View::Texture(1, 1, &one),
            View::Texture(width, 3, &texels),
            View::RawUav(2),
        ];
        for (label, got) in run(&shader, &views) {
            assert_eq!(got[0], 0, "{label}: width {width} taken for a null view");
        }
    }
    let views = [
        View::Texture(1, 1, &one),
        View::NullTexture,
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[0], 1, "{label}: a null view not taken for one");
    }
}

/// The console compiler's GetDimensions with its null test, as in the title's blur pass of
/// the depth-pyramid family (`218_0000000f05af3a00`): the size, its maximum with 1, then 0
/// for a null view by `s_cselect` on `dword1 == 0`. Translated (the sizes pass only
/// through that select), and right bound and null.
#[test]
fn a_size_behind_its_null_test_is_right_bound_and_null() {
    let guarded = [
        0x8484_8104, // s_max_u32 s4, s4, 1
        0xBF00_8009, // s_cmp_eq_i32 s9, 0
        0x8504_0480, // s_cselect_b32 s4, 0, s4
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    let words = [TABLE, FROM_HEAP, SIZES, &guarded, STORE].concat();
    let shader = build(&words, (8, 0)).expect("translates");
    let one = [[0.0; 4]; 1];
    for width in [1u32, 5, 6] {
        let texels = vec![[0.0f32; 4]; width as usize * 3];
        let views = [
            View::Texture(1, 1, &one),
            View::Texture(width, 3, &texels),
            View::RawUav(2),
        ];
        for (label, got) in run(&shader, &views) {
            assert_eq!(got[..2], [width, 0], "{label}: width {width}");
        }
    }
    let views = [
        View::Texture(1, 1, &one),
        View::NullTexture,
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [0, 0], "{label}: a null view");
    }
}

/// Without the height nothing tells a 2D texture from the others: taken for
/// one, as most are. A volume's depth or an array's layers are no 2D
/// texture's.
#[test]
fn sizes_of_a_volume_or_an_array_stay_untranslated() {
    let width = [
        0x9004_9E09, // s_lshr_b32 s4, s9, 30
        0x8F05_820A, // s_lshl_b32 s5, s10, 2
        0x8804_0504, // s_or_b32 s4, s4, s5
    ];
    let words = [TABLE, FROM_HEAP, &width, STORE].concat();
    assert!(build(&words, (8, 0)).is_ok());
    let depth = [
        0x8805_0C05, // s_or_b32 s5, s5, s12
    ];
    let words = [TABLE, FROM_HEAP, SIZES, &depth, STORE].concat();
    assert!(build(&words, (8, 0)).is_err());
}

/// A water simulation step runs only while a structured buffer is bound:
/// it tests the record count of a view it never reads.
#[test]
fn the_record_count_of_a_structured_buffer_nothing_reads() {
    let words = [TABLE, COUNT, STORE].concat();
    let shader = build(&words, (4, 16)).expect("translates");
    let (data, texel) = ([0u32; 12], [[0.0; 4]; 1]);
    // The runtime makes structured views raw.
    let views = [
        View::Buffer {
            data: &data,
            stride: Stride::Raw,
        },
        View::Texture(1, 1, &texel),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [3, 0], "{label}");
    }
    // A stride of 4 or less may be a typed view's component count.
    assert!(build(&words, (4, 4)).is_err());
    assert!(build(&words, (4, 0)).is_err());
}

/// As [`the_record_count_of_a_structured_buffer_nothing_reads`], with the one
/// dword of the descriptor that holds the record count loaded alone
/// (`s_load_dword` at the entry's byte 8), as the title's depth-pyramid
/// builder `218_0000000f02331f00` reads it to skip its dispatch when the
/// buffer is empty. The same value as the whole load; a narrow load of any
/// other dword, or of a buffer whose stride may be a component count, stays
/// untranslated.
#[test]
fn the_record_count_of_a_structured_buffer_loaded_alone() {
    // `s_load_dword s10, s[2:3], 8`, then the record count in s4 and 0 in s5.
    let narrow = |byte: u32| {
        [
            0xF400_0281,
            0xFA00_0000 | byte,
            0xBE84_030A, // s_mov_b32 s4, s10
            0xBE85_0380, // s_mov_b32 s5, 0
        ]
    };
    let words = [TABLE, &narrow(8), STORE].concat();
    let shader = build(&words, (4, 16)).expect("translates");
    let (data, texel) = ([0u32; 12], [[0.0; 4]; 1]);
    let views = [
        View::Buffer {
            data: &data,
            stride: Stride::Raw,
        },
        View::Texture(1, 1, &texel),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [3, 0], "{label}");
    }
    // Dword 1 (the stride and the address's high bits) or dword 3 (the format).
    assert!(build(&[TABLE, &narrow(4), STORE].concat(), (4, 16)).is_err());
    assert!(build(&[TABLE, &narrow(12), STORE].concat(), (4, 16)).is_err());
    // A stride of 4 or less may be a typed view's component count.
    assert!(build(&words, (4, 4)).is_err());
}

/// As [`the_record_count_of_a_structured_buffer_nothing_reads`], of one the
/// program also reads by index.
#[test]
fn the_record_count_of_a_structured_buffer_read_by_index() {
    let load = [
        0x7E06_0280, // v_mov_b32 v3, 0
        0xE030_2000, // buffer_load_dword v5, v3, s[8:11], 0 idxen
        0x8002_0503,
        0x7E0A_0505, // v_readfirstlane_b32 s5, v5
    ];
    let words = [TABLE, COUNT, &load, STORE].concat();
    let shader = build(&words, (4, 16)).expect("translates");
    let (mut data, texel) = ([0u32; 12], [[0.0; 4]; 1]);
    data[0] = 77;
    let views = [
        View::Buffer {
            data: &data,
            stride: Stride::Raw,
        },
        View::Texture(1, 1, &texel),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [3, 77], "{label}");
    }
}

/// An upscaler counts its groups in a texture with atomics and sets the
/// counter back with a store of one channel, 16 bits wide.
#[test]
fn a_counter_texture_is_set_by_a_store_of_one_channel() {
    let program = |store: [u32; 2], value: u32| {
        let words = [
            0xF40C_0201u32, // s_load_dwordx8 s[8:15], s[2:3], 0
            0xFA00_0000,
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E04_0283, // v_mov_b32 v2, 3
            0xF044_3108, // image_atomic_add v2, v[0:1], s[8:15] dmask:0x1 2D glc
            0x0002_0200,
            value, // v_mov_b32 v3, ..
            store[0],
            store[1],
            0x7E08_0281, // v_mov_b32 v4, 1
            0xF044_3108, // image_atomic_add v4, v[0:1], s[8:15] dmask:0x1 2D glc
            0x0002_0400,
            0xBE84_0380, // s_mov_b32 s4, 0
            0xBE85_0380, // s_mov_b32 s5, 0
        ];
        build(&[TABLE, &words, STORE].concat(), (8, 0))
    };
    // image_store v3, v[0:1], s[8:15] dmask:0x1 2D, with and without d16
    for store in [[0xF020_1108, 0x0002_0300], [0xF020_1108, 0x8002_0300]] {
        let shader = program(store, 0x7E06_0289).expect("translates"); // v3 = 9
        let texel = [[0.0; 4]; 1];
        let views = [
            View::UintTextureUav(1, 1),
            View::Texture(1, 1, &texel),
            View::RawUav(2),
        ];
        for (label, got) in run(&shader, &views) {
            assert_eq!(got[0], 10, "{label}");
        }
    }
    // Sixteen bits of a number only the card knows may be signed.
    assert!(program([0xF020_1108, 0x8002_0300], 0x7E06_0302).is_err()); // v3 = v2
    // A store of two channels says nothing about the view.
    assert!(program([0xF020_1308, 0x0002_0300], 0x7E06_0289).is_err());
}

/// A word assembled from bit fields and stored to all four channels reaches a
/// uint texture bit for bit, even when its bits read as a float NaN.
#[test]
fn a_packed_word_is_stored_bit_for_bit() {
    let words = [
        0xF40C_0201u32, // s_load_dwordx8 s[8:15], s[2:3], 0
        0xFA00_0000,
        0x7E00_0280, // v_mov_b32 v0, 0
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E0C_02FF, // v_mov_b32 v6, 0x7f800000
        0x7F80_0000,
        0x3806_0C81, // v_or_b32 v3, 1, v6
        0x7E08_0303, // v_mov_b32 v4, v3
        0x7E0A_0303, // v_mov_b32 v5, v3
        0x7E0C_0303, // v_mov_b32 v6, v3
        0xF020_1F08, // image_store v[3:6], v[0:1], s[8:15] dmask:0xf 2D
        0x0002_0300,
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    let shader = build(&[TABLE, &words, STORE].concat(), (8, 0)).expect("translates");
    let texel = [[0.0; 4]; 1];
    let views = [
        View::UintTextureUav(1, 1),
        View::Texture(1, 1, &texel),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[0], 0x7F80_0001, "{label}");
    }
}

/// A load past the wave's cache (GLC) of a buffer other groups write: its
/// view is globally coherent on the host, as is every access to it.
#[test]
fn a_buffer_loaded_past_the_cache_is_coherent() {
    let program = |load: u32| {
        let words = [
            0x7E04_028Bu32, // v_mov_b32 v2, 11
            0xE070_0008,    // buffer_store_dword v2, off, s[20:23], 0 offset:8
            0x8005_0200,
            load, // buffer_load_dword v3, off, s[20:23], 0 offset:8
            0x8005_0300,
            0x7E08_0503, // v_readfirstlane_b32 s4, v3
            0xBE85_0380, // s_mov_b32 s5, 0
        ];
        build(&[TABLE, &words, STORE].concat(), (8, 0)).expect("translates")
    };
    let (plain, coherent) = (program(0xE030_0008), program(0xE030_C008));
    // the annotations of the store's and the load's handles
    assert_ne!(plain.dxil, coherent.dxil);
    let texel = [[0.0; 4]; 1];
    let views = [
        View::Texture(1, 1, &texel),
        View::Texture(1, 1, &texel),
        View::RawUav(3),
    ];
    for shader in [&plain, &coherent] {
        for (label, got) in run(shader, &views) {
            assert_eq!(got[..3], [11, 0, 11], "{label}");
        }
    }
}

/// A buffer picked from the view heap and read as raw bytes is read at the
/// host's raw twin of its slot, when the host keeps some; an index past the
/// title's slots reads the last twin, not a slot of something else.
#[test]
fn a_picked_buffer_is_read_at_its_raw_twin() {
    let program = |at: u32| {
        let words = [
            0xBE86_0301, // s_mov_b32 s6, s1
            0xBE87_0380, // s_mov_b32 s7, 0
            0xBE8C_03FF, // s_mov_b32 s12, at
            at,
            0xF408_0203, // s_load_dwordx4 s[8:11], s[6:7], s12
            0x1800_0000,
            0xE030_0004, // buffer_load_dword v5, off, s[8:11], 0 offset:4
            0x8002_0500,
            0x7E0A_0505, // v_readfirstlane_b32 s5, v5
            0xBE84_0380, // s_mov_b32 s4, 0
        ];
        [TABLE, &words, STORE].concat()
    };
    let (title, twin, last, texel) = (
        [1u32, 2, 3, 4],
        [5u32, 6, 7, 8],
        [9u32, 10, 11, 12],
        [[0.0; 4]; 1],
    );
    let raw = |data| View::Buffer {
        data,
        stride: Stride::Raw,
    };
    // (The store goes through the table's third entry: its twin, too.)
    let views = |twins: bool| {
        let uav = |here: bool| {
            if here {
                View::RawUav(2)
            } else {
                View::Texture(1, 1, &texel)
            }
        };
        [
            View::Texture(1, 1, &texel),
            raw(&title),
            uav(!twins),
            View::Texture(1, 1, &texel),
            View::Texture(1, 1, &texel),
            raw(&twin),
            uav(twins),
            raw(&last),
        ]
    };
    for (first, at, expected) in [(0, 32, 2), (4, 32, 6), (4, 32 * 1000, 10)] {
        super::shader::RAW_VIEWS_HERE.set(Some(first));
        let shader = build(&program(at), (8, 0)).expect("translates");
        super::shader::RAW_VIEWS_HERE.set(None);
        for (label, got) in run(&shader, &views(first != 0)) {
            assert_eq!(
                got[..2],
                [0, expected],
                "{label}: twins from {first}, byte {at}"
            );
        }
    }
}

/// A table's buffer read as raw bytes is read at its raw twin too.
#[test]
fn a_tables_raw_buffer_is_read_at_its_raw_twin() {
    let load = [
        0xF408_0201u32, // s_load_dwordx4 s[8:11], s[2:3], 0
        0xFA00_0000,
        0xE030_0004, // buffer_load_dword v5, off, s[8:11], 0 offset:4
        0x8002_0500,
        0x7E0A_0505, // v_readfirstlane_b32 s5, v5
        0xBE84_0380, // s_mov_b32 s4, 0
    ];
    let words = [TABLE, &load, STORE].concat();
    let (title, twin, texel) = ([1u32, 2, 3, 4], [5u32, 6, 7, 8], [[0.0; 4]; 1]);
    let raw = |data| View::Buffer {
        data,
        stride: Stride::Raw,
    };
    super::shader::RAW_VIEWS_HERE.set(Some(4));
    let shader = build(&words, (4, 0)).expect("translates");
    super::shader::RAW_VIEWS_HERE.set(None);
    let other = || View::Texture(1, 1, &texel);
    let views = [
        raw(&title),
        other(),
        other(),
        other(),
        raw(&twin),
        other(),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [0, 6], "{label}");
    }
}

/// The width read whole from the descriptor's dwords 1 and 2 by one shift across the pair
/// (`v_alignbit_b32 v, d2, d1, 30`, the title's form in some depth passes): dword 1 gives
/// only its bits 30 and 31, the width's low bits (card #31).
#[test]
fn a_width_read_across_dwords_one_and_two_is_right() {
    let width = [
        0xD54E_0004, // v_alignbit_b32 v4, s10, s9, 30
        0x0278_120A,
        0x3608_08FF, // v_and_b32 v4, 0x3fff, v4
        0x0000_3FFF,
        0x4A08_0881, // v_add_nc_u32 v4, 1, v4
        0x7E08_0504, // v_readfirstlane_b32 s4, v4
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    let words = [TABLE, FROM_HEAP, &width, STORE].concat();
    let shader = build(&words, (8, 0)).expect("translates");
    let one = [[0.0; 4]; 1];
    for w in [1u32, 5, 6] {
        let texels = vec![[0.0f32; 4]; w as usize * 3];
        let views = [
            View::Texture(1, 1, &one),
            View::Texture(w, 3, &texels),
            View::RawUav(2),
        ];
        for (label, got) in run(&shader, &views) {
            assert_eq!(got[..2], [w, 0], "{label}: width {w}");
        }
    }
}

/// The compiler reuses a descriptor's register for data: on the path that leaves the
/// descriptor's dword 1 there, a flag is set to 0 and the data's read is behind
/// `s_and_b32 x, flag, exec` (the title's light loops, card #31). That path never reads
/// it, which is proven by following the wave's scalar values from that edge; translated,
/// and the data path's value is right.
#[test]
fn a_reused_descriptor_register_read_only_behind_its_flag() {
    let reuse = [
        0x7E24_0500, // v_readfirstlane_b32 s18, v0 (the thread's index: 0, not known before)
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE90_0380, // s_mov_b32 s16, 0
        0xBF06_8012, // s_cmp_eq_u32 s18, 0
        0xBF84_0002, // s_cbranch_scc0 +2
        0xBE89_0387, // s_mov_b32 s9, 7 (data in dword 1's register)
        0xBE90_0381, // s_mov_b32 s16, 1
        0x8711_7E10, // s_and_b32 s17, s16, exec_lo
        0xBF84_0001, // s_cbranch_scc0 +1
        0xBE84_0309, // s_mov_b32 s4, s9
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    // Its size read first (`SIZES`), as the title's passes do: what makes it a texture.
    let words = [TABLE, FROM_HEAP, SIZES, &reuse, STORE].concat();
    let shader = build(&words, (8, 0)).expect("translates");
    let (one, texels) = ([[0.0; 4]; 1], [[0.0; 4]; 15]);
    let views = [
        View::Texture(1, 1, &one),
        View::Texture(5, 3, &texels),
        View::RawUav(2),
    ];
    for (label, got) in run(&shader, &views) {
        assert_eq!(got[..2], [7, 0], "{label}");
    }
}

/// The compiler swaps two registers by three exclusive ors: dword 1 comes out whole in
/// the other register (card #31), and its width bits give the width there.
#[test]
fn dword_one_swapped_by_exclusive_ors_stays_whole() {
    let swap = [
        0xBE90_0385, // s_mov_b32 s16, 5
        0x8909_1009, // s_xor_b32 s9, s9, s16
        0x8910_1009, // s_xor_b32 s16, s9, s16
        0x8909_1009, // s_xor_b32 s9, s9, s16
        0x9004_9E10, // s_lshr_b32 s4, s16, 30
        0x8F05_820A, // s_lshl_b32 s5, s10, 2
        0x8804_0504, // s_or_b32 s4, s4, s5
        0x8704_FF04, // s_and_b32 s4, s4, 0x3fff
        0x0000_3FFF,
        0x8104_8104, // s_add_i32 s4, s4, 1
        0xBE85_0309, // s_mov_b32 s5, s9
    ];
    let words = [TABLE, FROM_HEAP, &swap, STORE].concat();
    let shader = build(&words, (8, 0)).expect("translates");
    let one = [[0.0; 4]; 1];
    for w in [1u32, 5, 6] {
        let texels = vec![[0.0f32; 4]; w as usize * 3];
        let views = [
            View::Texture(1, 1, &one),
            View::Texture(w, 3, &texels),
            View::RawUav(2),
        ];
        for (label, got) in run(&shader, &views) {
            assert_eq!(got[..2], [w, 5], "{label}: width {w}");
        }
    }
}

/// One load brings two image descriptors (`s_load_dwordx16` from the view heap, both used
/// by `image_load`), and the program reads the second one's size, as the title's
/// depth-pyramid blur pass (`218_0000000f05af3a00`) does for its output image: each gets
/// its own view's dwords (#30).
#[test]
fn the_size_of_the_second_of_two_descriptors_in_one_load() {
    let words = [
        &TABLE[..],
        &[
            0xBE86_0301, // s_mov_b32 s6, s1
            0xBE87_0380, // s_mov_b32 s7, 0
            0xF410_0603, // s_load_dwordx16 s[24:39], s[6:7], 0
            0xFA00_0000,
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xF000_1108, // image_load v2, v[0:1], s[24:31] dmask:0x1 dim:2D unorm
            0x0006_0200,
            0xF000_1108, // image_load v3, v[0:1], s[32:39] dmask:0x1 dim:2D unorm
            0x0008_0300,
            0x9004_9E21, // s_lshr_b32 s4, s33, 30
            0x8F05_8222, // s_lshl_b32 s5, s34, 2
            0x8804_0504, // s_or_b32 s4, s4, s5
            0x8704_FF04, // s_and_b32 s4, s4, 0x3fff
            0x0000_3FFF,
            0x8104_8104, // s_add_i32 s4, s4, 1
            0x9385_FF22, // s_bfe_u32 s5, s34, 0x10000e
            0x0010_000E,
            0x8105_8105, // s_add_i32 s5, s5, 1
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
        ],
        STORE,
    ]
    .concat();
    let shader = build(&words, (8, 0)).expect("translates");
    let one = [[0.0; 4]; 1];
    for w in [1u32, 5, 6] {
        let texels = vec![[0.0f32; 4]; w as usize * 3];
        let views = [
            View::Texture(1, 1, &one),
            View::Texture(w, 3, &texels),
            View::RawUav(2),
        ];
        for (label, got) in run(&shader, &views) {
            assert_eq!(got[..2], [w, 3], "{label}: width {w}");
        }
    }
}
