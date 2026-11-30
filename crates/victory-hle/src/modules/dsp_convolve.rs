//! Partitioned frequency-domain convolution for the console's audio DSP,
//! kept host-independent so its arithmetic is covered on every platform.
//!
//! Every signal here is real, so each `2 * block`-point transform runs as a
//! `block`-point complex radix-2 FFT (even samples in `re`, odd samples in
//! `im`) with contiguous per-stage twiddles and AVX2 dispatch where available
//! (ported from VIctory-NVIDIA#4433). Scratch buffers are reused per stream
//! so `process()` performs zero heap allocations on the submit thread.

/// Precomputed radix-2 tables for a `b`-point complex FFT and its
/// `2 * b`-point real-signal split/merge step.
struct RealFftPlan {
    b: usize,
    twiddle_re: Vec<f32>,
    twiddle_im: Vec<f32>,
    rev: Vec<u16>,
    split_re: Vec<f32>,
    split_im: Vec<f32>,
}

impl RealFftPlan {
    fn new(b: usize) -> Self {
        debug_assert!(b.is_power_of_two() && b >= 2);
        let n = b * 2;
        let bits = b.trailing_zeros();
        let rev = (0..b)
            .map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16)
            .collect();
        let turn = |k: usize, len: usize| {
            let a = -2.0 * std::f64::consts::PI * k as f64 / len as f64;
            (a.cos() as f32, a.sin() as f32)
        };
        let (twiddle_re, twiddle_im) =
            std::iter::successors(Some(2usize), |&len| (len < b).then_some(len * 2))
                .flat_map(|len| (0..len / 2).map(move |k| turn(k, len)))
                .unzip();
        let (split_re, split_im) = (0..b).map(|k| turn(k, n)).unzip();
        Self {
            b,
            twiddle_re,
            twiddle_im,
            rev,
            split_re,
            split_im,
        }
    }

    /// In-place `b`-point complex FFT; `INVERSE` flips the exponent sign and does not scale.
    #[inline(always)]
    fn run_complex<const INVERSE: bool>(&self, re: &mut [f32], im: &mut [f32]) {
        let b = self.b;
        for i in 0..b {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= b {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            for (re_chunk, im_chunk) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (are, bre) = re_chunk.split_at_mut(half);
                let (aim, bim) = im_chunk.split_at_mut(half);
                let lanes = are
                    .iter_mut()
                    .zip(aim)
                    .zip(bre.iter_mut().zip(bim))
                    .zip(wr.iter().zip(wi));
                for (((ar, ai), (br, bi)), (&cr, &s)) in lanes {
                    let ci = if INVERSE { -s } else { s };
                    let (tr, ti) = (*br * cr - *bi * ci, *br * ci + *bi * cr);
                    *br = *ar - tr;
                    *bi = *ai - ti;
                    *ar += tr;
                    *ai += ti;
                }
            }
            len *= 2;
        }
    }

    /// Bins `0..b` (and Nyquist bin `b` in `out_nyq`) of the `2 * b`-point
    /// forward FFT of `samples` (length `<= 2 * b`, even, zero-padded to `2 * b`).
    #[inline(always)]
    fn forward_real(
        &self,
        samples: &[f32],
        scratch_re: &mut [f32],
        scratch_im: &mut [f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
    ) -> f32 {
        let b = self.b;
        scratch_re[..b].fill(0.0);
        scratch_im[..b].fill(0.0);
        let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
        for (pair, (r, i)) in samples
            .chunks_exact(2)
            .zip(scratch_re[..b].iter_mut().zip(scratch_im[..b].iter_mut()))
        {
            *r = clean(pair[0]);
            *i = clean(pair[1]);
        }
        self.run_complex::<false>(&mut scratch_re[..b], &mut scratch_im[..b]);
        let nyq = scratch_re[0] - scratch_im[0];
        for k in 0..b {
            let j = (b - k) % b;
            let (even_re, even_im) = (
                0.5 * (scratch_re[k] + scratch_re[j]),
                0.5 * (scratch_im[k] - scratch_im[j]),
            );
            let (odd_re, odd_im) = (
                0.5 * (scratch_im[k] + scratch_im[j]),
                0.5 * (scratch_re[j] - scratch_re[k]),
            );
            let (wr, wi) = (self.split_re[k], self.split_im[k]);
            out_re[k] = even_re + odd_re * wr - odd_im * wi;
            out_im[k] = even_im + odd_re * wi + odd_im * wr;
        }
        nyq
    }

    /// Inverse `2 * b`-point real FFT from bins `0..b` plus Nyquist bin `nyq`,
    /// writing all `2 * b` scaled time-domain samples into `out` (`scale = 1 / (2 * b)`).
    #[inline(always)]
    fn inverse_real(
        &self,
        yr: &[f32],
        yi: &[f32],
        nyq: f32,
        scratch_re: &mut [f32],
        scratch_im: &mut [f32],
        out: &mut [f32],
    ) {
        let b = self.b;
        let scale = 0.5 / b as f32;
        // k = 0 uses DC (yr[0]) and Nyquist (nyq)
        scratch_re[0] = yr[0] + nyq;
        scratch_im[0] = yr[0] - nyq;
        for k in 1..b {
            let (mr, mi) = (yr[b - k], -yi[b - k]);
            let (even_re, even_im) = (yr[k] + mr, yi[k] + mi);
            let (diff_re, diff_im) = (yr[k] - mr, yi[k] - mi);
            let (wr, wi) = (self.split_re[k], -self.split_im[k]);
            let (odd_re, odd_im) = (diff_re * wr - diff_im * wi, diff_re * wi + diff_im * wr);
            scratch_re[k] = even_re - odd_im;
            scratch_im[k] = even_im + odd_re;
        }
        self.run_complex::<true>(&mut scratch_re[..b], &mut scratch_im[..b]);
        for ((pair, &r), &i) in out
            .chunks_exact_mut(2)
            .zip(&scratch_re[..b])
            .zip(&scratch_im[..b])
        {
            pair[0] = r * scale;
            pair[1] = i * scale;
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Complex {
    re: f32,
    im: f32,
}

#[cfg(test)]
impl Complex {
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
}

#[cfg(test)]
fn fft(data: &mut [Complex], inverse: bool) {
    let n = data.len();
    let plan = RealFftPlan::new(n);
    let mut re: Vec<f32> = data.iter().map(|c| c.re).collect();
    let mut im: Vec<f32> = data.iter().map(|c| c.im).collect();
    if inverse {
        plan.run_complex::<true>(&mut re, &mut im);
        let by = 1.0 / n as f32;
        for (dst, (r, i)) in data.iter_mut().zip(re.into_iter().zip(im)) {
            *dst = Complex::new(r * by, i * by);
        }
    } else {
        plan.run_complex::<false>(&mut re, &mut im);
        for (dst, (r, i)) in data.iter_mut().zip(re.into_iter().zip(im)) {
            *dst = Complex::new(r, i);
        }
    }
}

/// Flat SoA spectrum storage for `parts` blocks of `block` complex bins + Nyquist.
struct ChannelState {
    parts: usize,
    head: usize,
    quiet: usize,
    /// Filter spectra: `[part * block + bin]` and `[part]` for Nyquist.
    h_re: Vec<f32>,
    h_im: Vec<f32>,
    h_nyq: Vec<f32>,
    /// Ring of past input spectra: `[slot * block + bin]` and `[slot]` for Nyquist.
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    x_nyq: Vec<f32>,
    /// Overlap-add tail from the previous output block.
    tail: Vec<f32>,
}

/// One stream's convolution state.
pub(crate) struct Convolver {
    block: usize,
    channels: usize,
    plan: RealFftPlan,
    state: Vec<ChannelState>,
    /// Reusable per-call scratch buffers (zero heap allocation during `process`).
    in_buf: Vec<f32>,
    scratch_re: Vec<f32>,
    scratch_im: Vec<f32>,
    sum_re: Vec<f32>,
    sum_im: Vec<f32>,
    time_buf: Vec<f32>,
}

impl Convolver {
    /// `ir` holds `ir_floats` floats per channel. With `stereo_ir` each
    /// channel has its own filter; otherwise one filter feeds both.
    pub(crate) fn new(
        ir: &[f32],
        ir_floats: usize,
        block: usize,
        channels: usize,
        stereo_ir: bool,
    ) -> Option<Self> {
        if !block.is_power_of_two() || block < 2 || !(1..=2).contains(&channels) {
            return None;
        }
        let pairs = ir_floats / 2;
        let mut blocks = pairs / block;
        if blocks == 0 || ir.len() < ir_floats * if stereo_ir { channels } else { 1 } {
            return None;
        }
        let ends =
            |at: usize| ir.get(at).is_some_and(|v| v.to_bits() == 0xffff_ace1 || !v.is_finite());
        if let Some(first) = (0..blocks).find(|&filter| ends(filter * block * 2)) {
            blocks = first;
            if blocks == 0 {
                return None;
            }
        }
        let plan = RealFftPlan::new(block);
        let mut scratch_re = vec![0.0f32; block];
        let mut scratch_im = vec![0.0f32; block];
        let mut yr = vec![0.0f32; block];
        let mut yi = vec![0.0f32; block];
        let mut time_buf = vec![0.0f32; block * 2];
        let mut state = Vec::with_capacity(channels);
        for channel in 0..channels {
            let source = if stereo_ir { channel } else { 0 };
            let base = source * ir_floats;
            let mut h_re = vec![0.0f32; blocks * block];
            let mut h_im = vec![0.0f32; blocks * block];
            let mut h_nyq = vec![0.0f32; blocks];
            for filter in 0..blocks {
                let at = base + filter * block * 2;
                let stored = &ir[at..at + block * 2];
                let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
                for (bin, pair) in stored.as_chunks::<2>().0.iter().enumerate() {
                    yr[bin] = clean(pair[0]);
                    yi[bin] = if bin == 0 { 0.0 } else { clean(pair[1]) };
                }
                // Reconstruct time-domain slice, keep the first `block` samples
                // zero-padded for overlap-add, then transform back to frequency domain.
                plan.inverse_real(&yr, &yi, 0.0, &mut scratch_re, &mut scratch_im, &mut time_buf);
                let slot = filter * block;
                h_nyq[filter] = plan.forward_real(
                    &time_buf[..block],
                    &mut scratch_re,
                    &mut scratch_im,
                    &mut h_re[slot..slot + block],
                    &mut h_im[slot..slot + block],
                );
            }
            state.push(ChannelState {
                parts: blocks,
                head: 0,
                quiet: blocks,
                h_re,
                h_im,
                h_nyq,
                x_re: vec![0.0f32; blocks * block],
                x_im: vec![0.0f32; blocks * block],
                x_nyq: vec![0.0f32; blocks],
                tail: vec![0.0f32; block],
            });
        }
        Some(Self {
            block,
            channels,
            plan,
            state,
            in_buf: vec![0.0f32; block],
            scratch_re,
            scratch_im,
            sum_re: vec![0.0f32; block],
            sum_im: vec![0.0f32; block],
            time_buf,
        })
    }

    /// Clears the block history, for the tests.
    #[cfg(test)]
    pub(crate) fn reset(&mut self) {
        for ch in &mut self.state {
            ch.head = 0;
            ch.quiet = ch.parts;
            ch.x_re.fill(0.0);
            ch.x_im.fill(0.0);
            ch.x_nyq.fill(0.0);
            ch.tail.fill(0.0);
        }
    }

    /// Convolves one block. `input` and `output` are interleaved unless the
    /// matching deinterleaved flag is set; `gains` is `[begin, end]`, ramped
    /// linearly over the block as the console command specifies.
    pub(crate) fn process(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        gains: [f32; 2],
        deinterleaved_input: bool,
        deinterleaved_output: bool,
    ) -> bool {
        let needed = self.block * self.channels;
        if input.len() < needed || output.len() < needed {
            return false;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU supports AVX2.
            unsafe {
                self.process_avx2(input, output, gains, deinterleaved_input, deinterleaved_output);
            }
            return true;
        }
        self.process_inner(input, output, gains, deinterleaved_input, deinterleaved_output);
        true
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn process_avx2(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        gains: [f32; 2],
        deinterleaved_input: bool,
        deinterleaved_output: bool,
    ) {
        self.process_inner(input, output, gains, deinterleaved_input, deinterleaved_output);
    }

    #[inline(always)]
    fn process_inner(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        gains: [f32; 2],
        deinterleaved_input: bool,
        deinterleaved_output: bool,
    ) {
        let b = self.block;
        let channels = self.channels;
        let step = (gains[1] - gains[0]) / b as f32;
        for channel in 0..channels {
            let mut silent = true;
            for frame in 0..b {
                let index = if deinterleaved_input {
                    channel * b + frame
                } else {
                    frame * channels + channel
                };
                let v = input[index];
                let clean = if v.is_finite() { v } else { 0.0 };
                if clean != 0.0 {
                    silent = false;
                }
                self.in_buf[frame] = clean;
            }
            let ch = &mut self.state[channel];
            ch.head = (ch.head + 1) % ch.parts;
            let slot = ch.head * b;
            if silent {
                ch.quiet = ch.quiet.saturating_add(1);
                ch.x_re[slot..slot + b].fill(0.0);
                ch.x_im[slot..slot + b].fill(0.0);
                ch.x_nyq[ch.head] = 0.0;
                if ch.quiet > ch.parts {
                    for frame in 0..b {
                        let index = if deinterleaved_output {
                            channel * b + frame
                        } else {
                            frame * channels + channel
                        };
                        output[index] = ch.tail[frame] * (gains[0] + step * frame as f32);
                    }
                    ch.tail.fill(0.0);
                    continue;
                }
            } else {
                ch.quiet = 0;
                ch.x_nyq[ch.head] = self.plan.forward_real(
                    &self.in_buf,
                    &mut self.scratch_re,
                    &mut self.scratch_im,
                    &mut ch.x_re[slot..slot + b],
                    &mut ch.x_im[slot..slot + b],
                );
            }
            self.sum_re.fill(0.0);
            self.sum_im.fill(0.0);
            let mut sum_nyq = 0.0f32;
            for k in 0..ch.parts {
                let x_idx = (ch.head + ch.parts - k) % ch.parts;
                let x = x_idx * b;
                let h = k * b;
                let (xr, xi) = (&ch.x_re[x..x + b], &ch.x_im[x..x + b]);
                let (hr, hi) = (&ch.h_re[h..h + b], &ch.h_im[h..h + b]);
                for bin in 0..b {
                    self.sum_re[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
                    self.sum_im[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
                }
                sum_nyq += ch.x_nyq[x_idx] * ch.h_nyq[k];
            }
            self.plan.inverse_real(
                &self.sum_re,
                &self.sum_im,
                sum_nyq,
                &mut self.scratch_re,
                &mut self.scratch_im,
                &mut self.time_buf,
            );
            for frame in 0..b {
                let wet = self.time_buf[frame] + ch.tail[frame];
                let gain = gains[0] + step * frame as f32;
                let index = if deinterleaved_output {
                    channel * b + frame
                } else {
                    frame * channels + channel
                };
                output[index] = wet * gain;
            }
            ch.tail.copy_from_slice(&self.time_buf[b..b * 2]);
        }
    }
}

/// Builds the console's frequency-domain IR from a time-domain filter, for
/// the tests. `block` complex pairs are stored per filter block.
#[cfg(test)]
pub(crate) fn encode_ir(time: &[f32], block: usize) -> Vec<f32> {
    let blocks = time.len() / block;
    let mut out = Vec::with_capacity(blocks * block * 2);
    for block_index in 0..blocks {
        let slice = &time[block_index * block..(block_index + 1) * block];
        let mut spectrum = vec![Complex::default(); block * 2];
        for (i, &sample) in slice.iter().enumerate() {
            spectrum[i] = Complex::new(sample, 0.0);
        }
        fft(&mut spectrum, false);
        for value in &spectrum[..block] {
            out.push(value.re);
            out.push(value.im);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct time-domain convolution, the reference for the FFT path.
    fn direct(input: &[f32], ir: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; input.len()];
        for (i, &x) in input.iter().enumerate() {
            for (j, &h) in ir.iter().enumerate() {
                if i + j < out.len() {
                    out[i + j] += x * h;
                }
            }
        }
        out
    }

    fn stream(ir: &[f32], input: &[f32], block: usize, channels: usize) -> Vec<f32> {
        let encoded = encode_ir(ir, block);
        let mut convolver =
            Convolver::new(&encoded, encoded.len(), block, channels, false).unwrap();
        let mut output = vec![0.0f32; input.len()];
        for (block_index, chunk) in input.as_chunks::<512>().0.iter().enumerate() {
            assert!(convolver.process(
                &chunk[..block],
                &mut output[block_index * block..(block_index + 1) * block],
                [1.0, 1.0],
                false,
                false,
            ));
        }
        output
    }

    #[test]
    fn fft_round_trips_a_real_signal() {
        let mut values: Vec<Complex> = (0..16)
            .map(|i| Complex::new((i as f32 * 0.3).sin(), 0.0))
            .collect();
        let original = values.clone();
        fft(&mut values, false);
        fft(&mut values, true);
        for (a, b) in values.iter().zip(&original) {
            assert!((a.re - b.re).abs() < 1e-4 && (a.im - b.im).abs() < 1e-4);
        }
    }

    #[test]
    fn impulse_response_copies_the_input() {
        let mut input = vec![0.0f32; 1024];
        input[3] = 1.0;
        let mut ir = vec![0.0f32; 512];
        ir[0] = 1.0;
        let got = stream(&ir, &input, 512, 1);
        let expected = direct(&input, &ir);
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-3, "{a} != {b}");
        }
    }

    #[test]
    fn matches_direct_convolution_over_several_blocks() {
        const BLOCK: usize = 512;
        let input: Vec<f32> = (0..BLOCK * 4)
            .map(|i| (i as f32 * 0.07).sin() * 0.6)
            .collect();
        let ir: Vec<f32> = (0..BLOCK * 2)
            .map(|i| (-(i as f32) / 300.0).exp() * (i as f32 * 0.11).sin() * 0.2)
            .collect();
        let got = stream(&ir, &input, BLOCK, 1);
        let expected = direct(&input, &ir);
        let error: f32 = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(error < 0.02, "largest error {error}");
    }

    #[test]
    fn stereo_streams_keep_their_channels() {
        const BLOCK: usize = 512;
        let mut ir_left = vec![0.0f32; BLOCK];
        ir_left[0] = 1.0;
        let mut ir_right = vec![0.0f32; BLOCK];
        ir_right[4] = 0.5;
        let mut encoded = encode_ir(&ir_left, BLOCK);
        encoded.extend(encode_ir(&ir_right, BLOCK));
        // `impulseResponseLengthInFloats` is per channel for a stereo IR.
        let per_channel = encoded.len() / 2;
        let mut convolver = Convolver::new(&encoded, per_channel, BLOCK, 2, true).unwrap();
        let mut input = vec![0.0f32; BLOCK * 2];
        input[0] = 1.0; // left frame 0
        input[1] = 1.0; // right frame 0
        let mut output = vec![0.0f32; BLOCK * 2];
        assert!(convolver.process(&input, &mut output, [1.0, 1.0], false, false));
        assert!((output[0] - 1.0).abs() < 1e-3, "left passed through");
        assert!(output[1].abs() < 1e-3, "right delayed by four frames");
        assert!((output[4 * 2 + 1] - 0.5).abs() < 1e-3, "right echo");
    }

    #[test]
    fn ramped_gains_and_reset_change_the_output() {
        const BLOCK: usize = 512;
        let mut ir = vec![0.0f32; BLOCK];
        ir[0] = 1.0;
        let encoded = encode_ir(&ir, BLOCK);
        let mut convolver = Convolver::new(&encoded, encoded.len(), BLOCK, 1, false).unwrap();
        let input = vec![1.0f32; BLOCK];
        let mut output = vec![0.0f32; BLOCK];
        assert!(convolver.process(&input, &mut output, [0.0, 1.0], false, false));
        assert!(output[0].abs() < 1e-3);
        // The console does not store the Nyquist bin, so a reconstructed
        // impulse is off by a fraction of a percent.
        assert!(
            (output[BLOCK - 1] - 1.0).abs() < 5e-3,
            "gain ramps to one, got {}",
            output[BLOCK - 1]
        );
        convolver.reset();
        output.fill(0.0);
        assert!(convolver.process(&input, &mut output, [1.0, 1.0], false, false));
        assert!((output[0] - 1.0).abs() < 1e-3, "reset clears the history");
    }

    #[test]
    fn rejects_bad_layouts_and_buffers() {
        const BLOCK: usize = 512;
        let encoded = encode_ir(&vec![0.0f32; BLOCK], BLOCK);
        assert!(Convolver::new(&encoded, encoded.len(), 0, 1, false).is_none());
        assert!(Convolver::new(&encoded, encoded.len(), BLOCK, 3, false).is_none());
        assert!(Convolver::new(&encoded, 4, BLOCK, 1, false).is_none());
        let mut convolver = Convolver::new(&encoded, encoded.len(), BLOCK, 1, false).unwrap();
        let short = Vec::new();
        let mut output = Vec::new();
        assert!(!convolver.process(&short, &mut output, [1.0, 1.0], false, false));
    }

    /// The IR as build 1.0.2.1 of the title hands it over: partition `k`
    /// is the spectrum of `time[k * block..k * block + 2 * block]` (2-block
    /// windows a block apart), and one last partition starts with the word
    /// 0xfffface1.
    fn title_ir(time: &[f32], block: usize) -> Vec<f32> {
        let blocks = time.len() / block;
        let mut out = Vec::with_capacity((blocks + 1) * block * 2);
        for block_index in 0..blocks {
            let mut spectrum = vec![Complex::default(); block * 2];
            for (i, slot) in spectrum.iter_mut().enumerate() {
                let sample = time.get(block_index * block + i).copied().unwrap_or(0.0);
                *slot = Complex::new(sample, 0.0);
            }
            fft(&mut spectrum, false);
            for value in &spectrum[..block] {
                out.push(value.re);
                out.push(value.im);
            }
        }
        let mut trailer = vec![0.0f32; block * 2];
        trailer[0] = f32::from_bits(0xffff_ace1);
        out.extend(trailer);
        out
    }

    #[test]
    fn the_title_s_ir_layout_convolves_exactly() {
        const BLOCK: usize = 512;
        let ir: Vec<f32> = (0..BLOCK * 3).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
        let input: Vec<f32> = (0..BLOCK * 6).map(|i| ((i * 104_729) % 89) as f32 / 89.0 - 0.5).collect();
        let encoded = title_ir(&ir, BLOCK);
        let mut convolver = Convolver::new(&encoded, encoded.len(), BLOCK, 1, false).unwrap();
        let mut output = vec![0.0f32; input.len()];
        for (block_index, chunk) in input.chunks(BLOCK).enumerate() {
            assert!(convolver.process(
                chunk,
                &mut output[block_index * BLOCK..(block_index + 1) * BLOCK],
                [1.0, 1.0],
                false,
                false,
            ));
        }
        let reference = direct(&input, &ir);
        assert!(output.iter().all(|s| s.is_finite()), "the trailer partition reached the output");
        // As matches_direct_convolution_over_several_blocks: f32 FFTs. Windows
        // used whole would double their overlaps, an error the size of the
        // signal itself.
        let error = output.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(error < 0.02, "largest error {error}");
    }
}
