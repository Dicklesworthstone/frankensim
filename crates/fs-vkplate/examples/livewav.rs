//! One live stroke (or a train of strokes) to a WAV, exactly as the browser lane renders it.
//! usage: livewav PIECE SCALE SPEED SECONDS OUT.wav [RADIUS_FRACTION] [PERIOD_S]
use fs_vkplate::kit::{self, OUT_RATE};
use fs_vkplate::live::Live;

fn number(text: &str, label: &str) -> Result<f64, String> {
    text.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("{label} must be finite"))
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    if !(6..=8).contains(&a.len()) {
        return Err(
            "usage: livewav PIECE SCALE SPEED SECONDS OUT.wav [RADIUS_FRACTION] [PERIOD_S]".into(),
        );
    }
    let name = a[1].as_str();
    let scale = number(&a[2], "grid scale")?;
    let speed = number(&a[3], "speed")?;
    if speed <= 0.0 || speed > 12.0 {
        return Err("live striker speed must be positive and at most 12 m/s".into());
    }
    let secs = kit::parse_duration(&a[4])?;
    let n = (secs * OUT_RATE) as usize;
    if n == 0 {
        return Err("duration must span at least one output frame".into());
    }
    let path = &a[5];
    let rf = a
        .get(6)
        .map(|v| number(v, "radius fraction"))
        .transpose()?
        .unwrap_or(if name == "ride" { 0.6 } else { 0.85 });
    let period = a
        .get(7)
        .map(|v| number(v, "period"))
        .transpose()?
        .unwrap_or(0.0);
    if period != 0.0 && period < 1.0 / OUT_RATE {
        return Err(
            "period must be zero for a single stroke or span at least one output frame".into(),
        );
    }
    let t0 = std::time::Instant::now();
    let mut p = Live::new(name, scale)?;
    let (out, peak_f) = render(&mut p, n, rf, speed, period)?;
    let channels = [out];
    let pk = kit::validate_pcm(&channels)?;
    let wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "{name} x{scale}: nodes {} h {:.1} mm, peak {pk:.3} Pa, peak force {peak_f:.0} N, {} strokes, {:.1}x real time",
        p.surface_xy().len() / 2,
        p.surface_h() * 1e3,
        p.strokes,
        secs / wall
    );
    std::fs::write(path, fs_vkplate::wav_f32(&channels, OUT_RATE as u32))
        .map_err(|e| format!("{path}: {e}"))
}

fn render(
    p: &mut Live,
    n: usize,
    rf: f64,
    speed: f64,
    period: f64,
) -> Result<(Vec<f64>, f64), String> {
    let mut out = Vec::with_capacity(n);
    let mut blk = [0.0f32; 128];
    let first = (0.005 * OUT_RATE).round() as usize;
    let mut next = first.min(n);
    let mut stroke = 0usize;
    let mut peak_f = 0.0f64;
    while out.len() < n {
        let frame = out.len();
        if frame == next {
            let before = p.strokes;
            p.strike(rf * p.radius, 0.0, speed);
            if p.strokes == before {
                return Err(format!("strike refused at output frame {frame}"));
            }
            stroke += 1;
            // Round each absolute onset so fractional-frame periods never accumulate drift.
            next = if period > 0.0 {
                first
                    .saturating_add((stroke as f64 * period * OUT_RATE).round() as usize)
                    .min(n)
            } else {
                n
            };
        }
        let count = blk.len().min(next - frame);
        p.read_pressure(&mut blk[..count])
            .map_err(|e| format!("frame {frame}: {e:?}"))?;
        peak_f = peak_f.max(p.force);
        out.extend(blk[..count].iter().map(|&v| v as f64));
    }
    Ok((out, peak_f))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g3_dense_score_matches_independent_single_frame_launches() {
        let mut block = Live::new("kick", 12.0).unwrap();
        let mut oracle = block.clone();
        let (actual, force) = render(&mut block, 1024, 0.42, 3.0, 0.0011).unwrap();
        // 5 ms onset plus 1.1 ms periods, rounded individually to 48 kHz frames.
        let frames = [
            240, 293, 346, 398, 451, 504, 557, 610, 662, 715, 768, 821, 874, 926, 979,
        ];
        assert_eq!(
            block.strokes,
            frames.len() as u64,
            "short periods must retain every stroke"
        );
        let mut expected = Vec::with_capacity(actual.len());
        for frame in 0..actual.len() {
            if frames.contains(&frame) {
                oracle.strike(0.42 * oracle.radius, 0.0, 3.0);
            }
            let mut sample = [0.0];
            oracle.render(&mut sample, 1.0);
            expected.push(sample[0] as f64);
        }
        assert!(actual.iter().all(|x| x.is_finite()));
        assert!(actual.iter().any(|x| x.abs() > 1e-6));
        assert!(force.is_finite() && force > 0.0);
        assert_eq!(
            actual, expected,
            "block boundaries must not quantize score events"
        );
        assert_eq!(block.ins.step_index, oracle.ins.step_index);
    }

    #[test]
    fn g0_single_stroke_lands_at_five_ms_and_does_not_overrender() {
        let mut p = Live::new("kick", 12.0).unwrap();
        let initial = p.ins.step_index;
        let (audio, _) = render(&mut p, 511, 0.42, 3.0, 0.0).unwrap();
        assert_eq!(audio.len(), 511);
        assert_eq!(p.strokes, 1);
        assert_eq!(p.ins.strikes[0].time, (initial as f64 / p.ins.rate) + 0.005);
        assert_eq!(
            p.ins.step_index - initial,
            511 * (p.ins.rate / OUT_RATE) as u64
        );
    }
}
